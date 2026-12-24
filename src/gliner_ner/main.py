import math
import os
import re
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from gliner import GLiNER
from pydantic import AfterValidator, BaseModel, Field, field_validator

from gliner_ner.cache import LRUCache, is_miss

MODEL_NAME = os.environ.get("GLINER_MODEL", "urchade/gliner_multi-v2.1")
DEFAULT_LABELS = [
    l.strip()
    for l in os.environ.get("GLINER_DEFAULT_LABELS", "pessoa,organização,local,empresa").split(",")
    if l.strip()
]
DEFAULT_THRESHOLD = float(os.environ.get("GLINER_DEFAULT_THRESHOLD", "0.5"))
MAX_TEXT_LENGTH = int(os.environ.get("GLINER_MAX_TEXT_LENGTH", "5000"))
MAX_BATCH_SIZE = int(os.environ.get("GLINER_MAX_BATCH_SIZE", "50"))
MAX_LABELS = int(os.environ.get("GLINER_MAX_LABELS", "50"))
MAX_LABEL_LENGTH = 100
INFERENCE_BATCH_SIZE = int(os.environ.get("GLINER_INFERENCE_BATCH_SIZE", "8"))
CACHE_SIZE = int(os.environ.get("GLINER_CACHE_SIZE", "256"))
# GLiNER silently drops every word past its max_len (384); long texts are read in windows
# well under it (subword tokens and labels also count), overlapping so no entity is cut.
CHUNK_WORDS = 200
CHUNK_OVERLAP = 30
_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")  # same word splitter GLiNER uses

_model: GLiNER | None = None
_cache = LRUCache(CACHE_SIZE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    _model = GLiNER.from_pretrained(MODEL_NAME)
    _cache.clear()
    yield
    _cache.clear()
    _model = None


app = FastAPI(
    title="gliner-ner",
    description="Shared zero-shot NER extraction service, reusable across apps.",
    lifespan=lifespan,
)


def _json_safe(value):
    # Python's JSON parser accepts NaN/Infinity, which Starlette's JSONResponse cannot encode.
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError):
    detail = _json_safe(jsonable_encoder(exc.errors()))
    return JSONResponse(status_code=422, content={"detail": detail})


def _clean_labels(labels: list[str] | None) -> list[str] | None:
    """Trim, drop blanks and repeats; an empty result means "use the default labels"."""
    if labels is None:
        return None
    cleaned = list(dict.fromkeys(label.strip() for label in labels if label.strip()))
    if any(len(label) > MAX_LABEL_LENGTH for label in cleaned):
        raise ValueError(f"labels must have at most {MAX_LABEL_LENGTH} characters")
    return cleaned or None


def _non_blank(text: str) -> str:
    # Whitespace-only text has nothing to extract but would still cost a model call.
    if not text.strip():
        raise ValueError("text must not be blank")
    return text


Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH), AfterValidator(_non_blank)]
Labels = Annotated[list[str] | None, Field(max_length=MAX_LABELS), AfterValidator(_clean_labels)]


class ExtractRequest(BaseModel):
    text: Text
    labels: Labels = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class Entity(BaseModel):
    text: str
    label: str
    score: float
    start: int
    end: int


class ExtractResponse(BaseModel):
    entities: list[Entity]


class BatchItem(BaseModel):
    id: str
    text: Text


class BatchExtractRequest(BaseModel):
    items: list[BatchItem] = Field(min_length=1, max_length=MAX_BATCH_SIZE)
    labels: Labels = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("items")
    @classmethod
    def _unique_ids(cls, items: list[BatchItem]) -> list[BatchItem]:
        # Results are keyed by id: a repeat would silently overwrite an earlier item's entities.
        if len({item.id for item in items}) != len(items):
            raise ValueError("items[].id must be unique")
        return items


class BatchExtractResponse(BaseModel):
    results: dict[str, list[Entity]]


def _require_model() -> GLiNER:
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return _model


def _entities(raw: list[dict]) -> list[Entity]:
    return [
        Entity(
            text=e["text"],
            label=e["label"],
            score=e["score"],
            start=e["start"],
            end=e["end"],
        )
        for e in raw
    ]


def _cache_key(
    text: str, labels: list[str] | None, threshold: float | None
) -> tuple[str, tuple[str, ...], float]:
    return (
        text,
        tuple(labels or DEFAULT_LABELS),
        threshold if threshold is not None else DEFAULT_THRESHOLD,
    )


def _run_cached(
    model: GLiNER, texts: list[str], labels: list[str] | None, threshold: float | None
) -> list[list[Entity]]:
    """Serve repeated texts from the cache; infer every miss in one batched call."""
    keys = [_cache_key(text, labels, threshold) for text in texts]
    positions: dict[tuple, list[int]] = {}
    for index, key in enumerate(keys):
        positions.setdefault(key, []).append(index)
    results: list[list[Entity]] = [[] for _ in texts]
    pending: list[tuple] = []
    for key, indexes in positions.items():
        cached = _cache.get(key)
        if is_miss(cached):
            pending.append(key)
        else:
            for index in indexes:
                results[index] = [entity.model_copy() for entity in cached]
    if pending:
        inferred = _run_batch(model, [key[0] for key in pending], labels, threshold)
        for key, entities in zip(pending, inferred, strict=True):
            _cache.set(key, tuple(entities))
            for index in positions[key]:
                results[index] = [entity.model_copy() for entity in entities]
    return results


def _windows(text: str) -> list[tuple[int, str]]:
    """(offset, piece) windows of at most CHUNK_WORDS words covering the whole text."""
    spans = [m.span() for m in _WORD.finditer(text)]
    if len(spans) <= CHUNK_WORDS:
        return [(0, text)]
    windows = []
    for first in range(0, len(spans), CHUNK_WORDS - CHUNK_OVERLAP):
        part = spans[first : first + CHUNK_WORDS]
        start, end = part[0][0], part[-1][1]
        windows.append((start, text[start:end]))
        if first + CHUNK_WORDS >= len(spans):
            break
    return windows


def _run_batch(
    model: GLiNER, texts: list[str], labels: list[str] | None, threshold: float | None
) -> list[list[Entity]]:
    # One batched forward pass over every window of every text instead of one call per item.
    windows = [_windows(text) for text in texts]
    raw = iter(
        model.inference(
            [piece for item in windows for _, piece in item],
            labels or DEFAULT_LABELS,
            threshold=threshold if threshold is not None else DEFAULT_THRESHOLD,
            batch_size=INFERENCE_BATCH_SIZE,
        )
    )
    return [_entities(_merge(text, item, raw)) for text, item in zip(texts, windows, strict=True)]


def _merge(text: str, windows: list[tuple[int, str]], raw: Iterator[list[dict]]) -> list[dict]:
    """Join the windows of one text into non-overlapping spans, as GLiNER returns for one text."""
    found = []
    for offset, piece in windows:
        stop = offset + len(piece)
        for e in next(raw):
            start, end = e["start"] + offset, e["end"] + offset
            # A span on a cut edge may be half an entity that the next window reads whole.
            cut = (start == offset > 0) or (end == stop < len(text))
            found.append((cut, -e["score"], {**e, "start": start, "end": end}))
    kept: list[dict] = []
    for _, _, e in sorted(found, key=lambda f: f[:2]):
        if all(e["end"] <= k["start"] or e["start"] >= k["end"] for k in kept):
            kept.append(e)
    return sorted(kept, key=lambda e: e["start"])


@app.get("/health")
def health():
    return {"status": "ok" if _model is not None else "loading", "model": MODEL_NAME}


@app.get("/cache/stats")
def cache_stats():
    return {"enabled": _cache.maxsize > 0, **_cache.stats()}


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest):
    model = _require_model()
    [entities] = _run_cached(model, [req.text], req.labels, req.threshold)
    return ExtractResponse(entities=entities)


@app.post("/extract/batch", response_model=BatchExtractResponse)
def extract_batch(req: BatchExtractRequest):
    model = _require_model()
    entities = _run_cached(model, [item.text for item in req.items], req.labels, req.threshold)
    return BatchExtractResponse(
        results={item.id: found for item, found in zip(req.items, entities, strict=True)}
    )
