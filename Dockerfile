# Build stage: uv resolves and installs the locked deps into /app/.venv.
FROM python:3.12-slim AS build

WORKDIR /app
RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-editable --no-cache

COPY src/ src/

# Runtime: only the virtualenv and the source, without uv or its cache.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app/src \
    HF_HOME=/tmp/hf-cache \
    PYTHONUNBUFFERED=1 \
    PATH=/app/.venv/bin:$PATH

RUN groupadd --system app \
    && useradd --system --gid app --home-dir /app --no-create-home app \
    && mkdir -p /tmp/hf-cache \
    && chown app:app /tmp/hf-cache

COPY --from=build /app/.venv /app/.venv
COPY src/ src/

USER app

EXPOSE 8080

CMD ["uvicorn", "gliner_ner.main:app", "--host=0.0.0.0", "--port=8080"]
