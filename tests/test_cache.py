from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from gliner_ner import main
from gliner_ner.cache import LRUCache, is_miss


@pytest.fixture
def fake_model(monkeypatch):
    model = MagicMock()
    lula = {"text": "Lula", "label": "pessoa", "score": 0.98, "start": 0, "end": 4}
    model.inference.side_effect = lambda texts, *_a, **_k: [
        [lula] if "Lula" in text else [] for text in texts
    ]
    monkeypatch.setattr(main.GLiNER, "from_pretrained", lambda *_a, **_k: model)
    yield model


@pytest.fixture
def client(fake_model):
    with TestClient(main.app) as test_client:
        yield test_client


def test_repeated_extract_is_served_from_cache(client, fake_model):
    first = client.post("/extract", json={"text": "Lula esteve em Franca"})
    second = client.post("/extract", json={"text": "Lula esteve em Franca"})
    assert first.status_code == second.status_code == 200
    assert second.json() == first.json()
    assert first.json()["entities"][0]["text"] == "Lula"
    fake_model.inference.assert_called_once()
    assert client.get("/cache/stats").json() == {
        "enabled": True,
        "size": 1,
        "max_size": main.CACHE_SIZE,
        "hits": 1,
        "misses": 1,
    }


def test_labels_and_threshold_are_part_of_the_cache_key(client, fake_model):
    client.post("/extract", json={"text": "Lula"})
    client.post("/extract", json={"text": "Lula", "labels": ["local"]})
    client.post("/extract", json={"text": "Lula", "threshold": 0.2})
    assert fake_model.inference.call_count == 3
    stats = client.get("/cache/stats").json()
    assert stats["size"] == 3
    assert stats["hits"] == 0
    assert stats["misses"] == 3


def test_batch_deduplicates_texts_and_reuses_cached_items(client, fake_model):
    repeated = client.post(
        "/extract/batch",
        json={
            "items": [
                {"id": "a", "text": "Lula esteve em Franca"},
                {"id": "b", "text": "Lula esteve em Franca"},
            ]
        },
    )
    assert repeated.status_code == 200
    body = repeated.json()["results"]
    assert body["a"] == body["b"]
    assert body["a"][0]["text"] == "Lula"
    fake_model.inference.assert_called_once()
    assert fake_model.inference.call_args.args[0] == ["Lula esteve em Franca"]

    mixed = client.post(
        "/extract/batch",
        json={
            "items": [
                {"id": "a", "text": "Lula esteve em Franca"},
                {"id": "c", "text": "nada para extrair"},
            ]
        },
    )
    assert mixed.status_code == 200
    assert mixed.json()["results"]["c"] == []
    assert fake_model.inference.call_count == 2
    assert fake_model.inference.call_args.args[0] == ["nada para extrair"]
    assert client.get("/cache/stats").json()["hits"] == 1


def test_disabled_cache_always_calls_the_model(fake_model, monkeypatch):
    monkeypatch.setattr(main, "_cache", LRUCache(0))
    with TestClient(main.app) as client:
        client.post("/extract", json={"text": "Lula"})
        client.post("/extract", json={"text": "Lula"})
        stats = client.get("/cache/stats").json()
    assert fake_model.inference.call_count == 2
    assert stats == {
        "enabled": False,
        "size": 0,
        "max_size": 0,
        "hits": 0,
        "misses": 0,
    }


def test_lifespan_resets_cache_between_runs(fake_model):
    with TestClient(main.app) as first_run:
        first_run.post("/extract", json={"text": "Lula"})
        assert first_run.get("/cache/stats").json()["size"] == 1
    with TestClient(main.app) as second_run:
        assert second_run.get("/cache/stats").json() == {
            "enabled": True,
            "size": 0,
            "max_size": main.CACHE_SIZE,
            "hits": 0,
            "misses": 0,
        }
        second_run.post("/extract", json={"text": "Lula"})
    assert fake_model.inference.call_count == 2


def test_lru_cache_evicts_least_recently_used_entry():
    cache = LRUCache(2)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1
    cache.set("c", 3)
    assert is_miss(cache.get("b"))
    assert cache.stats()["misses"] == 1
    assert cache.stats()["size"] == 2
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.stats()["hits"] == 3
