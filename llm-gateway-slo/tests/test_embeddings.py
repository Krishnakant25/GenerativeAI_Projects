"""/v1/embeddings: OpenAI-shaped local embeddings served by the cache embedder."""

from __future__ import annotations

import pytest
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from gateway.cache.embedder import HashingEmbedder
from gateway.main import _configure, app
from tests.mock_provider import OK, MockProvider

AUTH = {"Authorization": "Bearer dev-key-local"}


@pytest.fixture
async def embed_client(config, trace_store):
    providers = {
        "primary": MockProvider("primary", [OK]),
        "secondary": MockProvider("secondary", [OK]),
        "local": MockProvider("local", [OK]),
    }
    _configure(app, config, providers, trace_store, embedder=HashingEmbedder(dim=32))
    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac
    app.state.configured = False


async def test_single_string_input(embed_client):
    resp = await embed_client.post(
        "/v1/embeddings", headers=AUTH, json={"model": "anything", "input": "hello world"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert body["model"] == "local/hashing"  # reports the embedder actually used
    assert len(body["data"]) == 1
    assert body["data"][0]["object"] == "embedding"
    assert len(body["data"][0]["embedding"]) == 32
    assert body["usage"]["prompt_tokens"] >= 1


async def test_list_input_preserves_order(embed_client):
    resp = await embed_client.post(
        "/v1/embeddings",
        headers=AUTH,
        json={"model": "anything", "input": ["first text", "second text", "third text"]},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert [item["index"] for item in data] == [0, 1, 2]
    assert all(len(item["embedding"]) == 32 for item in data)


async def test_identical_text_embeds_identically(embed_client):
    resp = await embed_client.post(
        "/v1/embeddings", headers=AUTH, json={"model": "m", "input": ["same", "same"]}
    )
    a, b = (item["embedding"] for item in resp.json()["data"])
    assert a == b


async def test_empty_input_rejected(embed_client):
    resp = await embed_client.post(
        "/v1/embeddings", headers=AUTH, json={"model": "m", "input": []}
    )
    assert resp.status_code == 400


async def test_auth_required(embed_client):
    resp = await embed_client.post("/v1/embeddings", json={"model": "m", "input": "hi"})
    assert resp.status_code == 401


async def test_503_when_no_embedder_configured(client):
    # The default test app (conftest ``client``) wires no embedder.
    resp = await client.post("/v1/embeddings", headers=AUTH, json={"model": "m", "input": "hi"})
    assert resp.status_code == 503
