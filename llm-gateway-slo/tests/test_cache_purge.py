"""Cache invalidation groups: targeted per-key purges + the admin endpoint."""

from __future__ import annotations

from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient

from gateway.cache import SemanticCache
from gateway.cache.embedder import HashingEmbedder
from gateway.main import _configure, app
from gateway.schemas import ChatCompletionRequest, ChatMessage, Usage
from tests.mock_provider import OK, MockProvider

USAGE = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)


def _request(text: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="chat-default", messages=[ChatMessage(role="user", content=text)]
    )


def _cache() -> SemanticCache:
    # Threshold 1.01 disables semantic hits; these tests only exercise exact-match + purge.
    return SemanticCache(HashingEmbedder(dim=64), similarity_threshold=1.01)


async def _insert(cache: SemanticCache, text: str, content: str, group: str) -> None:
    _, embedding = await cache.lookup(_request(text))
    await cache.insert(_request(text), content, USAGE, embedding, group=group)


async def test_purge_removes_only_that_group():
    cache = _cache()
    await _insert(cache, "question from key a", "answer-a", group="key-a")
    await _insert(cache, "question from key b", "answer-b", group="key-b")

    assert await cache.purge("key-a") == 1

    hit_a, _ = await cache.lookup(_request("question from key a"))
    hit_b, _ = await cache.lookup(_request("question from key b"))
    assert hit_a is None  # purged
    assert hit_b is not None and hit_b.content == "answer-b"  # untouched


async def test_purge_all():
    cache = _cache()
    await _insert(cache, "one", "r1", group="key-a")
    await _insert(cache, "two", "r2", group="key-b")
    assert await cache.purge() == 2
    assert (await cache.lookup(_request("one")))[0] is None


async def test_purge_unknown_group_is_a_noop():
    cache = _cache()
    await _insert(cache, "one", "r1", group="key-a")
    assert await cache.purge("nobody") == 0
    assert (await cache.lookup(_request("one")))[0] is not None


async def test_service_tags_inserts_with_the_key(make_service, config):
    """The request path inserts under the calling key's group, so a key can purge itself."""
    cache = _cache()
    providers = {
        "primary": MockProvider("primary", [OK], reply="fresh"),
        "secondary": MockProvider("secondary", [OK]),
        "local": MockProvider("local", [OK]),
    }
    service = make_service(providers, cache=cache)
    policy = config.keys[0]  # name == "local-dev"

    await service.complete(_request("what is up"), policy=policy)
    assert await cache.purge(policy.name) == 1  # the entry carries the key's group


async def test_admin_purge_endpoint(config, trace_store):
    cache = _cache()
    await _insert(cache, "cached question", "cached answer", group="local-dev")
    providers = {
        "primary": MockProvider("primary", [OK]),
        "secondary": MockProvider("secondary", [OK]),
        "local": MockProvider("local", [OK]),
    }
    _configure(app, config, providers, trace_store, cache)
    async with LifespanManager(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/admin/cache/purge", json={"group": "local-dev"})
            assert resp.status_code == 200
            assert resp.json() == {"purged": 1, "group": "local-dev"}

            resp = await client.post("/admin/cache/purge", json={})
            assert resp.json() == {"purged": 0, "group": None}  # already empty
    app.state.configured = False
