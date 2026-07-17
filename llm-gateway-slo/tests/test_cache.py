"""Semantic cache: exact/semantic hits, TTL, model-class isolation, per-key opt-out.

These use the deterministic HashingEmbedder (no model download, no torch) so cache *logic*
is tested in CI. Semantic *quality* at the chosen threshold is measured separately against a
labeled eval set in eval/run_cache_eval.py → docs/cache-eval.md.
"""

from gateway.cache import HashingEmbedder, SemanticCache
from gateway.config import RetrySettings
from gateway.schemas import ChatCompletionRequest, ChatMessage
from tests.conftest import make_config
from tests.mock_provider import OK, MockProvider


def _req(content, model="chat-default", **kw):
    return ChatCompletionRequest(
        model=model, messages=[ChatMessage(role="user", content=content)], **kw
    )


def _cache(threshold=0.95, ttl_s=1000.0, clock=None):
    import time

    return SemanticCache(
        HashingEmbedder(), similarity_threshold=threshold, ttl_s=ttl_s, clock=clock or time.time
    )


# -- unit: cache in isolation ---------------------------------------------


async def test_exact_key_ignores_whitespace_but_not_content():
    c = _cache()
    assert c.exact_key(_req("hello  world")) == c.exact_key(_req("hello world"))
    assert c.exact_key(_req("hello world")) != c.exact_key(_req("goodbye world"))


async def test_exact_key_separates_sampling_params():
    c = _cache()
    assert c.exact_key(_req("hi", temperature=0.0)) != c.exact_key(_req("hi", temperature=1.0))


async def test_miss_then_exact_hit():
    c = _cache()
    req = _req("what is the capital of France")
    hit, emb = await c.lookup(req)
    assert hit is None
    await c.insert(req, "Paris", _usage(), emb)

    hit, _ = await c.lookup(req)
    assert hit is not None
    assert hit.kind == "exact"
    assert hit.similarity == 1.0
    assert hit.content == "Paris"


async def test_semantic_hit_above_threshold():
    # HashingEmbedder: high token overlap → high cosine. Same tokens, reordered.
    c = _cache(threshold=0.9)
    await c.insert(_req("reset my password please"), "click here", _usage(), (
        await c.lookup(_req("reset my password please")))[1])
    hit, _ = await c.lookup(_req("please reset my password"))
    assert hit is not None
    assert hit.kind == "semantic"
    assert hit.similarity >= 0.9


async def test_no_hit_below_threshold():
    c = _cache(threshold=0.95)
    _, emb = await c.lookup(_req("the weather in Tokyo today"))
    await c.insert(_req("the weather in Tokyo today"), "sunny", _usage(), emb)
    hit, _ = await c.lookup(_req("quantum computing hardware roadmap"))
    assert hit is None


async def test_model_class_isolation():
    c = _cache(threshold=0.5)
    _, emb = await c.lookup(_req("same text", model="chat-default"))
    await c.insert(_req("same text", model="chat-default"), "A", _usage(), emb)
    # Identical text, different model class → must not be served the other's answer.
    hit, _ = await c.lookup(_req("same text", model="chat-fast"))
    assert hit is None


async def test_ttl_expiry():
    now = {"t": 100.0}
    c = _cache(ttl_s=50.0, clock=lambda: now["t"])
    req = _req("cache me")
    _, emb = await c.lookup(req)
    await c.insert(req, "value", _usage(), emb)
    now["t"] += 51.0  # past TTL
    hit, _ = await c.lookup(req)
    assert hit is None


# -- integration: cache in the service ------------------------------------


async def test_service_serves_second_identical_request_from_cache(make_service):
    cfg = make_config(retry=RetrySettings(max_attempts=1, base_delay_s=0, max_delay_s=0))
    provider = MockProvider("primary", [OK], reply="from-provider")
    providers = {"primary": provider, "secondary": MockProvider("secondary", [OK]),
                 "local": MockProvider("local", [OK])}
    service = make_service(providers, cfg=cfg, cache=_cache(threshold=0.99))

    r1 = await service.complete(_req("hello"))
    r2 = await service.complete(_req("hello"))
    assert r1.choices[0].message.content == "from-provider"
    assert r2.choices[0].message.content == "from-provider"
    assert provider.calls == 1  # second request never hit the provider


async def test_service_cache_opt_out_bypasses_cache(make_service):
    cfg = make_config(retry=RetrySettings(max_attempts=1, base_delay_s=0, max_delay_s=0))
    provider = MockProvider("primary", [OK], reply="x")
    providers = {"primary": provider, "secondary": MockProvider("secondary", [OK]),
                 "local": MockProvider("local", [OK])}
    service = make_service(providers, cfg=cfg, cache=_cache(threshold=0.99))

    await service.complete(_req("hello"), cache_enabled=False)
    await service.complete(_req("hello"), cache_enabled=False)
    assert provider.calls == 2  # cache disabled → both hit the provider


def _usage():
    from gateway.schemas import Usage

    return Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
