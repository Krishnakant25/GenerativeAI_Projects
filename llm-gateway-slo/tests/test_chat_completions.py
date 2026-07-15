"""HTTP-level tests of the OpenAI-compatible endpoint (auth, shape, errors)."""

from tests.mock_provider import OK, SERVER_ERROR, MockProvider

AUTH = {"Authorization": "Bearer dev-key-local"}


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_happy_path_returns_openai_shape(client):
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "chat-default"
    assert body["choices"][0]["message"]["content"] == "from-primary"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert set(body["usage"]) == {"prompt_tokens", "completion_tokens", "total_tokens"}
    assert body["id"].startswith("chatcmpl-")


async def test_missing_auth_rejected(client):
    resp = await client.post(
        "/v1/chat/completions",
        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401


async def test_invalid_key_rejected(client):
    resp = await client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer wrong"},
        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 401


async def test_model_not_permitted_for_key(client):
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "chat-secret", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 403


async def test_streaming_rejected_until_supported(client):
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={
            "model": "chat-default",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 400


async def test_fallback_visible_over_http(client):
    # Make primary + secondary fail so the request lands on local.
    client._providers["primary"] = MockProvider("primary", [SERVER_ERROR])
    client._providers["secondary"] = MockProvider("secondary", [SERVER_ERROR])
    client._providers["local"] = MockProvider("local", [OK], reply="from-local")
    resp = await client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "from-local"
