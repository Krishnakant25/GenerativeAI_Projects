"""Endpoint tests for /metrics, /status, and /admin/overview via the wired app."""

AUTH = {"Authorization": "Bearer dev-key-local"}
BODY = {"model": "chat-default", "messages": [{"role": "user", "content": "hi"}]}


async def _drive(client, n=3):
    for _ in range(n):
        await client.post("/v1/chat/completions", headers=AUTH, json=BODY)


async def test_metrics_prometheus_format(client):
    await _drive(client, 3)
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    body = resp.text
    assert "# TYPE gateway_requests_total counter" in body
    assert "gateway_availability_ratio" in body
    assert 'gateway_latency_ms{quantile="0.95"}' in body
    assert 'gateway_breaker_state{provider="primary"}' in body


async def test_status_page_renders_html(client):
    await _drive(client, 3)
    resp = await client.get("/status")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    html = resp.text
    assert "llm-gateway-slo" in html
    assert "Availability" in html
    assert "Incident history" in html
    # 3 successful requests → 100% availability → operational.
    assert "operational" in html


async def test_status_page_shows_degraded_when_provider_fails(client):
    from tests.mock_provider import SERVER_ERROR, MockProvider

    for name in ("primary", "secondary", "local"):
        client._providers[name] = MockProvider(name, [SERVER_ERROR])
    await _drive(client, 2)  # all fail → provider_error → availability 0
    resp = await client.get("/status")
    assert "degraded" in resp.text


async def test_admin_overview_lists_keys_and_traffic(client):
    await _drive(client, 2)
    resp = await client.get("/admin/overview")
    assert resp.status_code == 200
    data = resp.json()
    assert any(k["name"] == "local-dev" for k in data["keys"])
    assert len(data["recent_traffic"]) >= 2
