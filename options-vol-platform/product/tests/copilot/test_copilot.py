"""The MCP server and the agent loop, with a scripted LLM standing in for Ollama."""

import json

import anyio
import httpx
import pytest

pytest.importorskip("mcp")
from mcp import Client  # noqa: E402

from volplatform.copilot.agent import Copilot  # noqa: E402
from volplatform.copilot.mcp_server import build_server  # noqa: E402
from volplatform.copilot.tools import COPILOT_OPERATIONS, tool_specs  # noqa: E402
from volplatform.service.operations import Platform  # noqa: E402
from volplatform.service.settings import Settings  # noqa: E402

CALL = {"spot": 100, "strike": 100, "T": 1, "r": 0.05, "sigma": 0.2, "option_type": "call"}


@pytest.fixture
def platform(tmp_path):
    p = Platform(Settings(tmp_path / "d", tmp_path / "s", tmp_path / "m"))
    yield p
    p.close()


def run(coro):
    return anyio.run(lambda: coro)


def test_tools_are_read_only_and_schemas_are_flat():
    specs = tool_specs()
    assert {s["name"] for s in specs} == {o.replace(".", "_") for o in COPILOT_OPERATIONS}
    writes = ("models.promote", "data.collect", "surface.fit", "calibrate.heston")
    assert not any(n in COPILOT_OPERATIONS for n in writes)
    assert all("$ref" not in json.dumps(s["input_schema"]) for s in specs)


def test_mcp_server_executes_through_the_audited_platform(platform):
    async def go():
        async with Client(build_server(platform)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            ok = await c.call_tool("price_bs", CALL)
            bad = await c.call_tool("price_bs", {**CALL, "sigma": -1})
            nope = await c.call_tool("models_promote", {})
            return names, ok, bad, nope

    names, ok, bad, nope = run(go())
    assert "price_bs" in names and "models_promote" not in names
    assert json.loads(ok.content[0].text)["price"] == pytest.approx(10.450583572)
    assert bad.is_error and "sigma" in bad.content[0].text
    assert nope.is_error
    actors = {r["actor"] for r in platform.audit.tail(5)}
    assert actors == {"copilot"} and platform.audit.verify()["ok"]


def scripted_llm(replies):
    """An Ollama stand-in: returns the scripted messages in order and records requests."""
    seen = []

    def handler(request: httpx.Request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": replies[len(seen) - 1]})

    return httpx.MockTransport(handler), seen


def tool_call(name, args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": name, "arguments": args}}]}  # fmt: skip


def ask(platform, replies, question="Price a 1y ATM call, spot 100, vol 20%, rate 5%."):
    transport, seen = scripted_llm(replies)

    async def go():
        async with Client(build_server(platform)) as c:
            return await Copilot(c, transport=transport).ask(question)

    return run(go()), seen


def test_faithful_answer_passes_untouched(platform):
    answer = {"role": "assistant", "content": "The call is worth 10.45."}
    a, seen = ask(platform, [tool_call("price_bs", CALL), answer])
    assert a.answer == "The call is worth 10.45." and not a.retried and not a.guarded
    assert [c.name for c in a.tool_calls] == ["price_bs"]
    assert seen[1]["messages"][-1]["role"] == "tool"  # the result went back to the model


def test_fabricated_number_triggers_retry_then_fix(platform):
    q = "What do 25 contracts of a 1y ATM call cost? Spot 100, vol 20%, rate 5%."
    a, seen = ask(platform, [
        tool_call("price_bs", CALL),
        {"role": "assistant", "content": "25 contracts cost 261.26."},
        {"role": "assistant", "content": "One contract is worth 10.45; the total for 25 is "
                                         "not something a tool returned."},
    ], question=q)  # fmt: skip
    assert a.retried and not a.guarded and a.unsupported_raw == ["261.26"]
    assert "261.26" in seen[2]["messages"][-1]["content"]


def test_persistent_fabrication_is_replaced_by_a_guarded_answer(platform):
    a, _ = ask(platform, [
        tool_call("price_bs", CALL),
        {"role": "assistant", "content": "It is 11.20."},
        {"role": "assistant", "content": "Sorry: it is 11.20."},
    ])  # fmt: skip
    assert a.guarded and "11.20" in a.answer and "can't give a verified figure" in a.answer


def test_guard_can_be_disabled_for_baseline_scoring(platform):
    transport, _ = scripted_llm([{"role": "assistant", "content": "About 11.2."}])

    async def go():
        async with Client(build_server(platform)) as c:
            return await Copilot(c, transport=transport, guard=False).ask("price it")

    a = run(go())
    assert a.answer == "About 11.2." and a.unsupported_raw == ["11.2"] and not a.retried


def test_copilot_ask_through_the_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from volplatform.copilot import cli
    from volplatform.copilot.agent import Answer, ToolCall
    from volplatform.service.app import create_app

    async def fake_ask(platform, question, model, url):
        return Answer(question, "It is worth 10.45.", "It is worth 10.45.",
                      [ToolCall("price_bs", CALL, '{"price": 10.45}', False, 0.1)])  # fmt: skip

    monkeypatch.setattr(cli, "ask", fake_ask)
    s = Settings(tmp_path / "d", tmp_path / "s", tmp_path / "m")
    with TestClient(create_app(s)) as c:
        r = c.post("/api/v1/ops/copilot.ask", json={"question": "price it"}).json()
    assert r["answer"] == "It is worth 10.45." and r["verified"]
    assert r["tool_calls"][0]["tool"] == "price_bs"


def test_copilot_ask_reports_a_missing_model_server(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from volplatform.service.app import create_app

    monkeypatch.setenv("VOLPLATFORM_OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens
    s = Settings(tmp_path / "d", tmp_path / "s", tmp_path / "m")
    with TestClient(create_app(s)) as c:
        r = c.post("/api/v1/ops/copilot.ask", json={"question": "price it"})
    assert r.status_code == 503 and "copilot unavailable" in r.json()["detail"]


def test_invented_input_is_not_run_and_the_model_is_told_to_ask(platform):
    q = "Price a 6-month put, spot 100, strike 95."
    a, seen = ask(platform, [
        tool_call("price_bs", {"spot": 100, "strike": 95, "T": 0.5, "sigma": 0.2,
                               "option_type": "put"}),
        {"role": "assistant", "content": "What volatility should I use?"},
    ], question=q)  # fmt: skip
    assert a.blocked_inputs == ["sigma=0.2"]
    assert a.tool_calls[0].is_error and "Ask the user" in a.tool_calls[0].result
    assert platform.audit.tail(5) == []  # nothing reached the engine
    assert a.answer == "What volatility should I use?"
