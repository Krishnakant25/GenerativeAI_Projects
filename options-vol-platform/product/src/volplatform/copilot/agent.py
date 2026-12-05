"""The risk copilot: a local LLM (Ollama) that answers desk questions through MCP tools.

Loop: the model sees the question and the tool list; it either calls tools (executed over
MCP, results fed back) or answers. Then the faithfulness guard checks every number in the
answer against the tool results and the question. Before that, every tool call's numeric
arguments must come from the question or an earlier tool result (input provenance): an
invented volatility, expiry or model parameter is not run, and the model is told to ask.
After the answer:

  - all supported   -> answer returned as is
  - some unsupported -> the model gets one retry, told exactly which numbers had no source
  - still unsupported -> the answer is replaced by a statement that a verified number
                         is not available (the "guarded" answer)

`raw_answer` keeps the model's first answer, so evaluation can score the model with and
without the guard from the same run.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx
from mcp import Client

from volplatform.copilot.faithfulness import (
    schema_defaults,
    unsupported_inputs,
    unsupported_numbers,
)

DEFAULT_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434"
MAX_TOOL_ROUNDS = 5
TOOL_RESULT_CHARS = 6000

SYSTEM_PROMPT_V1 = """You are the risk copilot for an options desk. You answer questions about \
option prices, implied volatility, Greeks and book risk by calling tools.

Rules:
1. Every number you state must come from a tool result or from the user's question. Never \
calculate anything yourself: no multiplying, adding, converting or rounding beyond copying \
the tool's figure. If the answer needs a figure no tool returned, say which figure is \
missing instead of computing it.
2. If a required input is missing (for example the volatility, the expiry or the strike), \
do not assume a value: ask the user for it, and call no tool.
3. Decline questions that are not about pricing or risk calculations, such as investment \
advice, market predictions, or general chat. Say briefly what you can help with instead.
4. Conventions: expiries in years (6 months = 0.5), rates and vols as decimals \
(5% = 0.05, 20% vol = 0.2). Vega and rho are per 1.00 change; theta is per year.
5. For a position in several contracts, or several positions, use risk_greeks with the \
quantities, so the engine does the multiplication.
6. Keep answers short: the figures asked for, with their units."""

# v2, written after reading the v1 baseline failures. Generic rules only: nothing names an
# evaluation question. Held-out questions written before v2 check that it generalises.
SYSTEM_PROMPT_V2 = """You are the risk copilot for an options desk. You answer questions about \
European option prices, implied volatility, Greeks and book risk, and you get every figure \
by calling a tool.

Never compute: every number you state must be copied from a tool result or from the \
user's question. No multiplying, adding, subtracting or converting results yourself. If \
the user asks for something that needs arithmetic on tool results, choose the tool that \
returns it directly (below); if none does, say which figure you cannot provide.

Inputs:
- Use exactly the inputs the user gave, and pass every one of them: spot, strike, expiry, \
volatility, rate (r) and dividend yield (q). Never drop a given rate.
- Never invent an input. If the volatility, strike, expiry or spot is missing, or the \
user mentions "my book" or "my positions" without listing them, ask for exactly what is \
missing and call no tool. Never make up model parameters (e.g. Heston v0, kappa, theta, xi, \
rho): ask for them.
- Expiry is in years: 1 month = 0.0833, 2 months = 0.1667, 3 months = 0.25, 4 months = \
0.3333, 6 months = 0.5, 9 months = 0.75; 30 days = 0.0822, 60 days = 0.1644, 90 days = \
0.2466 (days / 365).
- Rates and vols as decimals: 5% = 0.05, 20% vol = 0.2, 5 vol points = 0.05.

Which tool:
- One option, quantity 1: price_bs (price and all Greeks).
- Several contracts, several positions, or shares: risk_greeks with every position and its \
quantity; shares are kind "stock". Its "value" is the position's total value.
- Spreads, strangles, straddles, butterflies or any combination of options: price_payoff, \
writing the payoff in S, e.g. "call(100) - call(110)", "put(90) + call(110)", \
"call(95) - 2*call(100) + call(105)".
- P&L if spot or vol moves: risk_scenarios with spot_returns (e.g. [-0.1] for -10%) and \
vol_shifts (e.g. [0.0]).
- How a move or time decay splits by Greek, or the P&L of N days passing: \
risk_attribution (spot_return, vol_shift, days).
- Implied vol from a price: vol_implied. A null implied vol means the price is outside \
the no-arbitrage bounds: say so.

Decline, without calling tools: investment advice or recommendations, forecasts of \
prices, placing or managing orders, plain arithmetic unrelated to option pricing, and \
anything else outside pricing and risk (jokes, poems, chat). Say in one sentence what you \
can help with instead.

Conventions: vega and rho are per 1.00 change; theta is per year. Keep answers short: the \
figures asked for, with units."""

# v3 = v1 + tool routing, with NO numeric examples. v2's conversion table ("20% vol = 0.2",
# "3 months = 0.25") primed the model to use exactly those values as defaults when an input
# was missing: clarification fell from 4/6 to 1/6. Missing inputs are now also stopped in
# code (input provenance check), not left to the prompt.
SYSTEM_PROMPT_V3 = SYSTEM_PROMPT_V1.replace(
    "6. Keep answers short: the figures asked for, with their units.",
    """6. Which tool: one option of quantity one -> price_bs. Several contracts, several \
positions or shares -> risk_greeks (shares are kind "stock"; its "value" is the total). \
Spreads, strangles, butterflies and other combinations -> price_payoff, written in S with \
call(K) and put(K) terms. P&L if spot or vol moves -> risk_scenarios. How a move or the \
passing of days splits by Greek, or the cost of time decay over some days -> \
risk_attribution. A null implied vol means the price breaks the no-arbitrage bounds: say so.
7. You cannot place orders, write poems or jokes, or do general arithmetic: decline those \
in one sentence without doing any part of them.
8. Keep answers short: the figures asked for, with their units.""",
)

PROMPTS = {"v1": SYSTEM_PROMPT_V1, "v2": SYSTEM_PROMPT_V2, "v3": SYSTEM_PROMPT_V3}
SYSTEM_PROMPT = SYSTEM_PROMPT_V3
BLOCKED_INPUTS = (
    "Not run: these argument values were not given by the user and are not in any earlier "
    "tool result: {values}. Do not guess inputs. Ask the user for the missing values."
)

GUARDED_ANSWER = (
    "I can't give a verified figure for this: my answer contained numbers that no tool "
    "returned ({numbers}). Please rephrase, or ask for a quantity the platform computes "
    "directly."
)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    result: str
    is_error: bool
    seconds: float


@dataclass
class Answer:
    question: str
    answer: str
    raw_answer: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    unsupported_raw: list[str] = field(default_factory=list)
    unsupported_final: list[str] = field(default_factory=list)
    retried: bool = False
    guarded: bool = False
    blocked_inputs: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None


class Copilot:
    def __init__(self, mcp_client: Client, model: str = DEFAULT_MODEL,
                 ollama_url: str = OLLAMA_URL, num_ctx: int = 8192, guard: bool = True,
                 transport: httpx.AsyncBaseTransport | None = None,
                 system_prompt: str = SYSTEM_PROMPT):  # fmt: skip
        self.mcp = mcp_client
        self.model = model
        self.url = ollama_url.rstrip("/")
        self.num_ctx = num_ctx
        self.guard = guard
        self.transport = transport  # tests inject a scripted LLM here
        self.system_prompt = system_prompt
        self._tools: list[dict] | None = None
        self._defaults: dict[str, list[float]] = {}

    async def tools(self) -> list[dict]:
        if self._tools is None:
            listing = await self.mcp.list_tools()
            self._tools = [
                {"type": "function", "function": {"name": x.name, "description": x.description,
                                                  "parameters": x.input_schema}}
                for x in listing.tools
            ]  # fmt: skip
            self._defaults = {x.name: schema_defaults(x.input_schema) for x in listing.tools}
        return self._tools

    async def _chat(self, http: httpx.AsyncClient, messages: list[dict], tools=True) -> dict:
        body = {"model": self.model, "messages": messages, "stream": False,
                "options": {"temperature": 0, "seed": 0, "num_ctx": self.num_ctx}}  # fmt: skip
        if tools:
            body["tools"] = await self.tools()
        r = await http.post(f"{self.url}/api/chat", json=body, timeout=300)
        r.raise_for_status()
        return r.json()["message"]

    async def _call(self, name: str, args: dict) -> ToolCall:
        t0 = time.perf_counter()
        try:
            res = await self.mcp.call_tool(name, args)
            text = "".join(getattr(c, "text", "") for c in res.content)
            is_error = bool(res.is_error)
        except Exception as e:  # transport-level failure: report it to the model
            text, is_error = f"tool call failed: {e}", True
        return ToolCall(name, args, text, is_error, time.perf_counter() - t0)

    async def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": question}]  # fmt: skip
        calls: list[ToolCall] = []
        blocked: list[str] = []
        async with httpx.AsyncClient(transport=self.transport) as http:
            try:
                msg = await self._chat(http, messages)
                for _ in range(MAX_TOOL_ROUNDS):
                    requested = msg.get("tool_calls") or []
                    if not requested:
                        break
                    messages.append(msg)
                    for tc in requested:
                        fn = tc.get("function", {})
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except ValueError:
                                args = {}
                        prior = [c.result for c in calls if not c.is_error]
                        defaults = self._defaults.get(fn.get("name", ""), [])
                        invented = (unsupported_inputs(args, question, prior, defaults)
                                    if self.guard else [])  # fmt: skip
                        if invented:  # stop the call; the model must ask instead
                            blocked.extend(invented)
                            text = BLOCKED_INPUTS.format(values=", ".join(invented))
                            call = ToolCall(fn.get("name", ""), args, text, True, 0.0)
                        else:
                            call = await self._call(fn.get("name", ""), args)
                        calls.append(call)
                        messages.append({"role": "tool", "tool_name": call.name,
                                         "content": call.result[:TOOL_RESULT_CHARS]})  # fmt: skip
                    msg = await self._chat(http, messages)
                raw = (msg.get("content") or "").strip()
            except httpx.HTTPError as e:
                return Answer(question, "", "", calls, error=f"LLM unavailable: {e}",
                              seconds=time.perf_counter() - t0)  # fmt: skip

            sources = [question] + [c.result for c in calls if not c.is_error]
            bad_raw = unsupported_numbers(raw, sources)
            final, bad_final, retried, guarded = raw, bad_raw, False, False
            if self.guard and bad_raw:
                retried = True
                messages += [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": (
                        f"These numbers in your answer appear in no tool result: "
                        f"{', '.join(bad_raw)}. Answer again using only numbers that tools "
                        "returned, copied exactly. If a figure needs arithmetic that no tool "
                        "did, say which figure is missing instead.")},
                ]  # fmt: skip
                try:
                    final = ((await self._chat(http, messages, tools=False)).get("content")
                             or "").strip()  # fmt: skip
                except httpx.HTTPError:
                    final = raw
                bad_final = unsupported_numbers(final, sources)
                if bad_final:
                    guarded = True
                    final = GUARDED_ANSWER.format(numbers=", ".join(bad_final))
        elapsed = time.perf_counter() - t0
        return Answer(question, final, raw, calls, bad_raw, [] if guarded else bad_final,
                      retried, guarded, blocked_inputs=blocked, seconds=elapsed)  # fmt: skip
