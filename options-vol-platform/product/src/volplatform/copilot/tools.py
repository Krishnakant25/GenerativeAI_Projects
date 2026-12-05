"""The copilot's tools: read-only platform operations, with compact JSON schemas.

Tool names use underscores (`price_bs`) because several LLM tool-calling formats reject
dots; `to_operation` maps them back. Schemas come from the same Pydantic contracts the
API validates with, so the copilot cannot call anything with inputs the API would refuse.
"""

from __future__ import annotations

import copy

from volplatform.service.operations import OPERATIONS

# Read-only by design: the copilot answers questions, it never fits, promotes or fetches.
COPILOT_OPERATIONS = (
    "price.bs",
    "vol.implied",
    "price.heston",
    "price.payoff",
    "risk.greeks",
    "risk.scenarios",
    "risk.var",
    "risk.attribution",
    "models.list",
    "data.snapshots",
)

TOOL_HINTS = {
    "price.bs": "Use for the price or Greeks of ONE European option.",
    "risk.greeks": "Use for a book (several positions, or quantities other than 1): value "
    "and Greeks. For a flat-vol market give market = {spot, vol, r}.",
    "risk.scenarios": "P&L of a book under spot moves (spot_returns, e.g. -0.1 = -10%) and "
    "parallel vol shifts (vol_shifts, e.g. 0.05 = +5 vol points).",
    "risk.var": "1-day VaR and expected shortfall of a book. With no return history, use "
    "simulate = {annual_vol}.",
    "risk.attribution": "Explain a move's P&L by delta, gamma, vega, theta.",
}


def to_tool_name(op: str) -> str:
    return op.replace(".", "_")


def to_operation(tool: str) -> str:
    return tool.replace("_", ".", 1)


def compact_schema(schema: dict) -> dict:
    """Inline $refs, drop titles, and turn Optional (anyOf [X, null]) into X.

    Small models handle flat schemas far better than $ref graphs.
    """
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, list):
            return [walk(x) for x in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
        if "anyOf" in node:
            options = [o for o in node["anyOf"] if o.get("type") != "null"]
            if len(options) == 1:
                merged = {k: v for k, v in node.items() if k != "anyOf"}
                return walk({**options[0], **merged})
        return {k: walk(v) for k, v in node.items() if k not in ("title", "$defs")}

    return walk(schema)


def tool_specs() -> list[dict]:
    out = []
    for name in COPILOT_OPERATIONS:
        op = OPERATIONS[name]
        desc = op.summary + (" " + TOOL_HINTS[name] if name in TOOL_HINTS else "")
        out.append({"name": to_tool_name(name), "description": desc,
                    "input_schema": compact_schema(op.schema.model_json_schema())})  # fmt: skip
    return out
