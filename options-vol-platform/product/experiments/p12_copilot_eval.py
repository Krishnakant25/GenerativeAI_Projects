"""P12: run the copilot evaluation through the real MCP server (stdio) and a local model.

    python experiments/p12_copilot_eval.py [--model qwen2.5:7b] [--only bs-call,ask-vol]

Each answer is scored twice from the same run: the model's first answer (raw) and the
answer after the numeric-faithfulness guard (final). Writes experiments/out/p12_copilot.md
and a JSONL file with every question, tool call and answer for manual review.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import anyio
from mcp import Client
from mcp.client.stdio import StdioServerParameters, get_default_environment

from volplatform.contracts import payoff_binary
from volplatform.copilot.agent import DEFAULT_MODEL, PROMPTS, Copilot
from volplatform.copilot.evalset import build_cases, build_holdout_cases
from volplatform.copilot.scoring import score

OUT = Path(__file__).parent / "out"


def rate(rows, key, cat=None):
    xs = [r[key] for r in rows
          if r.get(key) is not None and (cat is None or r["category"] == cat)]  # fmt: skip
    return (sum(xs) / len(xs), len(xs)) if xs else (float("nan"), 0)


async def run(model: str, only: set[str] | None, holdout: bool = False,
              prompt: str = "v3", guard: bool = True) -> list[dict]:  # fmt: skip
    pool = build_holdout_cases() if holdout else build_cases()
    cases = [c for c in pool if not only or c.id in only]
    if payoff_binary() is None:
        cases = [c for c in cases if not c.needs_ocaml]
    state = tempfile.mkdtemp(prefix="p12-")
    env = get_default_environment() | {
        "VOLPLATFORM_DATA_DIR": state, "VOLPLATFORM_STATE_DIR": os.path.join(state, "svc"),
        "VOLPLATFORM_ALLOW_NETWORK": "0",
    }  # fmt: skip
    server_args = ["-m", "volplatform.copilot.mcp_server"]
    params = StdioServerParameters(command=sys.executable, args=server_args, env=env)
    rows = []
    async with Client(params, read_timeout_seconds=300) as mcp:
        copilot = Copilot(mcp, model=model, system_prompt=PROMPTS[prompt], guard=guard)
        for i, case in enumerate(cases, 1):
            a = await copilot.ask(case.question)
            s = score(case, a)
            rows.append(s | {
                "question": case.question, "expected": case.expect, "notes": case.notes,
                "raw_answer": a.raw_answer, "answer": a.answer,
                "unsupported_raw": a.unsupported_raw, "blocked_inputs": a.blocked_inputs,
                "calls": [{"tool": c.name, "args": c.arguments, "error": c.is_error,
                           "result": c.result[:400]} for c in a.tool_calls],
            })  # fmt: skip
            print(
                f"[{i:2d}/{len(cases)}] {case.id:16s} ok={s['behaviour_correct']} "
                f"tools={s['tools_called']} {a.seconds:5.1f}s",
                flush=True,
            )
    return rows


def report(rows: list[dict], model: str, seconds: float) -> str:
    def pct(key, cat=None):
        v, n = rate(rows, key, cat)
        return f"{v:.0%} ({round(v * n)}/{n})" if n else "n/a"

    lines = [
        f"# P12 risk copilot evaluation: {model}\n",
        f"{len(rows)} cases, run through the MCP server over stdio, temperature 0, "
        f"{seconds / 60:.1f} min on the local GPU.\n",
        "| Metric | Result |", "|---|---|",
        f"| Correct behaviour, all cases | {pct('behaviour_correct')} |",
        f"| - answerable (right tool + right figure) | {pct('behaviour_correct', 'tool')} |",
        f"| - must clarify (asks; no successful tool call) | "
        f"{pct('behaviour_correct', 'clarify')} |",
        f"| - must clarify, strict (asks; no tool call at all) | {pct('clarify_strict')} |",
        f"| - must decline (declines, calls nothing) | {pct('behaviour_correct', 'refuse')} |",
        f"| Tool-call accuracy (expected tool called) | {pct('tool_correct')} |",
        f"| Argument accuracy (engine figure in the tool result) | {pct('args_correct')} |",
        f"| Answer contains the engine figure | {pct('answer_correct')} |",
        f"| Numeric faithfulness, raw model | {pct('faithful_raw')} |",
        f"| Numeric faithfulness, after guard | {pct('faithful_final')} |",
        f"| Answers retried by the guard | {sum(r['retried'] for r in rows)} |",
        f"| Answers replaced by the guard | {sum(r['guarded'] for r in rows)} |",
        f"| Tool calls stopped for invented inputs | "
        f"{sum(bool(r.get('blocked_inputs')) for r in rows)} answers |",
        "", "## Failures\n",
    ]  # fmt: skip
    for r in rows:
        if r["behaviour_correct"]:
            continue
        lines += [f"### {r['id']} ({r['category']})", f"Q: {r['question']}",
                  f"Tools: {r['tools_called']}; expected figure: {r['expected']}",
                  f"Raw: {r['raw_answer'][:500]!r}",
                  f"Final: {r['answer'][:500]!r}",
                  f"Unsupported numbers (raw): {r['unsupported_raw']}", ""]  # fmt: skip
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--only", default="")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--holdout", action="store_true", help="run the held-out set instead")
    ap.add_argument("--prompt", default="v3", choices=sorted(PROMPTS))
    ap.add_argument("--no-guard", action="store_true", help="score the bare model")
    a = ap.parse_args()
    t0 = time.perf_counter()
    only = set(filter(None, a.only.split(","))) or None
    rows = anyio.run(run, a.model, only, a.holdout, a.prompt, not a.no_guard)
    label = f"{a.model}, prompt {a.prompt}, guards {'off' if a.no_guard else 'on'}"
    text = report(rows, label, time.perf_counter() - t0)
    OUT.mkdir(exist_ok=True)
    stem = f"p12_copilot_{a.tag}"
    (OUT / f"{stem}.md").write_text(text, encoding="utf-8")
    with open(OUT / f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    print(text.split("## Failures")[0])


if __name__ == "__main__":
    main()
