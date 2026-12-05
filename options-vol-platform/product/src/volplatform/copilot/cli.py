"""`volplatform-copilot "question"`: ask the copilot from a terminal.

Starts the MCP server in-process over the platform configured by the environment, so the
tool calls are audited exactly as through the API.
"""

from __future__ import annotations

import argparse
import json

import anyio
from mcp import Client

from volplatform.copilot.agent import DEFAULT_MODEL, OLLAMA_URL, Copilot
from volplatform.copilot.mcp_server import build_server
from volplatform.service.operations import Platform
from volplatform.service.settings import Settings


async def ask(platform: Platform, question: str, model: str = DEFAULT_MODEL,
              ollama_url: str = OLLAMA_URL):  # fmt: skip
    async with Client(build_server(platform)) as c:
        return await Copilot(c, model=model, ollama_url=ollama_url).ask(question)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="volplatform-copilot")
    ap.add_argument("question")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--show-tools", action="store_true")
    a = ap.parse_args(argv)
    platform = Platform(Settings.from_env())
    try:
        ans = anyio.run(ask, platform, a.question, a.model)
    finally:
        platform.close()
    if a.show_tools:
        for c in ans.tool_calls:
            print(f"[{c.name}] {json.dumps(c.arguments)}\n  -> {c.result[:300]}")
    print(ans.error or ans.answer)
    return 1 if ans.error else 0


if __name__ == "__main__":
    raise SystemExit(main())
