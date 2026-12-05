"""MCP server exposing the platform's read-only operations as tools.

    volplatform-mcp                 # stdio transport; any MCP client can launch it

Each call goes through `Platform.execute`: validated by the same contracts as the HTTP API
and written to the same hash-chained audit log, with actor "copilot". Errors come back as
tool errors (is_error = True) with the reason, so the model can ask for what is missing.
"""

from __future__ import annotations

import json

import anyio
import mcp_types as t
from mcp.server.lowlevel import Server
from pydantic import ValidationError

from volplatform import __version__
from volplatform.copilot.tools import to_operation, tool_specs
from volplatform.service.operations import OperationError, Platform
from volplatform.service.settings import Settings

ACTOR = "copilot"


def _error_text(e: Exception) -> str:
    if isinstance(e, ValidationError):
        bad = "; ".join(
            f"{'.'.join(map(str, x['loc'])) or 'input'}: {x['msg']}" for x in e.errors()[:6]
        )
        return f"invalid arguments: {bad}"
    return str(e) or type(e).__name__


def build_server(platform: Platform) -> Server:
    specs = tool_specs()
    allowed = {s["name"] for s in specs}

    async def list_tools(ctx, params):
        return t.ListToolsResult(
            tools=[t.Tool(name=s["name"], description=s["description"],
                          input_schema=s["input_schema"]) for s in specs]
        )  # fmt: skip

    async def call_tool(ctx, params):
        if params.name not in allowed:
            return t.CallToolResult(
                content=[t.TextContent(type="text", text=f"unknown tool {params.name!r}")],
                is_error=True,
            )
        op = to_operation(params.name)
        try:
            result = await anyio.to_thread.run_sync(
                platform.execute, op, params.arguments or {}, ACTOR
            )
        except (ValidationError, OperationError, ValueError) as e:
            return t.CallToolResult(
                content=[t.TextContent(type="text", text=_error_text(e))], is_error=True
            )
        return t.CallToolResult(
            content=[t.TextContent(type="text", text=json.dumps(result))],
            structured_content=result if isinstance(result, dict) else {"result": result},
            is_error=False,
        )

    return Server("volplatform", version=__version__, on_list_tools=list_tools,
                  on_call_tool=call_tool)  # fmt: skip


def main() -> None:
    from mcp.server.stdio import stdio_server

    platform = Platform(Settings.from_env())
    server = build_server(platform)

    async def run():
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    try:
        anyio.run(run)
    finally:
        platform.close()


if __name__ == "__main__":
    main()
