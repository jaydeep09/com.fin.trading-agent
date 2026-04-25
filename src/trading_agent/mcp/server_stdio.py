"""Optional stdio MCP server exposing the same tool contracts as MCPToolRegistry.

Run (after `pip install -e '.[mcp-server]'`):
  python -m trading_agent.mcp.server_stdio
"""

from __future__ import annotations

import json
import sys
from typing import Any, Optional

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import CallToolResult, TextContent, Tool
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "Install MCP extras: pip install -e '.[mcp-server]'"
    ) from e

from trading_agent.mcp.tools import default_registry

_server = Server("trading-agent-data")
_registry = default_registry()


@_server.list_tools()
async def _list_tools() -> list[Tool]:
    out: list[Tool] = []
    for spec in _registry.tool_schemas():
        out.append(
            Tool(
                name=spec["name"],
                description=spec.get("description", ""),
                inputSchema=spec.get("input_schema", {"type": "object", "properties": {}}),
            )
        )
    return out


@_server.call_tool()
async def _call_tool(name: str, arguments: Optional[dict[str, Any]]) -> list[TextContent]:
    try:
        payload = _registry.call(name, arguments or {})
    except KeyError as exc:
        return [TextContent(type="text", text=json.dumps({"error": str(exc)}))]
    return [TextContent(type="text", text=json.dumps(payload, default=str))]


async def _main() -> None:
    async with stdio_server() as streams:
        await _server.run(streams[0], streams[1], _server.create_initialization_options())


def main() -> None:
    import asyncio

    asyncio.run(_main())


if __name__ == "__main__":
    main()
