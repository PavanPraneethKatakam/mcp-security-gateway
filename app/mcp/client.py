"""MCP client used by the gateway to execute approved tool calls.

The gateway never calls tool functions directly: it speaks MCP (``list_tools`` / ``call_tool``)
to the backend server, so the backend could be swapped for a remote MCP server by passing a
URL or ``StdioServerParameters`` instead of the in-process server object.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import Client
from mcp.server.mcpserver import MCPServer

from app.gateway.gateway import ToolExecutionError


def _parse_result(result: Any) -> Any:
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        # MCPServer wraps non-dict returns as {"result": ...}
        return structured.get("result", structured) if isinstance(structured, dict) and len(structured) == 1 \
            and "result" in structured else structured
    texts = [c.text for c in result.content if getattr(c, "type", None) == "text"]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except (json.JSONDecodeError, ValueError):
        return joined


class MCPToolExecutor:
    """Executes tools on an MCP server via the MCP SDK client."""

    def __init__(self, server: MCPServer | str | Any, read_timeout_seconds: float = 30.0) -> None:
        self.server = server
        self.read_timeout_seconds = read_timeout_seconds

    async def call(self, tool: str, arguments: dict[str, Any]) -> Any:
        async with Client(self.server, read_timeout_seconds=self.read_timeout_seconds) as client:
            result = await client.call_tool(tool, arguments)
        if result.is_error:
            text = " ".join(getattr(c, "text", "") for c in result.content)
            raise ToolExecutionError(text.strip() or f"tool '{tool}' failed")
        return _parse_result(result)

    async def list_tools(self) -> list[dict[str, Any]]:
        async with Client(self.server) as client:
            tools = await client.list_tools()
        return [{"name": t.name, "description": t.description, "meta": getattr(t, "meta", None)}
                for t in tools.tools]
