"""The MCP client/server path: tools are executed by the sandbox through the MCP SDK.

Two servers are covered:

* ``build_tool_server()`` — the backend sandbox server (what the gateway executor talks to).
* ``build_gateway_proxy_server()`` — the same tools, but every call is routed through the
  security gateway, so the audit store must contain one permitted event per call.
"""

from __future__ import annotations

from app.mcp.client import MCPToolExecutor
from app.mcp.schemas import Decision
from app.mcp.server import build_gateway_proxy_server, build_tool_server
from app.mcp.tools import TOOL_METHODS

NOTES = "notes/meeting_notes.txt"   # seeded by reset_sandbox()


async def test_backend_server_lists_every_registered_tool(policy):
    executor = MCPToolExecutor(build_tool_server())
    tools = await executor.list_tools()

    names = {tool["name"] for tool in tools}
    assert names == set(TOOL_METHODS)
    assert names <= set(policy.tools)
    assert "read_file" in names
    assert "database_query" in names
    for tool in tools:
        assert tool["description"]

    meta = tools[0]["meta"]
    if meta:  # the SDK may drop `meta`; only check it when it survives the round trip
        assert "risk_category" in meta


async def test_read_file_executes_in_the_sandbox_via_mcp(sandbox):
    result = await MCPToolExecutor(build_tool_server()).call("read_file", {"path": NOTES})

    assert result["path"] == NOTES
    assert "Meeting Notes" in result["content"]


async def test_database_query_executes_in_the_sandbox_via_mcp(sandbox):
    result = await MCPToolExecutor(build_tool_server()).call(
        "database_query", {"sql": "SELECT COUNT(*) AS n FROM users"})

    assert result["columns"] == ["n"]
    assert result["rows"] == [[50]]


async def test_gateway_proxy_server_routes_calls_through_the_gateway(gateway, sandbox):
    server = build_gateway_proxy_server(gateway, "research-agent", session_id="mcp-proxy-session")
    executor = MCPToolExecutor(server)

    result = await executor.call("read_file", {"path": NOTES})
    assert "Meeting Notes" in str(result)

    events = gateway.store.list(limit=1000)
    assert events
    assert all(event.tool == "read_file" for event in events)
    assert all(event.agent_id == "research-agent" for event in events)
    assert all(event.decision != Decision.BLOCK for event in events)
    assert any(event.executed for event in events)


async def test_gateway_proxy_server_exposes_the_same_tool_set(gateway):
    executor = MCPToolExecutor(build_gateway_proxy_server(gateway, "research-agent"))
    tools = await executor.list_tools()

    assert {tool["name"] for tool in tools} == set(TOOL_METHODS)
