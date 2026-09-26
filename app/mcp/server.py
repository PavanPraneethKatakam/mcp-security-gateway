"""MCP servers built with the MCP Python SDK (mcp 2.x ``MCPServer``).

* ``build_tool_server()`` — the backend MCP server exposing the 10 sandboxed tools. Each tool
  carries its registry metadata (risk category, permissions, sensitivity, external flag) in
  the MCP ``meta`` field for auditing.
* ``build_gateway_proxy_server(gateway, agent_id)`` — an MCP server with the *same* tool
  signatures whose handlers route every call through the security gateway. An agent that
  connects to this proxy cannot reach a tool without passing the six security checks.

Run the backend standalone over stdio with ``python -m app.mcp.server``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import MCPServer

from app.config import get_policy
from app.mcp.schemas import Decision, ToolCallContext, ToolCallRequest
from app.mcp.tools import TOOL_METHODS, ToolError, get_sandbox

if TYPE_CHECKING:
    from app.gateway.gateway import SecurityGateway


def _tool_meta(name: str) -> dict[str, Any]:
    spec = get_policy().tools[name]
    return {
        "risk_category": spec.category,
        "base_risk": spec.base_risk,
        "required_permissions": spec.required_permissions,
        "accesses_sensitive_data": spec.accesses_sensitive_data,
        "external": spec.external,
        "audit": {"instrumented": True, "sandboxed": True},
    }


def build_tool_server() -> MCPServer:
    """Backend MCP server whose tools execute in the local sandbox."""
    server = MCPServer("mcp-sandbox-tools", instructions="Sandboxed tools for the MCP security gateway demo.")
    sandbox = get_sandbox()
    policy = get_policy()
    for name in TOOL_METHODS:
        server.add_tool(getattr(sandbox, name), name=name,
                        description=policy.tools[name].description, meta=_tool_meta(name))
    return server


def build_gateway_proxy_server(gateway: "SecurityGateway", agent_id: str,
                               session_id: str | None = None) -> MCPServer:
    """MCP server that enforces the gateway on every call made by ``agent_id``."""
    server = MCPServer(f"gateway-proxy-{agent_id}")
    sandbox = get_sandbox()
    policy = get_policy()

    def make_handler(name: str) -> Any:
        target = getattr(sandbox, name)

        @functools.wraps(target)
        async def handler(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise ToolError("positional arguments are not supported")
            resp = await gateway.handle(ToolCallRequest(
                agent_id=agent_id, tool=name, parameters=kwargs,
                context=ToolCallContext(session_id=session_id)))
            if resp.decision in (Decision.BLOCK, Decision.HUMAN_APPROVAL_REQUIRED):
                detail = f" (approval id {resp.approval_id})" if resp.approval_id else ""
                raise ToolError(f"{resp.decision.value} by security gateway, risk {resp.risk_score:.2f}{detail}: "
                                + "; ".join(resp.reasons[:3]))
            if resp.error:
                raise ToolError(resp.error)
            return resp.tool_result

        return handler

    for name in TOOL_METHODS:
        server.add_tool(make_handler(name), name=name, description=policy.tools[name].description,
                        meta=_tool_meta(name))
    return server


if __name__ == "__main__":
    build_tool_server().run()
