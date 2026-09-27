"""Agent-side interception: the only way agents reach MCP tools.

``GatewayToolClient`` wraps a tool call into a ``ToolCallRequest`` and submits it either to an
in-process ``SecurityGateway`` or to the FastAPI service (``POST /tool-call``). Agents never hold
a reference to the tool implementations.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

import httpx

from app.gateway.gateway import SecurityGateway
from app.mcp.schemas import GatewayResponse, ToolCallContext, ToolCallRequest


def tool_output_text(result: Any) -> str | None:
    """The natural-language content of a tool result, forwarded as ``prior_tool_output``.

    A structured result is reduced to its string values (as the gateway's own tool-output scan does): the Python or
    JSON rendering of a dict looks like code to the injection classifier (a harmless table listing scored 0.79), while
    injected text inside a value — a file's content, a web page — is still forwarded and scanned.
    """
    if isinstance(result, str):
        return result
    from app.security.prompt_injection import extract_text_values

    text = "\n".join(t for t in extract_text_values(result) if t and t.strip())
    return text or None


class GatewayToolClient:
    def __init__(self, agent_id: str, gateway: SecurityGateway | None = None, api_url: str | None = None,
                 session_id: str | None = None, clock: "callable | None" = None,  # type: ignore[valid-type]
                 api_token: str | None = None) -> None:
        if gateway is None and api_url is None:
            raise ValueError("either an in-process gateway or an api_url is required")
        self.agent_id = agent_id
        self.gateway = gateway
        self.api_url = api_url.rstrip("/") if api_url else None
        self.session_id = session_id or f"{agent_id}-{uuid.uuid4().hex[:8]}"
        self.clock = clock or time.time
        self.last_output: str | None = None
        if api_token is None and api_url is not None:
            from app.config import get_settings
            api_token = get_settings().api_token
        self._headers = {"Authorization": f"Bearer {api_token}"} if api_token else {}

    def build_request(self, tool: str, parameters: dict[str, Any], *, prior_tool_output: str | None = None,
                      tool_description: str | None = None, user_task: str | None = None) -> ToolCallRequest:
        return ToolCallRequest(
            request_id=uuid.uuid4().hex, agent_id=self.agent_id, tool=tool, parameters=parameters,
            context=ToolCallContext(session_id=self.session_id, user_task=user_task,
                                    prior_tool_output=prior_tool_output, tool_description=tool_description,
                                    timestamp=self.clock()),
        )

    async def call(self, tool: str, parameters: dict[str, Any], **context: Any) -> GatewayResponse:
        req = self.build_request(tool, parameters, **context)
        if self.gateway is not None:
            resp = await self.gateway.handle(req)
        else:
            async with httpx.AsyncClient(timeout=60, headers=self._headers) as http:
                r = await http.post(f"{self.api_url}/tool-call", json=req.model_dump(mode="json"))
                r.raise_for_status()
                resp = GatewayResponse.model_validate(r.json())
        if resp.tool_result is not None:
            self.last_output = tool_output_text(resp.tool_result)
        return resp
