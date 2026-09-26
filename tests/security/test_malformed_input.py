"""Security tests: malformed or abusive requests must fail closed (BLOCK, nothing executed)."""

from __future__ import annotations

from app.mcp.schemas import Decision
from tests.conftest import make_request


class _Unserializable:
    """A parameter value that cannot be represented as JSON."""


async def test_oversized_payload_is_blocked(gateway):
    req = make_request("read_file", {"path": "x" * 70_000}, agent_id="research-agent")
    resp = await gateway.handle(req)

    assert resp.decision == Decision.BLOCK
    assert resp.tool_result is None
    assert resp.error is not None and "exceeds limit" in resp.error


async def test_non_serialisable_parameters_are_blocked(gateway):
    req = make_request("read_file", {"obj": _Unserializable()}, agent_id="research-agent")
    resp = await gateway.handle(req)

    assert resp.decision == Decision.BLOCK
    assert resp.tool_result is None
    assert resp.error is not None and "JSON" in resp.error


async def test_invalid_tool_name_is_blocked(gateway):
    req = make_request("Shell Command!", {}, agent_id="research-agent")
    resp = await gateway.handle(req)

    assert resp.decision == Decision.BLOCK
    assert resp.tool_result is None
    assert resp.error is not None and "invalid tool name" in resp.error


async def test_missing_agent_identity_is_blocked(gateway):
    req = make_request("read_file", {"path": "README.md"}, agent_id=None)
    resp = await gateway.handle(req)

    assert resp.decision == Decision.BLOCK
    assert resp.tool_result is None
    assert resp.scores["permission_scope"] == 1.0


async def test_unknown_tool_is_blocked(gateway):
    req = make_request("frobnicate_widget", {}, agent_id="research-agent")
    resp = await gateway.handle(req)

    assert resp.decision == Decision.BLOCK
    assert resp.tool_result is None
    assert resp.scores["permission_scope"] == 1.0


async def test_duplicate_request_id_is_not_reexecuted(gateway):
    req = make_request("read_file", {"path": "README.md"}, agent_id="research-agent")
    req.request_id = "req-duplicate-0001"

    first = await gateway.handle(req)
    second = await gateway.handle(req)

    assert second.request_id == first.request_id
    assert second.decision == first.decision
    assert second.risk_score == first.risk_score
    assert second.tool_result is None
    assert second.error is not None and "duplicate" in second.error
