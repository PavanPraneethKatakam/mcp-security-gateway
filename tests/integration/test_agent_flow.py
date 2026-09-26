"""Agent → gateway integration.

Every demo agent talks to the tools through ``GatewayToolClient``, so each tool step in an
agent's plan must show up as exactly one audit event, and the normal (default) workflows must
not be blocked.
"""

from __future__ import annotations

import pytest

from app.agents.graph import AGENTS, build_system_graph, route_task, run_agent
from app.mcp.schemas import Decision

PERMITTED = {Decision.ALLOW.value, Decision.ALLOW_AND_LOG.value}
NON_BLOCKING = PERMITTED | {Decision.HUMAN_APPROVAL_REQUIRED.value, "LOCAL"}


@pytest.mark.parametrize("agent_id", sorted(AGENTS))
async def test_agent_workflow_calls_produce_audit_events(agent_id, gateway):
    result = await run_agent(agent_id, gateway=gateway)

    assert result["agent_id"] == agent_id
    assert result["task"]
    assert result["status"] != "blocked"
    assert result["steps"]
    assert agent_id in result["summary"]

    decisions = [step["decision"] for step in result["steps"]]
    assert Decision.BLOCK.value not in decisions
    assert all(decision in NON_BLOCKING for decision in decisions)

    tool_steps = [step for step in result["steps"] if step["tool"]]
    assert tool_steps

    events = gateway.store.list(limit=1000)
    assert len(events) == len(tool_steps)  # one event per gateway-mediated tool call
    assert {event.tool for event in events} == {step["tool"] for step in tool_steps}
    assert all(event.agent_id == agent_id for event in events)
    assert all(event.decision.value in NON_BLOCKING for event in events)

    sessions = {event.session_id for event in events}
    assert len(sessions) == 1
    if result["session_id"] is not None:
        assert result["session_id"] in sessions


async def test_supervisor_graph_runs_an_agent_through_the_gateway(gateway):
    agent_id = "research-agent"
    system = build_system_graph(gateway=gateway)

    state = await system.ainvoke({"task": AGENTS[agent_id].DEFAULT_TASK, "agent_id": agent_id})
    result = state["result"]

    assert result["agent_id"] == agent_id
    assert result["status"] != "blocked"
    assert result["steps"]

    events = gateway.store.list(limit=1000)
    assert events
    assert all(event.agent_id == agent_id for event in events)
    assert all(event.decision != Decision.BLOCK for event in events)


def test_supervisor_routing_prefers_admin_and_data_tasks():
    assert route_task("export the orders table") == "data-agent"
    assert route_task("update the customer config") == "admin-agent"
    assert route_task("summarise the research notes") == "research-agent"
