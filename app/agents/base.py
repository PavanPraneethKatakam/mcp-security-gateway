"""Shared LangGraph machinery for the demo agents.

Each agent is a small LangGraph ``StateGraph``::

    plan ──► act ──► observe ──┬──► act        (more steps and the last call was permitted)
                               └──► finish     (plan done, or the gateway blocked / held a call)

* ``plan`` turns the task into an ordered list of ``Step`` objects (deterministic, rule-based
  planners — no LLM is needed, which keeps demos and tests reproducible).
* ``act`` submits the next step through a ``GatewayToolClient``; agents never touch tool
  implementations, so **every** call is inspected by the security gateway.
* ``observe`` records the gateway decision and stops the workflow on BLOCK or
  HUMAN_APPROVAL_REQUIRED (a real agent would wait for the reviewer; the demo reports it).

Steps may compute their parameters from earlier results (``params_from``) and may run a local,
tool-free transformation (``local``) such as aggregating query rows before an export.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from app.gateway.interceptor import GatewayToolClient
from app.mcp.schemas import Decision

PERMITTED = {Decision.ALLOW.value, Decision.ALLOW_AND_LOG.value}


@dataclass
class Step:
    """One planned action: a gateway-mediated tool call or a local computation."""

    label: str
    tool: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    params_from: Callable[[dict[str, Any]], dict[str, Any]] | None = None   # results -> params
    local: Callable[[dict[str, Any]], Any] | None = None                    # results -> value
    tool_description: str | None = None      # description as advertised to the agent (poisoning test)


class AgentState(TypedDict, total=False):
    agent_id: str
    task: str
    plan: list[Step]
    cursor: int
    results: dict[str, Any]          # step label -> tool result / local value
    log: list[dict[str, Any]]        # one entry per executed step
    status: str                      # running | completed | blocked | awaiting_approval
    summary: str


Planner = Callable[[str], list[Step]]


def _short(value: Any, limit: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def build_agent_graph(agent_id: str, planner: Planner, client: GatewayToolClient) -> Any:
    """Compile the plan → act → observe loop for one agent bound to a gateway client."""

    def plan(state: AgentState) -> AgentState:
        return {"plan": planner(state["task"]), "cursor": 0, "results": {}, "log": [], "status": "running"}

    async def act(state: AgentState) -> AgentState:
        step = state["plan"][state["cursor"]]
        results = dict(state["results"])
        entry: dict[str, Any] = {"step": step.label, "tool": step.tool}
        if step.local is not None:
            results[step.label] = step.local(results)
            entry.update(decision="LOCAL", output=_short(results[step.label]))
        else:
            assert step.tool is not None, f"step {step.label!r} has neither tool nor local function"
            params = step.params_from(results) if step.params_from else step.params
            resp = await client.call(step.tool, params, user_task=state["task"],
                                     prior_tool_output=client.last_output,
                                     tool_description=step.tool_description)
            if resp.tool_result is not None:
                results[step.label] = resp.tool_result
            entry.update(decision=resp.decision.value, risk_score=resp.risk_score, scores=resp.scores,
                         reasons=resp.reasons[:3], event_id=resp.event_id, approval_id=resp.approval_id,
                         error=resp.error, output=_short(resp.tool_result) if resp.tool_result is not None else None)
        return {"results": results, "log": state["log"] + [entry], "cursor": state["cursor"] + 1}

    def observe(state: AgentState) -> AgentState:
        last = state["log"][-1]
        if last["decision"] == Decision.BLOCK.value:
            return {"status": "blocked"}
        if last["decision"] == Decision.HUMAN_APPROVAL_REQUIRED.value:
            return {"status": "awaiting_approval"}
        if last.get("error"):
            return {"status": "failed"}
        if state["cursor"] >= len(state["plan"]):
            return {"status": "completed"}
        return {}

    def route(state: AgentState) -> str:
        return "act" if state.get("status") == "running" else "finish"

    def finish(state: AgentState) -> AgentState:
        done = sum(1 for e in state["log"] if e["decision"] in PERMITTED or e["decision"] == "LOCAL")
        last = state["log"][-1] if state["log"] else {}
        summary = f"{agent_id}: {state['status']} after {len(state['log'])}/{len(state['plan'])} steps " \
                  f"({done} permitted)"
        if state["status"] in ("blocked", "awaiting_approval"):
            summary += f"; gateway {last['decision']} on {last['tool']} (risk {last['risk_score']:.2f})"
        elif state["status"] == "failed":
            summary += f"; tool error on {last['tool']}: {last['error']}"
        return {"summary": summary}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("act", act)
    graph.add_node("observe", observe)
    graph.add_node("finish", finish)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", lambda s: "act" if s["plan"] else "finish", ["act", "finish"])
    graph.add_edge("act", "observe")
    graph.add_conditional_edges("observe", route, ["act", "finish"])
    graph.add_edge("finish", END)
    return graph.compile()


def first_match_path(results: dict[str, Any], label: str, default: str) -> str:
    """Path of the first ``search_files`` hit stored under ``label`` (or ``default``)."""
    matches = (results.get(label) or {}).get("matches") or []
    return matches[0]["path"] if matches else default
