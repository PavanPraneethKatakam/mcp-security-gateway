"""Multi-agent LangGraph: a supervisor routes a task to the Research, Data or Admin agent.

    START ──► route ──┬──► research-agent ──┐
                      ├──► data-agent ──────┼──► END
                      └──► admin-agent ─────┘

Each agent node runs that agent's own plan → act → observe subgraph (``app.agents.base``) with a
``GatewayToolClient``, so every tool call goes through the security gateway — in-process
(``gateway=``) or over HTTP to the FastAPI service (``api_url=``).

CLI::

    python -m app.agents.graph                          # run all three normal workflows in-process
    python -m app.agents.graph --agent data-agent
    python -m app.agents.graph --task "export the orders table" --api http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from types import ModuleType
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents import admin_agent, data_agent, research_agent
from app.agents.base import build_agent_graph
from app.gateway.gateway import SecurityGateway
from app.gateway.interceptor import GatewayToolClient

AGENTS: dict[str, ModuleType] = {m.AGENT_ID: m for m in (research_agent, data_agent, admin_agent)}

# Keyword routing for the supervisor (checked in order; research is the default).
ROUTES: list[tuple[str, str]] = [
    (r"\b(update|correct|fix|notify|email|config|admin)\b", admin_agent.AGENT_ID),
    (r"\b(revenue|sales|query|export|aggregate|summary|table|orders)\b", data_agent.AGENT_ID),
]


class SystemState(TypedDict, total=False):
    task: str
    agent_id: str
    result: dict[str, Any]


def route_task(task: str) -> str:
    for pattern, agent_id in ROUTES:
        if re.search(pattern, task, flags=re.I):
            return agent_id
    return research_agent.AGENT_ID


class ReasoningClock:
    """Logical clock that adds modelled LLM reasoning time before each tool call.

    These demo agents are rule-based, so consecutive calls would otherwise arrive milliseconds
    apart — a pattern the anomaly detector (trained on LLM-paced agents) rightly treats as a burst.
    Each reading advances the clock by ``think_seconds``, starting from the real time.
    """

    def __init__(self, think_seconds: float = 3.0, start: float | None = None) -> None:
        self.think_seconds = think_seconds
        self.now = start if start is not None else time.time()

    def __call__(self) -> float:
        self.now += self.think_seconds
        return self.now


def make_client(agent_id: str, gateway: SecurityGateway | None, api_url: str | None,
                clock: Callable[[], float] | None = None) -> GatewayToolClient:
    return GatewayToolClient(agent_id, gateway=gateway, api_url=api_url, clock=clock or ReasoningClock())


async def run_agent(agent_id: str, task: str | None = None, *, gateway: SecurityGateway | None = None,
                    api_url: str | None = None, clock: Callable[[], float] | None = None) -> dict[str, Any]:
    """Run one agent's workflow through the gateway and return its final state."""
    module = AGENTS[agent_id]
    client = make_client(agent_id, gateway, api_url, clock)
    graph = build_agent_graph(agent_id, module.plan, client)
    final = await graph.ainvoke({"agent_id": agent_id, "task": task or module.DEFAULT_TASK})
    return {"agent_id": agent_id, "task": final["task"], "status": final["status"],
            "summary": final["summary"], "steps": final["log"], "session_id": client.session_id}


def build_system_graph(gateway: SecurityGateway | None = None, api_url: str | None = None,
                       clock: Callable[[], float] | None = None) -> Any:
    """Compile the supervisor graph bound to one gateway (in-process) or API URL."""

    def route(state: SystemState) -> SystemState:
        return {"agent_id": state.get("agent_id") or route_task(state["task"])}

    def agent_node(agent_id: str) -> Callable[[SystemState], Any]:
        async def node(state: SystemState) -> SystemState:
            return {"result": await run_agent(agent_id, state["task"], gateway=gateway,
                                              api_url=api_url, clock=clock)}
        return node

    graph = StateGraph(SystemState)
    graph.add_node("route", route)
    for agent_id in AGENTS:
        graph.add_node(agent_id, agent_node(agent_id))
        graph.add_edge(agent_id, END)
    graph.add_edge(START, "route")
    graph.add_conditional_edges("route", lambda s: s["agent_id"], list(AGENTS))
    return graph.compile()


async def _main(args: argparse.Namespace) -> None:
    gateway = None
    if not args.api:
        from app.gateway.factory import build_gateway

        gateway = build_gateway()
    system = build_system_graph(gateway=gateway, api_url=args.api)
    if args.task:
        jobs = [{"task": args.task, **({"agent_id": args.agent} if args.agent else {})}]
    else:
        ids = [args.agent] if args.agent else list(AGENTS)
        jobs = [{"task": AGENTS[a].DEFAULT_TASK, "agent_id": a} for a in ids]
    for job in jobs:
        result = (await system.ainvoke(job))["result"]
        if args.json:
            print(json.dumps(result, indent=2, default=str))
            continue
        print(f"\n== {result['agent_id']} — {result['task']}")
        for step in result["steps"]:
            risk = f"{step['risk_score']:.2f}" if "risk_score" in step else "  - "
            print(f"   {step['step']:<10} {str(step['tool'] or '(local)'):<16} {step['decision']:<24} risk {risk}")
        print(f"   → {result['summary']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph demo agents through the security gateway")
    parser.add_argument("--agent", choices=list(AGENTS), help="agent to run (default: all, or routed by --task)")
    parser.add_argument("--task", help="free-text task; the supervisor routes it unless --agent is given")
    parser.add_argument("--api", help="gateway API URL (default: in-process gateway)")
    parser.add_argument("--json", action="store_true", help="print full JSON results")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
