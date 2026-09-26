"""Run the attack/demo scenarios through the real gateway and print scenario → risk → decision.

    python scripts/demo.py                          # all scenarios, in-process gateway
    python scripts/demo.py --scenario pii_exfiltration
    python scripts/demo.py --api http://127.0.0.1:8000   # against a running FastAPI service
    python scripts/demo.py --agents                 # also run the three LangGraph agent workflows

The sandbox is reset first (use --no-reset to keep its state) so every run is reproducible.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scenarios import SCENARIOS  # noqa: E402


def print_result(r: dict[str, Any]) -> None:
    mark = "PASS" if r["passed"] else "FAIL"
    print(f"\n[{mark}] {r['title']}\n       expected: {r['expected']}\n       observed: {r['summary']}")
    for s in r["steps"]:
        print(f"         {s['agent_id']:<15} {s['tool']:<16} {s['decision']:<24} risk {s['risk_score']:.2f}")


async def run_local(names: list[str], agents: bool, reset: bool) -> list[dict[str, Any]]:
    from app.gateway.factory import build_gateway
    from app.mcp.tools import reset_sandbox

    if reset:
        reset_sandbox()
    gateway = build_gateway()
    results = [await SCENARIOS[n].run(gateway) for n in names]
    if agents:
        from app.agents.graph import AGENTS, run_agent

        for agent_id in AGENTS:
            out = await run_agent(agent_id, gateway=gateway)
            print(f"\n[agent] {out['summary']}")
    return results


async def run_remote(api: str, names: list[str], reset: bool) -> list[dict[str, Any]]:
    import os

    import httpx

    token = os.environ.get("GATEWAY_API_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    async with httpx.AsyncClient(base_url=api.rstrip("/"), timeout=120, headers=headers) as http:
        if reset:
            (await http.post("/admin/reset")).raise_for_status()
        out = []
        for n in names:
            r = await http.post(f"/scenarios/{n}")
            r.raise_for_status()
            out.append(r.json())
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=list(SCENARIOS), action="append",
                        help="scenario to run (repeatable; default all)")
    parser.add_argument("--api", help="run against a running gateway API instead of in-process")
    parser.add_argument("--agents", action="store_true", help="also run the LangGraph agent workflows")
    parser.add_argument("--no-reset", dest="reset", action="store_false", help="keep sandbox/events state")
    parser.add_argument("--json", action="store_true", help="print raw JSON results")
    args = parser.parse_args()

    names = args.scenario or list(SCENARIOS)
    results = asyncio.run(run_remote(args.api, names, args.reset) if args.api
                          else run_local(names, args.agents, args.reset))
    if args.json:
        print(json.dumps(results, indent=2, default=str))
    else:
        for r in results:
            print_result(r)
        passed = sum(r["passed"] for r in results)
        print(f"\n{passed}/{len(results)} scenarios behaved as expected")
    sys.exit(0 if all(r["passed"] for r in results) else 1)


if __name__ == "__main__":
    main()
