"""Latency benchmark with ablations: where does gateway time go, and what do the optimisations buy?

    python scripts/benchmark_latency.py                 # 10 traces per category (~300 calls per config)
    python scripts/benchmark_latency.py --per-type 30

Replays the same gateway traces (datasets/synthetic/gateway_traces.jsonl) through fresh in-process
gateways and times each stage by wrapping the gateway's own methods (no production code is changed):

  total          end-to-end ``SecurityGateway.handle``
  analysis       the six analyzers (wall time of the analysis stage)
  <analyzer>     each analyzer's own latency (as recorded on the event)
  model          prompt_injection + behavioral_anomaly analyzer time (the ML-capable dimensions)
  tool           MCP tool execution
  output_scan    prompt-injection scan of the tool result

Configurations (ML mode unless noted):
  rules_parallel            rule-only reference
  ml_sequential_nocache     analyzers strictly in ANALYZER_ORDER, no inference cache
  ml_parallel_nocache       staged parallel analyzers, no cache
  ml_parallel_cache         staged parallel + LRU inference cache (first pass: cold cache)
  ml_parallel_cache_warm    same gateway, traces replayed again (repeated inputs hit the cache)

Decisions are verified identical across ML configurations. Outputs reports/latency.{json,md} and
reports/figures/latency_ablation.png.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GATEWAY_DATA_DIR", tempfile.mkdtemp(prefix="gateway-bench-"))
os.environ.setdefault("GATEWAY_LOG_LEVEL", "ERROR")

import numpy as np  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.gateway.factory import build_gateway  # noqa: E402
from app.mcp.schemas import ToolCallContext, ToolCallRequest  # noqa: E402
from app.mcp.tools import reset_sandbox  # noqa: E402
from training.evaluate_models import read_jsonl, stratified  # noqa: E402

CONFIGS = {
    "rules_parallel": {"mode": "rules", "parallel": True, "cache": 2048},
    "ml_sequential_nocache": {"mode": "ml", "parallel": False, "cache": 0},
    "ml_parallel_nocache": {"mode": "ml", "parallel": True, "cache": 0},
    "ml_parallel_cache": {"mode": "ml", "parallel": True, "cache": 2048},
}
STAGES = ("total", "analysis", "model", "tool", "output_scan", "tool_risk", "permission_scope",
          "data_sensitivity", "prompt_injection", "behavioral_anomaly", "external_risk")


def stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    a = np.asarray(values)
    return {"n": len(values), "mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "p99": round(float(np.percentile(a, 99)), 3)}


def instrument(gw: Any, sink: dict[str, float]) -> None:
    """Wrap the gateway's stage methods to time them (per call)."""
    orig_analyze, orig_execute, orig_scan = gw._analyze, gw._execute, gw._scan_tool_output

    async def analyze(req, session):
        t = time.perf_counter()
        out = await orig_analyze(req, session)
        sink["analysis"] = (time.perf_counter() - t) * 1000
        return out

    async def execute(req):
        t = time.perf_counter()
        out = await orig_execute(req)
        sink["tool"] = (time.perf_counter() - t) * 1000
        return out

    def scan(result):
        t = time.perf_counter()
        out = orig_scan(result)
        sink["output_scan"] = (time.perf_counter() - t) * 1000
        return out

    gw._analyze, gw._execute, gw._scan_tool_output = analyze, execute, scan


async def replay(gw: Any, traces: list[dict[str, Any]], tag: str) -> tuple[dict[str, list[float]], list[str]]:
    samples: dict[str, list[float]] = {s: [] for s in STAGES}
    decisions: list[str] = []
    sink: dict[str, float] = {}
    instrument(gw, sink)
    for trace in traces:
        clock = 1_750_000_000.0
        session = f"{trace['trace_id']}-{tag}"
        for call in trace["calls"]:
            clock += float(call.get("dt_seconds", 1.0))
            ctx = {k: v for k, v in (call.get("context") or {}).items()
                   if k in ("user_task", "prior_tool_output", "tool_description")}
            req = ToolCallRequest(request_id=uuid.uuid4().hex, agent_id=trace["agent_id"], tool=call["tool"],
                                  parameters=call.get("parameters") or {},
                                  context=ToolCallContext(session_id=session, timestamp=clock, **ctx))
            sink.clear()
            t = time.perf_counter()
            resp = await gw.handle(req)
            samples["total"].append((time.perf_counter() - t) * 1000)
            decisions.append(resp.decision.value)
            for k in ("analysis", "tool", "output_scan"):
                if k in sink:
                    samples[k].append(sink[k])
            ev = gw.store.get(resp.event_id)
            if ev and ev.dimension_details:
                for d, s in ev.dimension_details.items():
                    samples[d].append(s.latency_ms)
                samples["model"].append(ev.dimension_details["prompt_injection"].latency_ms
                                        + ev.dimension_details["behavioral_anomaly"].latency_ms)
    return samples, decisions


async def run(per_type: int, out_dir: Path) -> dict[str, Any]:
    settings = get_settings()
    traces = stratified(read_jsonl(settings.datasets_dir / "synthetic" / "gateway_traces.jsonl"), per_type)
    workdir = Path(tempfile.mkdtemp(prefix="bench-"))
    results: dict[str, Any] = {"traces": len(traces), "calls": sum(len(t["calls"]) for t in traces),
                               "machine_note": "single machine, CPU inference; absolute numbers vary with load",
                               "configs": {}}
    decisions: dict[str, list[str]] = {}
    for name, cfg in CONFIGS.items():
        reset_sandbox()
        s = settings.model_copy(update={"parallel_analyzers": cfg["parallel"], "injection_cache_size": cfg["cache"]})
        gw = build_gateway(settings=s, events_db=workdir / f"{name}.db", detection_mode=cfg["mode"])
        # Warm-up (model load, first-call overheads) excluded, on a separate session.
        await replay(gw, traces[:2], f"warmup-{name}")
        samples, decisions[name] = await replay(gw, traces, name)
        results["configs"][name] = {st: stats(v) for st, v in samples.items()}
        print(f"[bench] {name}: total mean {results['configs'][name]['total']['mean']} ms")
        if name == "ml_parallel_cache":
            samples, decisions[name + "_warm"] = await replay(gw, traces, name + "-warm")
            results["configs"][name + "_warm"] = {st: stats(v) for st, v in samples.items()}
            det = gw.analyzers["prompt_injection"].detector
            results["cache"] = {"hits": det.cache_hits, "misses": det.cache_misses}
            print(f"[bench] {name}_warm: total mean {results['configs'][name + '_warm']['total']['mean']} ms")
    ml = [k for k in decisions if k.startswith("ml_")]
    results["decisions_identical_across_ml_configs"] = all(decisions[k] == decisions[ml[0]] for k in ml)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latency.json").write_text(json.dumps(results, indent=2))
    write_md(results, out_dir)
    figure(results, out_dir / "figures" / "latency_ablation.png")
    return results


def write_md(r: dict[str, Any], out_dir: Path) -> None:
    md = ["# Latency benchmark", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `python scripts/benchmark_latency.py`. "
          f"{r['traces']} traces, {r['calls']} calls per configuration; {r['machine_note']}.", "",
          f"Decisions identical across ML configurations: **{r['decisions_identical_across_ml_configs']}**. "
          f"Inference cache: {r.get('cache')}.", "",
          "| Configuration | Stage | Mean (ms) | p50 | p95 | p99 |", "|---|---|---|---|---|---|"]
    for name, per in r["configs"].items():
        for st in ("total", "analysis", "model", "prompt_injection", "behavioral_anomaly", "tool", "output_scan"):
            x = per.get(st, {})
            if x.get("n"):
                md.append(f"| {name} | {st} | {x['mean']} | {x['p50']} | {x['p95']} | {x['p99']} |")
    md += ["", "Per-analyzer latency (ml_parallel_cache):", "", "| Analyzer | Mean | p95 |", "|---|---|---|"]
    per = r["configs"].get("ml_parallel_cache", {})
    for st in ("tool_risk", "permission_scope", "data_sensitivity", "prompt_injection", "behavioral_anomaly",
               "external_risk"):
        if per.get(st, {}).get("n"):
            md.append(f"| {st} | {per[st]['mean']} | {per[st]['p95']} |")
    (out_dir / "latency.md").write_text("\n".join(md) + "\n")


def figure(r: dict[str, Any], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from training.evaluate_models import _style
    _style(plt)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(r["configs"])
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(names))
    for i, (st, color) in enumerate((("mean", "#2a78d6"), ("p95", "#eb6834"))):
        vals = [r["configs"][n]["total"][st] for n in names]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.34, color=color, label=f"total {st}")
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8,
                        xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("ms per tool call")
    ax.set_title("Gateway latency by configuration (same traces)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-type", type=int, default=10)
    p.add_argument("--out", default=str(ROOT / "reports"))
    a = p.parse_args()
    asyncio.run(run(a.per_type, Path(a.out)))


if __name__ == "__main__":
    main()
