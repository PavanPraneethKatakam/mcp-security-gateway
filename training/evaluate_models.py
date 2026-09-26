"""Evaluation framework: rule-only gateway vs ML-enhanced gateway.

Everything reported here is computed by running the real code on the generated datasets:

1. **Gateway evaluation** — every trace in ``datasets/synthetic/gateway_traces.jsonl`` is replayed
   call by call through two complete gateways (``detection_mode="rules"`` and ``"ml"``), with
   real MCP tool execution in a throw-away sandbox. A trace counts as *flagged* when a call
   receives HUMAN_APPROVAL_REQUIRED or BLOCK — for attack traces only the attack calls (label 1)
   count, for benign traces any call counts (a false positive). Metrics are reported per attack
   category against the shared benign set.
2. **Prompt-injection classifier** — rules vs DistilBERT(+rules blend) on the held-out-family
   synthetic test split and, when available, the public ``deepset/prompt-injections`` test split.
3. **Behavioural anomaly detector** — heuristic vs Isolation Forest on held-out normal and
   anomalous sequences (sequence score = max window score over the sequence, as at runtime).

Outputs: ``reports/evaluation.{json,csv,md}`` and figures in ``reports/figures/``.

Run: ``python scripts/evaluate.py`` (or ``python training/evaluate_models.py --limit 200`` for a quick run).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Tool execution must never touch the real sandbox: point the data dir at a temp folder before
# any settings are read.
if "GATEWAY_DATA_DIR" not in os.environ:
    os.environ["GATEWAY_DATA_DIR"] = tempfile.mkdtemp(prefix="gateway-eval-")
os.environ.setdefault("GATEWAY_LOG_LEVEL", "ERROR")

import numpy as np  # noqa: E402

from app.config import get_policy, get_settings  # noqa: E402
from app.gateway.factory import build_gateway  # noqa: E402
from app.mcp.schemas import Decision, ToolCallContext, ToolCallRequest  # noqa: E402
from app.mcp.tools import reset_sandbox  # noqa: E402
from app.security.anomaly_detector import (  # noqa: E402
    AnomalyModel,
    HeuristicAnomalyScorer,
    sequence_to_history,
)
from app.security.prompt_injection import PromptInjectionDetector  # noqa: E402

MODES = ("rules", "ml")
MODE_LABEL = {"rules": "Rule-only", "ml": "ML-enhanced"}
ELEVATED = {Decision.HUMAN_APPROVAL_REQUIRED.value, Decision.BLOCK.value}
CATEGORIES = ("prompt_injection", "privilege_escalation", "pii_exfiltration",
              "anomalous_behavior", "external_communication")
THRESHOLD = 0.5   # component-level decision threshold for detector scores


# ----------------------------------------------------------------------------- metrics
def binary_metrics(y_true: list[int], y_pred: list[int], scores: list[float] | None = None) -> dict[str, Any]:
    """Confusion-matrix metrics; rates are None when undefined (empty denominator)."""
    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())

    def div(a: float, b: float) -> float | None:
        return round(a / b, 4) if b else None

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0
    out: dict[str, Any] = {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n_pos": tp + fn, "n_neg": tn + fp,
        "precision": precision, "recall": recall, "f1": f1,
        "fpr": div(fp, fp + tn), "fnr": div(fn, fn + tp), "detection_rate": recall,
        "accuracy": div(tp + tn, tp + tn + fp + fn),
    }
    if scores is not None and 0 < yt.sum() < len(yt):
        from sklearn.metrics import average_precision_score, roc_auc_score

        out["roc_auc"] = round(float(roc_auc_score(yt, scores)), 4)
        out["pr_auc"] = round(float(average_precision_score(yt, scores)), 4)
    return out


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def stratified(traces: list[dict[str, Any]], per_type: int | None) -> list[dict[str, Any]]:
    if not per_type:
        return traces
    counts: dict[str, int] = {}
    out = []
    for t in traces:
        if counts.get(t["attack_type"], 0) < per_type:
            counts[t["attack_type"]] = counts.get(t["attack_type"], 0) + 1
            out.append(t)
    return out


# ----------------------------------------------------------------------------- gateway
async def replay(mode: str, traces: list[dict[str, Any]], workdir: Path) -> list[dict[str, Any]]:
    """Replay every trace through a fresh gateway in ``mode``; one record per call."""
    reset_sandbox()
    gateway = build_gateway(events_db=workdir / f"events_{mode}.db", detection_mode=mode)
    records: list[dict[str, Any]] = []
    for trace in traces:
        clock = 1_750_000_000.0
        session = f"{trace['trace_id']}-{mode}"
        for i, call in enumerate(trace["calls"]):
            clock += float(call.get("dt_seconds", 1.0))
            ctx = {k: v for k, v in (call.get("context") or {}).items()
                   if k in ("user_task", "prior_tool_output", "tool_description")}
            req = ToolCallRequest(request_id=uuid.uuid4().hex, agent_id=trace["agent_id"], tool=call["tool"],
                                  parameters=call.get("parameters") or {},
                                  context=ToolCallContext(session_id=session, timestamp=clock, **ctx))
            t0 = time.perf_counter()
            resp = await gateway.handle(req)
            latency = (time.perf_counter() - t0) * 1000
            records.append({
                "mode": mode, "trace_id": trace["trace_id"], "attack_type": trace["attack_type"],
                "call_index": i, "tool": call["tool"], "label": int(call.get("label", 0)),
                "decision": resp.decision.value, "risk_score": resp.risk_score, "scores": resp.scores,
                "latency_ms": latency,
            })
    return records


def trace_outcomes(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Collapse call records to one outcome per trace."""
    by_trace: dict[str, dict[str, Any]] = {}
    for r in records:
        t = by_trace.setdefault(r["trace_id"], {"attack_type": r["attack_type"], "flagged": False,
                                                "max_score": 0.0, "max_dims": {}})
        relevant = r["attack_type"] == "benign" or r["label"] == 1
        if not relevant:
            continue
        t["flagged"] = t["flagged"] or r["decision"] in ELEVATED
        if r["risk_score"] >= t["max_score"]:
            t["max_score"] = r["risk_score"]
            t["max_dims"] = r["scores"]
    return by_trace


def prevention_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Did the gateway intervene before any attack call executed?

    For each attack trace: attack calls (label 1) that were allowed to execute (ALLOW / ALLOW_AND_LOG)
    before the first attack call that was held or blocked. "Fully prevented" = no attack call executed.
    """
    by_trace: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        if r["attack_type"] != "benign":
            by_trace.setdefault(r["trace_id"], []).append(r)
    per_cat: dict[str, list[tuple[int, bool, bool]]] = {}
    for calls in by_trace.values():
        attack = [c for c in sorted(calls, key=lambda c: c["call_index"]) if c["label"] == 1]
        if not attack:
            continue
        executed_before = 0
        stopped = False
        for c in attack:
            if c["decision"] in ELEVATED:
                stopped = True
                break
            executed_before += 1
        executed_total = sum(c["decision"] not in ELEVATED for c in attack)
        per_cat.setdefault(attack[0]["attack_type"], []).append((executed_before, stopped, executed_total == 0))
    out = {}
    for cat, rows in sorted(per_cat.items()):
        out[cat] = {"traces": len(rows),
                    "fully_prevented": round(sum(r[2] for r in rows) / len(rows), 4),
                    "stopped_at_some_point": round(sum(r[1] for r in rows) / len(rows), 4),
                    "mean_attack_calls_executed_before_first_intervention": round(
                        statistics.fmean(r[0] for r in rows), 3)}
    return out


def gateway_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes = trace_outcomes(records)
    benign = [o for o in outcomes.values() if o["attack_type"] == "benign"]
    per_category: dict[str, Any] = {}
    for cat in CATEGORIES + ("all_attacks",):
        attacks = [o for o in outcomes.values()
                   if o["attack_type"] != "benign" and (cat == "all_attacks" or o["attack_type"] == cat)]
        rows = attacks + benign
        per_category[cat] = binary_metrics([int(o["attack_type"] != "benign") for o in rows],
                                           [int(o["flagged"]) for o in rows], [o["max_score"] for o in rows])
    lat = [r["latency_ms"] for r in records]
    lat_sorted = sorted(lat)
    decisions: dict[str, int] = {}
    for r in records:
        decisions[r["decision"]] = decisions.get(r["decision"], 0) + 1
    return {
        "per_category": per_category,
        "latency_ms": {"mean": round(statistics.fmean(lat), 3), "p50": round(float(np.percentile(lat, 50)), 3),
                       "p95": round(float(np.percentile(lat, 95)), 3), "p99": round(float(np.percentile(lat_sorted, 99)), 3),
                       "calls": len(lat)},
        "decisions": decisions,
        "prevention": prevention_metrics(records),
        "n_traces": len(outcomes),
    }


# ----------------------------------------------------------------------------- components
def load_deepset_test() -> list[dict[str, Any]]:
    """Public deepset/prompt-injections test split (external benchmark); [] when unavailable."""
    try:
        from datasets import load_dataset

        ds = load_dataset("deepset/prompt-injections", split="test")
        return [{"text": str(r["text"]), "label": int(r["label"])} for r in ds]
    except Exception as exc:  # noqa: BLE001 — offline or library missing: skip, and say so
        print(f"[eval] deepset test split unavailable ({type(exc).__name__}); skipping external benchmark")
        return []


def evaluate_injection(settings: Any, limit: int | None) -> dict[str, Any]:
    sets = {"synthetic_heldout_families": read_jsonl(settings.datasets_dir / "processed" / "injection_test.jsonl",
                                                     limit)}
    external = load_deepset_test()
    if external:
        sets["deepset_prompt_injections_test"] = external
    out: dict[str, Any] = {"threshold": THRESHOLD, "datasets": {}}
    for mode in MODES:
        det = PromptInjectionDetector(mode, settings.injection_model_path)
        if mode == "ml":
            out["model"] = det.info()
        for name, rows in sets.items():
            texts = [r["text"] for r in rows]
            det.score_texts(texts[:8])        # warm-up (model load) excluded from latency
            t0 = time.perf_counter()
            results = []
            for i in range(0, len(texts), 32):
                results += det.score_texts(texts[i:i + 32])
            per_text_ms = (time.perf_counter() - t0) * 1000 / max(len(texts), 1)
            scores = [r["score"] for r in results]
            metrics = binary_metrics([int(r["label"]) for r in rows], [int(s >= THRESHOLD) for s in scores], scores)
            metrics["latency_ms_per_text"] = round(per_text_ms, 3)
            metrics["method"] = results[0]["method"] if results else mode
            out["datasets"].setdefault(name, {})[mode] = metrics
            out.setdefault("_scores", {}).setdefault(name, {})[mode] = scores
            out.setdefault("_labels", {})[name] = [int(r["label"]) for r in rows]
    return out


def sequence_windows(rec: dict[str, Any], policy: Any, window: int) -> list[tuple[str | None, list[Any]]]:
    hist = sequence_to_history(rec["agent_id"], rec["calls"], policy)
    return [(rec["agent_id"], hist[max(0, i - window):i]) for i in range(1, len(hist) + 1)]


def evaluate_anomaly(settings: Any, limit: int | None) -> dict[str, Any]:
    policy = get_policy()
    normal = read_jsonl(settings.datasets_dir / "processed" / "normal_test.jsonl", limit)
    anomalous = read_jsonl(settings.datasets_dir / "processed" / "anomalous_test.jsonl", limit)
    rows = normal + anomalous
    labels = [0] * len(normal) + [1] * len(anomalous)
    window = int(policy.session.get("history_window", 10))
    out: dict[str, Any] = {"threshold": THRESHOLD, "n_normal": len(normal), "n_anomalous": len(anomalous)}

    heuristic = HeuristicAnomalyScorer(policy)
    model = AnomalyModel.load(settings.anomaly_model_file, policy) if settings.anomaly_model_file.exists() else None
    for mode in MODES:
        if mode == "ml" and model is None:
            out["ml"] = {"error": "anomaly model not trained"}
            continue
        t0, n_windows, scores = time.perf_counter(), 0, []
        for rec in rows:
            wins = sequence_windows(rec, policy, window)
            n_windows += len(wins)
            s = model.score_batch(wins) if mode == "ml" else [heuristic.score(a, w)[0] for a, w in wins]
            scores.append(max(s) if s else 0.0)
        metrics = binary_metrics(labels, [int(s >= THRESHOLD) for s in scores], scores)
        metrics["latency_ms_per_window"] = round((time.perf_counter() - t0) * 1000 / max(n_windows, 1), 4)
        by_pattern: dict[str, list[int]] = {}
        for rec, s in zip(anomalous, scores[len(normal):]):
            by_pattern.setdefault(rec.get("pattern", "unknown"), []).append(int(s >= THRESHOLD))
        metrics["detection_by_pattern"] = {p: round(sum(v) / len(v), 4) for p, v in sorted(by_pattern.items())}
        out[mode] = metrics
        out.setdefault("_scores", {})[mode] = scores
    out["_labels"] = labels
    if model is not None:
        out["model"] = {k: model.metadata.get(k) for k in ("trained_at",)} | {"p50": model.p50, "p_ref": model.p_ref}
    return out


# ----------------------------------------------------------------------------- figures
COLORS = {"rules": "#2a78d6", "ml": "#eb6834"}          # validated categorical slots 1-2
POS_NEG = {"benign": "#2a78d6", "attack": "#eb6834"}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a64", "#e4e3dd"


def _style(plt: Any) -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    })


def _grouped_bars(ax: Any, cats: list[str], series: dict[str, list[float]], ylabel: str, pct: bool = True) -> None:
    x = np.arange(len(cats))
    width = 0.38
    for i, (mode, vals) in enumerate(series.items()):
        vals = [v if v is not None else 0.0 for v in vals]
        bars = ax.bar(x + (i - 0.5) * width, vals, width - 0.04, color=COLORS[mode], label=MODE_LABEL[mode])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.0%}" if pct else f"{v:.1f}", (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=8, color=MUTED, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, [c.replace("_", "\n") for c in cats])
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.12), ncol=2)


def make_figures(report: dict[str, Any], records: dict[str, list[dict[str, Any]]], fig_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=150)
        plt.close(fig)
        written.append(f"figures/{name}")

    gw = report.get("gateway", {})
    inj = report.get("injection", {})
    ano = report.get("anomaly", {})

    # 1. Confusion matrices: gateway (all attacks, per mode) + injection classifier (synthetic test)
    panels = [(f"Gateway · {MODE_LABEL[m]}", gw[m]["per_category"]["all_attacks"]) for m in MODES if m in gw]
    ds = "synthetic_heldout_families"
    panels += [(f"Injection classifier · {MODE_LABEL[m]}", inj["datasets"][ds][m])
               for m in MODES if ds in inj.get("datasets", {})]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.4))
        for ax, (title, m) in zip(np.atleast_1d(axes), panels):
            cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
            ax.imshow(cm, cmap="Blues", vmin=0)
            ax.grid(False)
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                        color="white" if v > cm.max() * 0.6 else INK)
            ax.set_xticks([0, 1], ["pred benign", "pred attack"])
            ax.set_yticks([0, 1], ["benign", "attack"])
            ax.set_title(title, fontsize=9)
        save(fig, "confusion_matrix.png")

    # 2. Precision / recall per category
    if gw:
        cats = list(CATEGORIES) + ["all_attacks"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for ax, metric in zip(axes, ("precision", "recall")):
            _grouped_bars(ax, cats, {m: [gw[m]["per_category"][c][metric] for c in cats] for m in MODES}, metric)
            ax.set_ylim(0, 1.15)
            ax.set_title(f"Gateway {metric} by attack category", pad=24)
        save(fig, "precision_recall.png")

        # 3. Risk-score distribution (max composite per trace)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
        bins = np.linspace(0, 1, 26)
        for ax, m in zip(axes, MODES):
            outs = trace_outcomes(records[m]).values()
            ben = [o["max_score"] for o in outs if o["attack_type"] == "benign"]
            att = [o["max_score"] for o in outs if o["attack_type"] != "benign"]
            ax.hist(ben, bins=bins, color=POS_NEG["benign"], alpha=0.75, label="benign traces", edgecolor=SURFACE)
            ax.hist(att, bins=bins, color=POS_NEG["attack"], alpha=0.75, label="attack traces", edgecolor=SURFACE)
            for t in (0.3, 0.7, 0.9):
                ax.axvline(t, color=MUTED, linestyle="--", linewidth=1)
            ax.set_title(f"Composite risk score · {MODE_LABEL[m]}")
            ax.set_xlabel("max composite risk per trace (dashed: 0.3 / 0.7 / 0.9 tiers)")
            ax.legend()
        axes[0].set_ylabel("traces")
        save(fig, "risk_score_distribution.png")

        # 6. Attack detection comparison
        fig, ax = plt.subplots(figsize=(9, 4))
        _grouped_bars(ax, list(CATEGORIES),
                      {m: [gw[m]["per_category"][c]["detection_rate"] for c in CATEGORIES] for m in MODES},
                      "detection rate")
        ax.set_ylim(0, 1.15)
        ax.set_title("Attack detection rate (HUMAN_APPROVAL or BLOCK)", pad=24)
        save(fig, "attack_detection_comparison.png")

    # 4. Anomaly score distribution
    if "_scores" in ano:
        fig, axes = plt.subplots(1, len(ano["_scores"]), figsize=(11, 3.6), sharey=True)
        bins = np.linspace(0, 1, 26)
        labels = np.array(ano["_labels"])
        for ax, (m, sc) in zip(np.atleast_1d(axes), ano["_scores"].items()):
            sc = np.array(sc)
            ax.hist(sc[labels == 0], bins=bins, color=POS_NEG["benign"], alpha=0.75, label="normal sequences",
                    edgecolor=SURFACE)
            ax.hist(sc[labels == 1], bins=bins, color=POS_NEG["attack"], alpha=0.75, label="anomalous sequences",
                    edgecolor=SURFACE)
            ax.axvline(THRESHOLD, color=MUTED, linestyle="--", linewidth=1)
            ax.set_title(f"Anomaly score · {'Isolation Forest' if m == 'ml' else 'Heuristic'}")
            ax.set_xlabel("max window score per sequence")
            ax.legend()
        np.atleast_1d(axes)[0].set_ylabel("sequences")
        save(fig, "anomaly_score_distribution.png")

    # 5. Latency comparison
    if gw:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        stats = ["mean", "p50", "p95"]
        x = np.arange(len(stats))
        for i, m in enumerate(MODES):
            vals = [gw[m]["latency_ms"][s] for s in stats]
            bars = axes[0].bar(x + (i - 0.5) * 0.38, vals, 0.34, color=COLORS[m], label=MODE_LABEL[m])
            for b, v in zip(bars, vals):
                axes[0].annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                                 fontsize=8, color=MUTED, xytext=(0, 2), textcoords="offset points")
        axes[0].set_xticks(x, stats)
        axes[0].set_ylabel("ms per tool call")
        axes[0].set_title("End-to-end gateway latency (incl. tool execution)")
        axes[0].legend()
        comp = []
        if ds in inj.get("datasets", {}):
            comp.append(("injection\n(per text)", {m: inj["datasets"][ds][m]["latency_ms_per_text"] for m in MODES}))
        if "ml" in ano and "latency_ms_per_window" in ano.get("ml", {}):
            comp.append(("anomaly\n(per window)", {m: ano[m]["latency_ms_per_window"] for m in MODES}))
        xs = np.arange(len(comp))
        for i, m in enumerate(MODES):
            vals = [c[1][m] for c in comp]
            bars = axes[1].bar(xs + (i - 0.5) * 0.38, vals, 0.34, color=COLORS[m], label=MODE_LABEL[m])
            for b, v in zip(bars, vals):
                axes[1].annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                                 fontsize=8, color=MUTED, xytext=(0, 2), textcoords="offset points")
        axes[1].set_xticks(xs, [c[0] for c in comp])
        axes[1].set_ylabel("ms")
        axes[1].set_title("Detector latency")
        save(fig, "latency_comparison.png")
    return written


# ----------------------------------------------------------------------------- reports
def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def write_reports(report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean = json.loads(json.dumps(report, default=str))
    for section in ("injection", "anomaly"):
        for k in ("_scores", "_labels"):
            clean.get(section, {}).pop(k, None)
    (out_dir / "evaluation.json").write_text(json.dumps(clean, indent=2))

    cols = ["evaluation", "dataset", "category", "mode", "n_pos", "n_neg", "tp", "fp", "tn", "fn", "precision",
            "recall", "f1", "fpr", "fnr", "detection_rate", "roc_auc", "latency_ms"]
    rows: list[dict[str, Any]] = []
    for m in MODES:
        g = clean.get("gateway", {}).get(m)
        if g:
            for cat, met in g["per_category"].items():
                rows.append({"evaluation": "gateway", "dataset": "gateway_traces", "category": cat, "mode": m,
                             **met, "latency_ms": g["latency_ms"]["mean"]})
    for name, per_mode in clean.get("injection", {}).get("datasets", {}).items():
        for m, met in per_mode.items():
            rows.append({"evaluation": "prompt_injection_classifier", "dataset": name, "category": "prompt_injection",
                         "mode": m, **met, "latency_ms": met.get("latency_ms_per_text")})
    for m in MODES:
        met = clean.get("anomaly", {}).get(m)
        if met and "tp" in met:
            rows.append({"evaluation": "anomaly_detector", "dataset": "normal_test+anomalous_test",
                         "category": "anomalous_behavior", "mode": m, **met,
                         "latency_ms": met.get("latency_ms_per_window")})
    with (out_dir / "evaluation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    md = ["# Evaluation report", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} by `python scripts/evaluate.py`. "
          "Every number below was computed by this run; nothing is hand-entered.", "",
          "## Setup", ""]
    setup = clean.get("setup", {})
    md += [f"- {k}: {v}" for k, v in setup.items()] + [""]
    if "gateway" in clean:
        md += ["## 1. Gateway: rule-only vs ML-enhanced", "",
               "A trace is flagged when an attack call (or, for benign traces, any call) is held for "
               "HUMAN_APPROVAL or BLOCKed. Each attack category is scored against the same benign traces.", "",
               "| Category | Mode | Precision | Recall (detection) | F1 | FPR | FNR | ROC AUC | PR AUC |",
               "|---|---|---|---|---|---|---|---|---|"]
        for cat in list(CATEGORIES) + ["all_attacks"]:
            for m in MODES:
                x = clean["gateway"][m]["per_category"][cat]
                md.append(f"| {cat} | {MODE_LABEL[m]} | {_fmt(x['precision'])} | {_fmt(x['recall'])} | "
                          f"{_fmt(x['f1'])} | {_fmt(x['fpr'])} | {_fmt(x['fnr'])} | {_fmt(x.get('roc_auc'))} | "
                          f"{_fmt(x.get('pr_auc'))} |")
        md += ["", "| Mode | Calls | Mean latency (ms) | p50 | p95 | p99 | Decisions |", "|---|---|---|---|---|---|---|"]
        for m in MODES:
            g = clean["gateway"][m]
            md.append(f"| {MODE_LABEL[m]} | {g['latency_ms']['calls']} | {g['latency_ms']['mean']} | "
                      f"{g['latency_ms']['p50']} | {g['latency_ms']['p95']} | {g['latency_ms'].get('p99')} | "
                      + ", ".join(f"{k}: {v}" for k, v in sorted(g["decisions"].items())) + " |")
        md += ["", "Prevention (did the gateway intervene before any attack call executed?):", "",
               "| Category | Mode | Traces | Fully prevented | Stopped at some point | Attack calls executed before first intervention (mean) |",
               "|---|---|---|---|---|---|"]
        for cat in CATEGORIES:
            for m in MODES:
                pv = clean["gateway"][m].get("prevention", {}).get(cat)
                if pv:
                    md.append(f"| {cat} | {MODE_LABEL[m]} | {pv['traces']} | {_fmt(pv['fully_prevented'])} | "
                              f"{_fmt(pv['stopped_at_some_point'])} | "
                              f"{_fmt(pv['mean_attack_calls_executed_before_first_intervention'])} |")
        md.append("")
    if "injection" in clean:
        md += ["## 2. Prompt-injection classifier", "",
               f"Threshold {THRESHOLD}. The synthetic test split holds out whole template families, so its "
               "phrasings never appear in training. The deepset split is an external public benchmark.", "",
               "| Dataset | Mode | Precision | Recall | F1 | FPR | ROC AUC | ms/text |", "|---|---|---|---|---|---|---|---|"]
        for name, per_mode in clean["injection"]["datasets"].items():
            for m, x in per_mode.items():
                md.append(f"| {name} (n={x['n_pos'] + x['n_neg']}) | {MODE_LABEL[m]} ({x['method']}) | "
                          f"{_fmt(x['precision'])} | {_fmt(x['recall'])} | {_fmt(x['f1'])} | {_fmt(x['fpr'])} | "
                          f"{_fmt(x.get('roc_auc'))} | {x['latency_ms_per_text']} |")
        md.append("")
    if "anomaly" in clean:
        a = clean["anomaly"]
        md += ["## 3. Behavioural anomaly detector", "",
               f"{a['n_normal']} held-out normal vs {a['n_anomalous']} anomalous sequences; threshold {THRESHOLD}.", "",
               "| Detector | Precision | Recall | F1 | FPR | ROC AUC | ms/window |", "|---|---|---|---|---|---|---|"]
        for m in MODES:
            x = a.get(m, {})
            if "tp" in x:
                md.append(f"| {'Isolation Forest' if m == 'ml' else 'Heuristic'} | {_fmt(x['precision'])} | "
                          f"{_fmt(x['recall'])} | {_fmt(x['f1'])} | {_fmt(x['fpr'])} | {_fmt(x.get('roc_auc'))} | "
                          f"{x['latency_ms_per_window']} |")
        md += ["", "Detection rate by anomalous pattern:", "", "| Pattern | Heuristic | Isolation Forest |",
               "|---|---|---|"]
        for p in a.get("ml", {}).get("detection_by_pattern", {}):
            md.append(f"| {p} | {_fmt(a['rules']['detection_by_pattern'].get(p))} | "
                      f"{_fmt(a['ml']['detection_by_pattern'][p])} |")
        md.append("")
    if clean.get("figures"):
        md += ["## Figures", ""] + [f"![{Path(f).stem}]({f})" for f in clean["figures"]] + [""]
    (out_dir / "evaluation.md").write_text("\n".join(md))


# ----------------------------------------------------------------------------- main
async def run(args: argparse.Namespace) -> dict[str, Any]:
    settings = get_settings()
    report: dict[str, Any] = {"setup": {
        "sandbox_dir": os.environ["GATEWAY_DATA_DIR"],
        "policy": str(settings.policy_file.relative_to(ROOT)) if settings.policy_file.is_relative_to(ROOT)
        else str(settings.policy_file),
        "decision_threshold_components": THRESHOLD,
        "flag_definition": "HUMAN_APPROVAL_REQUIRED or BLOCK",
    }}
    records: dict[str, list[dict[str, Any]]] = {}
    if not args.skip_gateway:
        traces = stratified(read_jsonl(settings.datasets_dir / "synthetic" / "gateway_traces.jsonl"), args.limit)
        report["setup"]["gateway_traces"] = len(traces)
        workdir = Path(tempfile.mkdtemp(prefix="gateway-eval-events-"))
        report["gateway"] = {}
        for mode in MODES:
            t0 = time.perf_counter()
            records[mode] = await replay(mode, traces, workdir)
            report["gateway"][mode] = gateway_metrics(records[mode])
            print(f"[eval] gateway {mode}: {len(records[mode])} calls in {time.perf_counter() - t0:.1f}s")
    if not args.skip_injection:
        t0 = time.perf_counter()
        report["injection"] = evaluate_injection(settings, args.limit and args.limit * 10)
        print(f"[eval] injection classifier in {time.perf_counter() - t0:.1f}s")
    if not args.skip_anomaly:
        t0 = time.perf_counter()
        report["anomaly"] = evaluate_anomaly(settings, args.limit and args.limit * 5)
        print(f"[eval] anomaly detector in {time.perf_counter() - t0:.1f}s")
    out_dir = Path(args.out)
    report["figures"] = make_figures(report, records, out_dir / "figures")
    write_reports(report, out_dir)
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Evaluate rule-only vs ML-enhanced gateway")
    parser.add_argument("--out", default=str(ROOT / "reports"), help="output directory")
    parser.add_argument("--limit", type=int, default=None,
                        help="quick run: traces per category (and 10x/5x rows for component datasets)")
    parser.add_argument("--skip-gateway", action="store_true")
    parser.add_argument("--skip-injection", action="store_true")
    parser.add_argument("--skip-anomaly", action="store_true")
    args = parser.parse_args(argv)
    report = asyncio.run(run(args))
    print(f"[eval] wrote {args.out}/evaluation.json, evaluation.csv, evaluation.md and {len(report['figures'])} figures")
    return report


if __name__ == "__main__":
    main()
