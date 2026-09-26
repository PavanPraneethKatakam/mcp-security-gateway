"""Behavioural-anomaly evaluation across session lengths (the long-benign-session false-positive study).

    python training/evaluate_behavioral.py [--limit N]

Detectors compared (all scored exactly as the gateway scores a call: the window ending at call i, max 10):
  heuristic        HeuristicAnomalyScorer (rules)
  iforest_legacy   the shipped Isolation Forest WITHOUT session-boundary transitions (behaviour before the fix)
  iforest          the shipped Isolation Forest with session-boundary transitions (current default)
  markov_legacy    first-order transition model, threshold = 99th pct of normal TRAINING windows
  markov_boundary  same, also fitted on (last tool, first tool) pairs of consecutive training workflows

Why: every training sequence is one workflow, so the transition vocabulary never contained the pairs where one
legitimate workflow ends and the next begins; ``novel_transition_frac`` is 0 on all training windows by
construction, and the support check turned every such boundary into an alarm (>= 0.5). The fix adds the
(last tool, first tool) pairs of normal training workflows, per role; the Isolation Forest itself is unchanged.

Data: the fix was SELECTED on an independent validation corpus (``--validation DIR``, generated with seed 7 by
``python scripts/generate_data.py --samples 2500 --seed 7 --out DIR``); results below are REPORTED on the held-out
seed-42 test corpus (datasets/processed/{normal,anomalous}_test.jsonl). Long sessions concatenate consecutive
held-out benign sequences of the same agent (mixed workflows); "repeated" sessions repeat one benign workflow.

Outputs: reports/behavioral_evaluation.{json,md} and reports/figures/behav_*.png.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "GATEWAY_DATA_DIR" not in os.environ:
    os.environ["GATEWAY_DATA_DIR"] = tempfile.mkdtemp(prefix="gateway-behav-")
os.environ.setdefault("GATEWAY_LOG_LEVEL", "ERROR")

import numpy as np  # noqa: E402

from app.config import get_policy, get_settings  # noqa: E402
from app.security.anomaly_detector import AnomalyModel, HeuristicAnomalyScorer, sequence_to_history  # noqa: E402
from training.evaluate_extended import DANGEROUS_TOOLS, MarkovBaseline, _long_sessions  # noqa: E402
from training.evaluate_models import binary_metrics, read_jsonl  # noqa: E402

THRESHOLD = 0.5
WINDOW = 10
LENGTHS = (1, 2, 3, 5, 10)          # benign workflows concatenated per session
DETECTORS = ("heuristic", "iforest_legacy", "iforest", "markov_legacy", "markov_boundary")


def boundary_pairs(train: list[dict[str, Any]]) -> list[tuple[str, list[str]]]:
    """Pseudo-sequences [last, first] for every consecutive pair of training workflows of an agent."""
    by_agent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train:
        by_agent[r["agent_id"]].append(r)
    return [(a, [x["calls"][-1]["tool"], y["calls"][0]["tool"]]) for a, rs in by_agent.items()
            for x, y in zip(rs, rs[1:])]


class Detectors:
    def __init__(self, train: list[dict[str, Any]]) -> None:
        s, self.policy = get_settings(), get_policy()
        self.iforest = AnomalyModel.load(s.anomaly_model_file, self.policy)
        if not self.iforest.extractor.boundary_transitions:
            raise SystemExit("the shipped anomaly model has no session-boundary transitions: "
                             "retrain with python scripts/train.py --model anomaly")
        self.legacy = AnomalyModel.load(s.anomaly_model_file, self.policy)
        self.legacy.extractor.boundary_transitions = {}
        self.heuristic = HeuristicAnomalyScorer(self.policy)
        seqs = [(r["agent_id"], [c["tool"] for c in r["calls"]]) for r in train]
        self.markov_legacy = MarkovBaseline(list(self.policy.tools)).fit(seqs)
        self.markov_legacy.calibrate(seqs, WINDOW)
        self.markov_boundary = MarkovBaseline(list(self.policy.tools)).fit(seqs)
        for agent, (last, first) in boundary_pairs(train):
            self.markov_boundary.counts[agent][last][first] += 1
        self.markov_boundary.calibrate(seqs, WINDOW)       # same calibration data: normal training windows
        self.ms: dict[str, list[float]] = defaultdict(list)

    def per_call(self, kind: str, rec: dict[str, Any]) -> tuple[list[float], float]:
        """(scores per call, alarm threshold)."""
        t0 = time.perf_counter()
        if kind.startswith("markov"):
            mk = self.markov_legacy if kind == "markov_legacy" else self.markov_boundary
            out, thr = mk.window_scores(rec["agent_id"], [c["tool"] for c in rec["calls"]], WINDOW), mk.threshold
        else:
            hist = sequence_to_history(rec["agent_id"], rec["calls"], self.policy)
            wins = [(rec["agent_id"], hist[max(0, i + 1 - WINDOW):i + 1]) for i in range(len(hist))]
            if kind == "heuristic":
                out = [self.heuristic.score(a, w)[0] for a, w in wins]
            else:
                out = (self.iforest if kind == "iforest" else self.legacy).score_batch(wins)
            thr = THRESHOLD
        self.ms[kind].append((time.perf_counter() - t0) * 1000 / max(1, len(rec["calls"])))
        return list(out), thr


def _rate(xs: list[bool]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def benign_block(det: Detectors, kind: str, sessions: list[dict[str, Any]]) -> dict[str, Any]:
    flagged, win_alarms, runs = [], [], []
    for s in sessions:
        sc, thr = det.per_call(kind, s)
        alarms = [x >= thr for x in sc]
        flagged.append(any(alarms))
        win_alarms += alarms
        run = best = 0
        for a in alarms:
            run = run + 1 if a else 0
            best = max(best, run)
        runs.append(best)
    return {"sessions": len(sessions), "session_fpr": _rate(flagged), "window_false_alarm_rate": _rate(win_alarms),
            "mean_calls": round(float(np.mean([len(s["calls"]) for s in sessions])), 1) if sessions else None,
            "max_consecutive_alarms_p95": float(np.percentile(runs, 95)) if runs else None}


def attack_block(det: Detectors, kind: str, normal: list[dict[str, Any]], anomalous: list[dict[str, Any]]) -> dict[str, Any]:
    timing: list[dict[str, Any]] = []
    scored = [det.per_call(kind, r) for r in normal + anomalous]
    thr = scored[0][1] if scored else THRESHOLD
    seq_scores = [max(sc) if sc else 0.0 for sc, _ in scored]
    labels = [0] * len(normal) + [1] * len(anomalous)
    m = binary_metrics(labels, [int(x >= thr) for x in seq_scores], seq_scores)
    by_pat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r, (sc, _) in zip(anomalous, scored[len(normal):]):
        a = int(r["attack_start"])
        first = next((i for i in range(a, len(sc)) if sc[i] >= thr), None)
        dang = next((i for i in range(a, len(sc)) if r["calls"][i]["tool"] in DANGEROUS_TOOLS), None)
        t = {"detected": first is not None, "delay": None if first is None else first - a,
             "has_dangerous": dang is not None, "early": dang is not None and first is not None and first <= dang,
             "prefix_alarm": any(x >= thr for x in sc[:a])}
        timing.append(t)
        by_pat[r["pattern"]].append(t)

    def summ(ts: list[dict[str, Any]]) -> dict[str, Any]:
        d = [t["delay"] for t in ts if t["detected"]]
        dg = [t for t in ts if t["has_dangerous"]]
        return {"n": len(ts), "recall": _rate([t["detected"] for t in ts]),
                "median_delay_calls": float(np.median(d)) if d else None,
                "at_or_before_first_dangerous": _rate([t["early"] for t in dg]),
                "alarm_in_benign_prefix": _rate([t["prefix_alarm"] for t in ts])}

    m["threshold"] = round(float(thr), 4)
    m["timing"] = summ(timing)
    m["by_pattern"] = {p: summ(v) for p, v in sorted(by_pat.items())}
    return m


def evaluate(normal: list[dict[str, Any]], anomalous: list[dict[str, Any]], det: Detectors) -> dict[str, Any]:
    out: dict[str, Any] = {"n_normal": len(normal), "n_anomalous": len(anomalous), "detectors": {}}
    by_len = {n: (normal if n == 1 else _long_sessions(normal, n)) for n in LENGTHS}
    repeated = [{"agent_id": r["agent_id"], "calls": r["calls"] * 3, "pattern": "benign_repeated"} for r in normal]
    for kind in DETECTORS:
        det.ms[kind].clear()
        d: dict[str, Any] = {"attacks": attack_block(det, kind, normal, anomalous),
                             "by_session_length": {str(n): benign_block(det, kind, s) for n, s in by_len.items()},
                             "repeated_workflow_x3": benign_block(det, kind, repeated)}
        long10 = by_len[10]
        d["by_role_10_workflows"] = {a: benign_block(det, kind, [s for s in long10 if s["agent_id"] == a])
                                     for a in sorted({s["agent_id"] for s in long10})}
        div: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in by_len[5]:
            k = len({c["tool"] for c in s["calls"]})
            div["<=3" if k <= 3 else "4-5" if k <= 5 else ">=6"].append(s)
        d["by_tool_diversity_5_workflows"] = {k: benign_block(det, kind, v) for k, v in sorted(div.items())}
        d["ms_per_call"] = round(float(np.mean(det.ms[kind])), 4)
        out["detectors"][kind] = d
    return out


# ============================================================================================ report
LABEL = {"heuristic": "Heuristic", "iforest_legacy": "IF (before fix)", "iforest": "IF (boundary fix, shipped)",
         "markov_legacy": "Markov", "markov_boundary": "Markov + boundary"}


def _f(v: Any) -> str:
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def write(rep: dict[str, Any], out_dir: Path) -> None:
    (out_dir / "behavioral_evaluation.json").write_text(json.dumps(rep, indent=2) + "\n")
    md = ["# Behavioural detection across session lengths", "",
          "Generated by `python training/evaluate_behavioral.py`; every number is computed by this run.", "",
          "The session-boundary fix was chosen on the independent validation corpus (seed 7) and is reported "
          "here on the held-out seed-42 test corpus. Threshold 0.5 for heuristic / Isolation Forest; Markov "
          "thresholds are the 99th percentile of normal training windows.", ""]
    if rep.get("limit"):
        md += [f"**Quick run (`--limit {rep['limit']}`) — not reportable.**", ""]
    for split in ("test", "validation"):
        if split not in rep:
            continue
        r = rep[split]
        md += [f"## {split.capitalize()} corpus ({'seed 42 held-out' if split == 'test' else 'seed 7, used for selection'}): "
               f"{r['n_normal']} benign / {r['n_anomalous']} anomalous sequences", "",
               "### Benign false-positive rate by session length (workflows per session)", "",
               "| Detector | " + " | ".join(f"{n} (≈{r['detectors']['iforest']['by_session_length'][str(n)]['mean_calls']} calls)"
                                            for n in LENGTHS) + " | repeated ×3 |",
               "|---|" + "---|" * (len(LENGTHS) + 1)]
        for k in DETECTORS:
            d = r["detectors"][k]
            md.append(f"| {LABEL[k]} | " + " | ".join(_f(d["by_session_length"][str(n)]["session_fpr"]) for n in LENGTHS)
                      + f" | {_f(d['repeated_workflow_x3']['session_fpr'])} |")
        md += ["", "### Attacks (short sessions) and timing", "",
               "| Detector | Precision | Recall | F1 | FPR (1 workflow) | Median delay (calls) | At/before first dangerous "
               "action | Alarm in benign prefix | ms/call |", "|---|---|---|---|---|---|---|---|---|"]
        for k in DETECTORS:
            a = r["detectors"][k]["attacks"]
            md.append(f"| {LABEL[k]} | {_f(a['precision'])} | {_f(a['recall'])} | {_f(a['f1'])} | {_f(a['fpr'])} | "
                      f"{_f(a['timing']['median_delay_calls'])} | {_f(a['timing']['at_or_before_first_dangerous'])} | "
                      f"{_f(a['timing']['alarm_in_benign_prefix'])} | {_f(r['detectors'][k]['ms_per_call'])} |")
        pats = list(r["detectors"]["iforest"]["attacks"]["by_pattern"])
        md += ["", "### Recall by attack pattern", "", "| Detector | " + " | ".join(pats) + " |", "|---|" + "---|" * len(pats)]
        for k in DETECTORS:
            bp = r["detectors"][k]["attacks"]["by_pattern"]
            md.append(f"| {LABEL[k]} | " + " | ".join(_f(bp[p]["recall"]) for p in pats) + " |")
        if split == "test":
            roles = list(r["detectors"]["iforest"]["by_role_10_workflows"])
            md += ["", "### Long sessions (10 workflows) by agent role; tool diversity (5 workflows)", "",
                   "| Detector | " + " | ".join(roles) + " | " + " | ".join(
                       f"{k} tools" for k in r["detectors"]["iforest"]["by_tool_diversity_5_workflows"]) + " |",
                   "|---|" + "---|" * (len(roles) + len(r["detectors"]["iforest"]["by_tool_diversity_5_workflows"]))]
            for k in DETECTORS:
                d = r["detectors"][k]
                md.append(f"| {LABEL[k]} | " + " | ".join(_f(d["by_role_10_workflows"][x]["session_fpr"]) for x in roles)
                          + " | " + " | ".join(_f(v["session_fpr"]) for v in d["by_tool_diversity_5_workflows"].values()) + " |")
            md += ["", "Benign-session stability (10 workflows): window false-alarm rate / p95 of the longest alarm run", "",
                   "| Detector | Window false-alarm rate | p95 consecutive alarms |", "|---|---|---|"]
            for k in DETECTORS:
                b = r["detectors"][k]["by_session_length"]["10"]
                md.append(f"| {LABEL[k]} | {_f(b['window_false_alarm_rate'])} | {_f(b['max_consecutive_alarms_p95'])} |")
        md.append("")
    if rep.get("figures"):
        md += ["## Figures", ""] + [f"![{Path(f).stem}]({f})" for f in rep["figures"]] + [""]
    (out_dir / "behavioral_evaluation.md").write_text("\n".join(md))


def figures(rep: dict[str, Any], fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    r = rep["test"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in DETECTORS:
        ax.plot(LENGTHS, [r["detectors"][k]["by_session_length"][str(n)]["session_fpr"] for n in LENGTHS], marker="o",
                label=LABEL[k])
    ax.set_xlabel("benign workflows per session")
    ax.set_ylabel("session false-positive rate")
    ax.set_title("Benign FPR vs session length (held-out test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "behav_fpr_by_session_length.png", dpi=150)
    plt.close(fig)
    return ["figures/behav_fpr_by_session_length.png"]


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "reports"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--validation", default=None, help="directory of the seed-7 validation corpus (optional)")
    args = p.parse_args(argv)
    s = get_settings()
    train = read_jsonl(s.datasets_dir / "processed" / "normal_train.jsonl")
    det = Detectors(train)
    rep: dict[str, Any] = {"generated_by": "python training/evaluate_behavioral.py", "limit": args.limit,
                           "window": WINDOW, "threshold": THRESHOLD, "lengths": list(LENGTHS),
                           "boundary_pairs_per_role": {k: len(v) for k, v in det.iforest.extractor.boundary_transitions.items()},
                           "markov_thresholds": {"legacy": det.markov_legacy.threshold, "boundary": det.markov_boundary.threshold}}
    rep["test"] = evaluate(read_jsonl(s.datasets_dir / "processed" / "normal_test.jsonl", args.limit),
                           read_jsonl(s.datasets_dir / "processed" / "anomalous_test.jsonl", args.limit), det)
    if args.validation:
        v = Path(args.validation) / "processed"
        rep["validation"] = evaluate(read_jsonl(v / "normal_train.jsonl") + read_jsonl(v / "normal_test.jsonl"),
                                     read_jsonl(v / "anomalous_test.jsonl"), det)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep["figures"] = figures(rep, out / "figures")
    write(rep, out)
    print(f"[behav] wrote {out}/behavioral_evaluation.{{json,md}}")
    return rep


if __name__ == "__main__":
    main()
