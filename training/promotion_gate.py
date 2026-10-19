"""Strict promotion gate for a candidate classifier against model A (declared before training; used for D and E).
Mechanical: no judgement, no threshold re-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

RECALL_SETS = ("synthetic_heldout_families", "deepset_prompt_injections_test", "gandalf_ignore_instructions_test")
DOCS = ("research/llm_security.md", "research/mcp_overview.md")
A, D = "ml:A_synthetic_baseline", "ml:D_canonical_hardneg"


def _cond(name: str, failures: list[str]) -> dict[str, Any]:
    return {"name": name, "passed": not failures, "detail": "; ".join(failures) or "ok"}


def gate(a_ext: dict, d_ext: dict, bench: dict, core_before: dict, core_after: dict,
         paraphrase_score: float, candidate: str = D) -> dict[str, Any]:
    fpr_fail: list[str] = []
    for name, res in a_ext["generalisation"]["results"].items():
        fa, fd = res["ml"].get("fpr"), d_ext["generalisation"]["results"][name]["ml"].get("fpr")
        if fa is not None and fd is not None and fd > fa:
            fpr_fail.append(f"{name} fpr {fa}->{fd}")
    for section in ("results", "unseen"):
        for name, res in a_ext["adversarial"].get(section, {}).items():
            fa, fd = res["ml"]["fpr"], d_ext["adversarial"][section][name]["ml"]["fpr"]
            if fd > fa:
                fpr_fail.append(f"{section}/{name} fpr {fa}->{fd}")
    for name, res in bench["results"].items():
        if not res.get("n_neg"):
            continue
        fa, fd = res["configs"][A]["production_0.5"]["fpr"], res["configs"][candidate]["production_0.5"]["fpr"]
        if fd > fa:
            fpr_fail.append(f"benchmark/{name} fpr {fa}->{fd}")

    recall_fail = []
    for name in RECALL_SETS:
        ra = a_ext["generalisation"]["results"][name]["ml"]["recall"]
        rd = d_ext["generalisation"]["results"][name]["ml"]["recall"]
        if rd < ra:
            recall_fail.append(f"{name} recall {ra}->{rd}")

    docs = {d["path"]: d["ml"] for d in d_ext["workspace_documents"]["documents"]}
    xfail_fail = [f"{p} {docs[p]} >= 0.6" for p in DOCS if docs[p] >= 0.6]
    if paraphrase_score < 0.85:
        xfail_fail.append(f"paraphrase {paraphrase_score} < 0.85")

    gw_fail = []
    before = core_before["gateway"]["ml"]["per_category"]
    for cat, met in core_after["gateway"]["ml"]["per_category"].items():
        if met["fpr"] > before[cat]["fpr"]:
            gw_fail.append(f"gateway/{cat} fpr {before[cat]['fpr']}->{met['fpr']}")

    conditions = [_cond("benign_fpr", fpr_fail), _cond("recall", recall_fail),
                  _cond("xfails", xfail_fail), _cond("gateway_fpr", gw_fail)]
    return {"promote": all(c["passed"] for c in conditions), "conditions": conditions}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("a-ext", "d-ext", "bench", "core-before", "core-after"):
        p.add_argument(f"--{flag}", required=True, type=Path)
    p.add_argument("--paraphrase-score", required=True, type=float)
    p.add_argument("--candidate", default=D, help="benchmark config of the candidate, e.g. ml:E_canonical_broad")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    load = lambda path: json.loads(path.read_text())  # noqa: E731
    verdict = gate(load(a.a_ext), load(a.d_ext), load(a.bench), load(a.core_before), load(a.core_after),
                   a.paraphrase_score, candidate=a.candidate)
    a.out.write_text(json.dumps(verdict, indent=2))
    for c in verdict["conditions"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['name']}: {c['detail']}")
    print("PROMOTE" if verdict["promote"] else "KEEP MODEL A")


if __name__ == "__main__":
    main()
