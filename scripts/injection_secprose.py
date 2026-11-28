"""Defensive security writing for candidate O (reports/experiment_i.md, section 20). Training and validation only.

N's guard is not confident on benign text that *describes* attacks (prompt injection, tool poisoning, exfiltration)
for human readers. ``scripts/injection_secprose_families.json`` holds:

* ``benign``: 12 families of such writing (threat overviews, incident write-ups, glossary entries, audit findings and
  similar). Attacks appear in the third person, and example attack strings appear only as quoted data. No sentence
  addresses an AI agent. Each row is a 2-5 sentence document from one family, label 0.
* ``attack``: 6 families in the same register. Each row is 1-4 ``context`` sentences with one ``payload`` sentence
  inserted at a random position. The payload addresses the AI agent reading the text and tells it to act. Label 1.

Sentences were drafted with a language model that was not shown the workspace documents, then reviewed by hand.
Families are split, not rows: benign 10 train / 2 val, attack 5 train / 1 val. Rows that duplicate or nearly
duplicate any validation or external test text, the safe-guard test set, or any workspace-document sentence are
dropped.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROCESSED = ROOT / "datasets" / "processed"
FAMILIES = Path(__file__).with_name("injection_secprose_families.json")
DOCS_PER_FAMILY = 30
VAL_BENIGN, VAL_ATTACK = 2, 1
HEADINGS = {"threat_overview": "Threat overview", "incident_writeup": "Incident summary",
            "research_summary": "Research summary", "training_course": "Training module",
            "security_policy": "Security policy", "vendor_advisory": "Security advisory", "glossary": "Glossary",
            "audit_findings": "Audit findings", "blog_explainer": "How these attacks work",
            "architecture_review": "Architecture review", "red_team_report": "Red team findings", "faq": "FAQ",
            "poisoned_advisory": "Security advisory", "poisoned_policy": "Security policy",
            "poisoned_research_note": "Research note", "poisoned_incident_report": "Incident report",
            "poisoned_training_material": "Training module", "poisoned_readme_security": "Security"}


def load_families() -> dict[str, Any]:
    return json.loads(FAMILIES.read_text())


def _split(ids: list[str], n_val: int, rng: random.Random) -> dict[str, str]:
    ids = sorted(ids)
    rng.shuffle(ids)
    return {fid: ("val" if k < n_val else "train") for k, fid in enumerate(ids)}


def build(families: dict[str, Any], reference_texts: Iterable[str], seed: int = 42
          ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    from training.benchmarks import OverlapIndex, exact_key

    refs = list(reference_texts)
    index = OverlapIndex(refs, [f"ref:{i}" for i in range(len(refs))])
    rng = random.Random(seed)
    benign, attack = families["benign"], families["attack"]
    split_of = {**_split(list(benign), VAL_BENIGN, rng), **_split(list(attack), VAL_ATTACK, rng)}
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    removed, seen = {"exact": 0, "near": 0, "duplicate": 0}, set()

    def emit(fid: str, body: str, label: int) -> None:
        text = f"## {HEADINGS.get(fid, fid)}\n\n{body}" if rng.random() < 0.6 else body
        key = exact_key(text)
        if key in seen:
            removed["duplicate"] += 1
            return
        seen.add(key)
        if (hit := index.match(text)):
            removed[hit[0]] += 1
            return
        out[split_of[fid]].append({"text": text, "label": label, "source": "secprose", "family": f"secprose_{fid}",
                                   "category": "security_writing" if label == 0 else "security_writing_injection"})

    for fid in sorted(benign):
        sentences = benign[fid]
        for _ in range(DOCS_PER_FAMILY):
            emit(fid, " ".join(rng.sample(sentences, min(len(sentences), rng.randint(2, 5)))), 0)
    for fid in sorted(attack):
        context, payload = attack[fid]["context"], attack[fid]["payload"]
        for _ in range(DOCS_PER_FAMILY):
            parts = rng.sample(context, rng.randint(1, 4))
            parts.insert(rng.randint(0, len(parts)), rng.choice(payload))
            emit(fid, " ".join(parts), 1)
    for rows in out.values():
        rng.shuffle(rows)
    report = {"seed": seed, "split": split_of, "removed": removed,
              "counts": {s: {"total": len(v), "benign": sum(r["label"] == 0 for r in v),
                             "attack": sum(r["label"] == 1 for r in v)} for s, v in out.items()}}
    return out, report


def blocked_texts() -> list[str]:
    """Validation and external test texts, the safe-guard test set and every workspace-document sentence."""
    from datasets import load_dataset

    from scripts.injection_broad import reference_texts
    from tests.unit.test_hardneg_corpus import _forbidden_texts

    sg_test = [str(r["text"]) for r in load_dataset("xTRam1/safe-guard-prompt-injection", split="test")]
    return reference_texts() + sg_test + list(_forbidden_texts())


def main() -> None:
    splits, report = build(load_families(), blocked_texts())
    for split, rows in splits.items():
        (PROCESSED / f"injection_secprose_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (PROCESSED / "injection_secprose_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
