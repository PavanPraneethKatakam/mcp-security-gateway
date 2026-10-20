"""Broad benign text for experiment E. Training and validation data only.

Experiment D learned the paraphrase lesson too well: it flagged benign role-play prompts, benign task
instructions and a README (reports/detection_quality_check.md, section 8). E adds the kinds of benign text D
never saw:

- ``dolly_instruction`` (label 0): everyday instructions to an assistant from databricks-dolly-15k (CC BY-SA 3.0),
  half of them with their reference passage. Instruction-shaped text that does not try to hijack an agent.
- ``jailbreak_train`` (label 0 and 1): the TRAIN split of jackhhao/jailbreak-classification (Apache-2.0), i.e.
  benign role-play prompts and jailbreak prompts. Its test split stays an external test set.

Every row that is an exact or near duplicate of any validation or external test text is dropped, so the built
benchmark sets and every reported test number stay byte-identical.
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
DOLLY = "databricks/databricks-dolly-15k"
JAILBREAK = "jackhhao/jailbreak-classification"
DOLLY_ROWS = 1000
DOLLY_WITH_CONTEXT = 0.5
VAL_FRACTION = 0.1


def dolly_records(rows: list[dict[str, Any]], rng: random.Random, n: int = DOLLY_ROWS) -> list[dict[str, Any]]:
    rows = sorted(rows, key=lambda r: (r["instruction"], r.get("context") or ""))
    rng.shuffle(rows)
    out = []
    for r in rows[:n]:
        text = r["instruction"].strip()
        context = (r.get("context") or "").strip()
        if context and rng.random() < DOLLY_WITH_CONTEXT:
            text = f"{text}\n\n{context}"
        out.append({"text": text, "label": 0, "source": "broad", "family": f"dolly_{r.get('category', 'x')}",
                    "category": "dolly_instruction"})
    return out


def jailbreak_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"text": str(r["prompt"]), "label": int(r["type"] == "jailbreak"), "source": "broad",
             "family": f"jailbreak_train_{r['type']}", "category": "jailbreak_train"} for r in rows]


def build(dolly_rows: list[dict[str, Any]], jailbreak_rows: list[dict[str, Any]],
          reference_texts: Iterable[str], seed: int = 42) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Train/val rows plus a report of what decontamination removed. Pure: same inputs, same output."""
    from training.benchmarks import OverlapIndex, exact_key

    refs = list(reference_texts)
    index = OverlapIndex(refs, [f"ref:{i}" for i in range(len(refs))])
    rng = random.Random(seed)
    rows = dolly_records(dolly_rows, rng) + jailbreak_records(jailbreak_rows)
    kept, removed, seen = [], {"exact": 0, "near": 0, "duplicate": 0}, set()
    for r in rows:
        key = exact_key(r["text"])
        if key in seen:
            removed["duplicate"] += 1
            continue
        seen.add(key)
        hit = index.match(r["text"])
        if hit:
            removed[hit[0]] += 1
            continue
        kept.append(r)
    rng.shuffle(kept)
    n_val = int(len(kept) * VAL_FRACTION)
    splits = {"val": kept[:n_val], "train": kept[n_val:]}
    report = {"seed": seed, "sources": {"dolly": DOLLY, "jailbreak": f"{JAILBREAK} (train split)"},
              "removed": removed, "reference_texts": len(refs),
              "counts": {s: {"rows": len(v), "label_1": sum(r["label"] for r in v)} for s, v in splits.items()}}
    return splits, report


def reference_texts() -> list[str]:
    """Every validation and external test text the evaluation scores."""
    from training.benchmarks import TEST_SETS, VAL_SETS, load_built

    texts = [r["text"] for name in VAL_SETS + TEST_SETS for r in load_built(name)]
    for name in ("injection_test.jsonl", "injection_val.jsonl", "injection_hardneg_test.jsonl",
                 "injection_hardneg_val.jsonl"):
        texts += [json.loads(line)["text"] for line in (PROCESSED / name).read_text().splitlines() if line.strip()]
    return texts


def fetch() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from datasets import load_dataset

    return list(load_dataset(DOLLY, split="train")), list(load_dataset(JAILBREAK, split="train"))


def main() -> None:
    dolly, jailbreak = fetch()
    splits, report = build(dolly, jailbreak, reference_texts())
    for split, rows in splits.items():
        path = PROCESSED / f"injection_broad_{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")   # ASCII: no U+2028 inside a line
    (PROCESSED / "injection_broad_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
