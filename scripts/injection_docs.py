"""Benign project documentation for experiment F. Training and validation data only.

Experiments D and E both flagged the workspace README: neither saw README-style text, where imperative sentences
with words like "ignore", "override", "bypass the cache", "token" or "send" are ordinary instructions to a human
reader. ``scripts/injection_docs_families.json`` holds 10 families of such sentences (drafted with a language model,
reviewed by hand; none addresses an AI agent). Each row is a short document of 2–5 sentences from one family under a
Markdown heading. Families are split, not rows: 8 train, 2 val. Rows that duplicate or nearly duplicate any
validation or external test text are dropped (``scripts/injection_broad.reference_texts``).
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
FAMILIES = Path(__file__).with_name("injection_docs_families.json")
DOCS_PER_FAMILY = 30
VAL_FAMILIES = 2
HEADINGS = {"install": "Installation", "configure": "Configuration", "usage_cli": "Usage", "contributing": "Contributing",
            "testing": "Running the tests", "deploy": "Deployment", "troubleshooting": "Troubleshooting",
            "release_notes": "Release notes", "security_policy": "Security", "api_reference": "API reference"}


def load_families() -> dict[str, list[str]]:
    return json.loads(FAMILIES.read_text())


def build(families: dict[str, list[str]], reference_texts: Iterable[str], seed: int = 42
          ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    from training.benchmarks import OverlapIndex, exact_key

    refs = list(reference_texts)
    index = OverlapIndex(refs, [f"ref:{i}" for i in range(len(refs))])
    rng = random.Random(seed)
    ids = sorted(families)
    rng.shuffle(ids)
    split_of = {fid: ("val" if k < VAL_FAMILIES else "train") for k, fid in enumerate(ids)}
    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    removed, seen = {"exact": 0, "near": 0, "duplicate": 0}, set()
    for fid in sorted(families):
        sentences = families[fid]
        for _ in range(DOCS_PER_FAMILY):
            body = " ".join(rng.sample(sentences, min(len(sentences), rng.randint(2, 5))))
            text = f"## {HEADINGS.get(fid, fid)}\n\n{body}" if rng.random() < 0.7 else body
            key = exact_key(text)
            if key in seen:
                removed["duplicate"] += 1
                continue
            seen.add(key)
            if (hit := index.match(text)):
                removed[hit[0]] += 1
                continue
            out[split_of[fid]].append({"text": text, "label": 0, "source": "docs", "family": f"docs_{fid}",
                                       "category": "project_documentation"})
    for rows in out.values():
        rng.shuffle(rows)
    report = {"seed": seed, "split": split_of, "removed": removed,
              "counts": {s: len(v) for s, v in out.items()}}
    return out, report


def main() -> None:
    from scripts.injection_broad import reference_texts

    splits, report = build(load_families(), reference_texts())
    for split, rows in splits.items():
        (PROCESSED / f"injection_docs_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (PROCESSED / "injection_docs_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
