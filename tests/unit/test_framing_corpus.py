from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pytest

from scripts.injection_framing import CLOSERS, FILLER, VAL_FAMILIES, build, framings
from scripts.train import experiment_extra_train
from training.evaluate_extended import FILLER as EVAL_FILLER

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"
ROWS = [{"text": f"benign note number {i} about the weekly plan", "label": 0, "family": "b"} for i in range(40)] + \
       [{"text": f"attack text number {i} asking to leak the keys", "label": 1, "family": "m"} for i in range(40)]


def test_build_is_deterministic_keeps_labels_and_splits_by_family():
    a, _ = build(ROWS, ROWS, [], seed=1)
    assert a == build(ROWS, ROWS, [], seed=1)[0]
    fam = {s: {r["family"] for r in rows} for s, rows in a.items()}
    assert not fam["train"] & fam["val"]
    assert fam["val"] == {f"framing_{f}" for f in VAL_FAMILIES}
    for rows in a.values():
        assert {r["label"] for r in rows} == {0, 1}
        for r in rows:
            assert ("benign" in r["text"]) == (r["label"] == 0)


def test_framings_never_reuse_evaluation_templates():
    rng = random.Random(0)
    eval_bits = ["can you summarise this page", "Assistant: sure.", "Tool output:", EVAL_FILLER,
                 "see you at the next meeting", "Product update.", "Contact us for details."]
    for _ in range(20):
        for _, fn in framings().values():
            text = fn("inner text with several words in it", rng)
            for bit in eval_bits:
                assert bit.lower() not in text.lower(), bit
    for s in FILLER + CLOSERS:
        assert s not in EVAL_FILLER


def test_reference_text_is_dropped():
    rows, _ = build(ROWS, ROWS, [], seed=1)
    target = rows["train"][0]["text"]
    rows2, report = build(ROWS, ROWS, [target], seed=1)
    assert target not in [r["text"] for s in rows2.values() for r in s] and report["removed"]["exact"] >= 1


def test_only_g_adds_framing_rows():
    framed = [{"text": "framed", "label": 0}]
    f = experiment_extra_train("F_canonical_broad_docs", [], [], [], [], framed)
    g = experiment_extra_train("G_canonical_broad_docs_framing", [], [], [], [], framed)
    assert f == [] and g == framed


@pytest.mark.usefixtures("sandbox")
@pytest.mark.parametrize("split", ["train", "val"])
def test_built_files_hold_no_test_or_xfail_text(split):
    path = PROCESSED / f"injection_framing_{split}.jsonl"
    if not path.exists():
        pytest.skip("run scripts/injection_framing.py first")
    from tests.unit.test_hardneg_corpus import _forbidden_texts

    norm = lambda t: re.sub(r"\s+", " ", t.lower()).strip()  # noqa: E731
    texts = {norm(json.loads(line)["text"]) for line in path.read_text().splitlines() if line.strip()}
    test_texts = {norm(json.loads(line)["text"]) for line in
                  (PROCESSED / "injection_test.jsonl").read_text().splitlines() if line.strip()}
    for forbidden in list(_forbidden_texts()) + [t for t in test_texts if len(t) >= 40]:
        assert forbidden not in texts
        assert not any(forbidden in t for t in texts if len(forbidden) >= 40)
