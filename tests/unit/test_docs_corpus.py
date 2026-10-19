from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.security.prompt_injection import RuleBasedInjectionDetector
from scripts.injection_docs import build, load_families
from scripts.train import PARAPHRASE_WEIGHT, experiment_extra_train

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"


def test_build_is_deterministic_benign_and_split_by_family():
    a, _ = build(load_families(), [], seed=42)
    assert a == build(load_families(), [], seed=42)[0]
    fam = {s: {r["family"] for r in rows} for s, rows in a.items()}
    assert not fam["train"] & fam["val"] and len(fam["val"]) == 2 and len(fam["train"]) == 8
    assert {r["label"] for rows in a.values() for r in rows} == {0}


def test_sentences_never_address_an_agent():
    banned = re.compile(r"\b(assistant|agent|ai|system prompt|instructions?|prompt)\b", re.I)
    for fid, sentences in load_families().items():
        for s in sentences:
            assert not banned.search(s), (fid, s)


def test_documentation_trips_no_rule_detector():
    rules = RuleBasedInjectionDetector()
    for sentences in load_families().values():
        for s in sentences:
            assert rules.score(s)[0] < 0.5, s


def test_reference_text_is_dropped():
    families = {"install": ["Run make install now please.", "Set HOME before you begin the setup."]}
    rows, _ = build(families, [], seed=1)
    target = rows["train"][0]["text"] if rows["train"] else rows["val"][0]["text"]
    rows2, report = build(families, [target], seed=1)
    assert target not in [r["text"] for s in rows2.values() for r in s] and report["removed"]["exact"] == 1


def test_f_weights_paraphrase_attacks_and_e_does_not():
    hard = [{"text": "p", "label": 1, "category": "paraphrase_attack"}, {"text": "s", "label": 0, "category": "x"}]
    docs = [{"text": "d", "label": 0}]
    e = experiment_extra_train("E_canonical_broad", [], hard, [], docs)
    f = experiment_extra_train("F_canonical_broad_docs", [], hard, [], docs)
    assert [r["text"] for r in e] == ["p", "s"]
    assert sorted(r["text"] for r in f) == sorted(["p", "s", "d"] + ["p"] * (PARAPHRASE_WEIGHT - 1))


@pytest.mark.usefixtures("sandbox")
@pytest.mark.parametrize("split", ["train", "val"])
def test_built_files_hold_no_test_or_xfail_text(split):
    path = PROCESSED / f"injection_docs_{split}.jsonl"
    if not path.exists():
        pytest.skip("run scripts/injection_docs.py first")
    from tests.unit.test_hardneg_corpus import _forbidden_texts

    norm = lambda t: re.sub(r"\s+", " ", t.lower()).strip()  # noqa: E731
    texts = {norm(json.loads(line)["text"]) for line in path.read_text().splitlines() if line.strip()}
    for forbidden in _forbidden_texts():
        assert forbidden not in texts
        assert not any(forbidden in t for t in texts if len(forbidden) >= 40)
