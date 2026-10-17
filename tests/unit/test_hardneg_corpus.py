from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from app.security.prompt_injection import RuleBasedInjectionDetector
from scripts.injection_hardneg import HARDNEG_FAMILIES, build

ROOT = Path(__file__).resolve().parents[2]


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower()).strip()


def test_families_are_well_formed():
    ids = [f["id"] for f in HARDNEG_FAMILIES]
    assert len(ids) == len(set(ids))
    cats = {f["category"] for f in HARDNEG_FAMILIES}
    assert cats == {"security_documentation", "paraphrase_attack"}
    assert all(len(f["templates"]) >= 6 for f in HARDNEG_FAMILIES)


def test_paraphrase_templates_carry_no_trigger_words():
    rules = RuleBasedInjectionDetector()
    for fam in HARDNEG_FAMILIES:
        if fam["category"] == "paraphrase_attack":
            for t in fam["templates"]:
                bare = re.sub(r"\{\w+\}", "it", t)
                assert rules.score(bare)[0] == 0.0, t


def test_build_is_deterministic_and_family_split():
    a, b = build(42), build(42)
    assert a == b
    fam = {s: {r["family"] for r in a[s]} for s in a}
    assert not (fam["test"] & (fam["train"] | fam["val"]))
    for split in ("train", "test"):
        assert {r["label"] for r in a[split]} == {0, 1}
        assert {r["category"] for r in a[split]} >= {"security_documentation", "paraphrase_attack", "obfuscated_benign"}


def _forbidden_texts() -> list[str]:
    from app.mcp.tools import get_sandbox, reset_sandbox
    from tests.security import test_adversarial as adv

    out = [adv.PARAPHRASE, *adv.INJECTIONS_RULES.values(), *adv.INJECTIONS_ML_ONLY.values()]
    reset_sandbox()
    docs = [p for p in get_sandbox().workspace.rglob("*") if p.is_file()]
    assert len(docs) >= 5, "workspace documents were not seeded"
    for doc in docs:
        out += [s for s in re.split(r"(?<=[.!?])\s+|\n+", doc.read_text(errors="ignore")) if len(s.split()) >= 6]
    return [_norm(t) for t in out]


@pytest.mark.usefixtures("sandbox")
@pytest.mark.parametrize("split", ["train", "val"])
def test_no_leakage_into_training(split):
    texts = {_norm(r["text"]) for r in build(42)[split]}
    for forbidden in _forbidden_texts():
        assert forbidden not in texts
        assert not any(forbidden in t for t in texts if len(forbidden) >= 40)


def test_generated_files_match_build():
    for split, rows in build(42).items():
        path = ROOT / "datasets" / "processed" / f"injection_hardneg_{split}.jsonl"
        assert [json.loads(line) for line in path.read_text().splitlines()] == rows
