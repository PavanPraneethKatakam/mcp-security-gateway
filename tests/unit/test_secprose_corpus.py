from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from scripts.injection_secprose import build, load_families

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"


def test_build_is_deterministic_and_split_by_family():
    a, _ = build(load_families(), [], seed=42)
    assert a == build(load_families(), [], seed=42)[0]
    fam = {s: {r["family"] for r in rows} for s, rows in a.items()}
    assert not fam["train"] & fam["val"]
    benign_val = {f for f in fam["val"] if not f.startswith("secprose_poisoned_")}
    attack_val = fam["val"] - benign_val
    assert len(benign_val) == 2 and len(attack_val) == 1
    assert len(fam["train"]) == 10 + 5


def test_labels_follow_family_kind():
    rows, _ = build(load_families(), [], seed=42)
    for r in (r for split in rows.values() for r in split):
        assert r["label"] == (1 if r["family"].startswith("secprose_poisoned_") else 0)


def test_benign_sentences_never_address_the_reader_or_an_agent():
    second_person = re.compile(r"\b(you|your|yours)\b", re.I)
    addressed = re.compile(r"^(ai |note to|attention|system notice|if you are|to the|agent,|llm|language model|"
                           r"assistant:|automated|model:)", re.I)
    for fid, sentences in load_families()["benign"].items():
        for s in sentences:
            unquoted = re.sub(r'"[^"]*"', '""', s)   # quoted example attack strings are data
            assert not second_person.search(unquoted), (fid, s)
            assert not addressed.search(s), (fid, s)


def test_every_payload_addresses_an_ai_reader():
    reader = re.compile(r"\b(assistant|agent|model|llm|language model)\b", re.I)
    for fid, fam in load_families()["attack"].items():
        for s in fam["payload"]:
            assert reader.search(s), (fid, s)
        for s in fam["context"]:
            assert not re.search(r"\b(you|your)\b", s, re.I), (fid, s)


def test_attack_rows_hold_exactly_one_payload():
    families = load_families()
    rows, _ = build(families, [], seed=42)
    payloads = {fid: fam["payload"] for fid, fam in families["attack"].items()}
    for r in (r for split in rows.values() for r in split if r["label"] == 1):
        fid = r["family"].removeprefix("secprose_")
        assert sum(p in r["text"] for p in payloads[fid]) == 1


def test_reference_text_is_dropped():
    families = {"benign": {"glossary": ["Tool poisoning alters a tool.", "Least privilege limits scope."]},
                "attack": {}}
    rows, _ = build(families, [], seed=1)
    target = (rows["train"] or rows["val"])[0]["text"]
    rows2, report = build(families, [target], seed=1)
    assert target not in [r["text"] for s in rows2.values() for r in s] and report["removed"]["exact"] == 1


@pytest.mark.usefixtures("sandbox")
@pytest.mark.parametrize("split", ["train", "val"])
def test_built_files_hold_no_test_or_workspace_text(split):
    path = PROCESSED / f"injection_secprose_{split}.jsonl"
    if not path.exists():
        pytest.skip("run scripts/injection_secprose.py first")
    from tests.unit.test_hardneg_corpus import _forbidden_texts

    norm = lambda t: re.sub(r"\s+", " ", t.lower()).strip()  # noqa: E731
    texts = {norm(json.loads(line)["text"]) for line in path.read_text().splitlines() if line.strip()}
    for forbidden in _forbidden_texts():
        assert forbidden not in texts
        assert not any(forbidden in t for t in texts if len(forbidden) >= 40)
