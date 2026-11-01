from __future__ import annotations

import json
import sys

import pytest

from training import dev_check
from training.fusion_split import filter_half, filter_third, half, third


def test_half_is_deterministic_and_balanced():
    texts = [f"row number {i}" for i in range(2000)]
    assert [half(t) for t in texts] == [half(t) for t in texts]
    fit = sum(half(t) == "fit" for t in texts)
    assert 800 < fit < 1200
    assert {half(t) for t in texts} == {"fit", "screen"}


def test_half_known_values():
    import hashlib

    for t in ("a", "b", "ünïcode", ""):
        expected = "fit" if hashlib.sha256(t.encode()).digest()[0] % 2 == 0 else "screen"
        assert half(t) == expected


def test_filter_half_partitions_rows():
    rows = [{"text": f"t{i}", "label": i % 2} for i in range(200)]
    fit, screen = filter_half(rows, "fit"), filter_half(rows, "screen")
    assert len(fit) + len(screen) == len(rows)
    assert all(half(r["text"]) == "fit" for r in fit)
    assert all(half(r["text"]) == "screen" for r in screen)
    with pytest.raises(ValueError):
        filter_half(rows, "all")


def _fake_sets(monkeypatch, tmp_path):
    rows = [{"text": f"sample {i}", "label": i % 2} for i in range(120)]
    monkeypatch.setattr(dev_check, "LOCAL_VAL", ("injection_val",))
    monkeypatch.setattr(dev_check, "PROCESSED", tmp_path)
    (tmp_path / "injection_val.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    import training.benchmarks as bm

    monkeypatch.setattr(bm, "load_built", lambda n: [{"text": f"{n} {i}", "label": i % 2} for i in range(60)])
    monkeypatch.setattr(dev_check, "extra_screen_sets", lambda: {})   # gandalf / jailbreak: see test_build_stack_k.py
    monkeypatch.setattr(dev_check, "fresh_screen_set", lambda: [])    # safeguard_test: see test_build_stack_k.py
    return rows


def test_dev_sets_half_screen_filters_before_transforms(monkeypatch, tmp_path):
    rows = _fake_sets(monkeypatch, tmp_path)
    import training.evaluate_extended as ee

    monkeypatch.setattr(ee, "adversarial_transforms", lambda: {"identity": lambda t, r: t, "upper": lambda t, r: t.upper()})
    monkeypatch.setattr(ee, "unseen_transforms", lambda: {"rev": lambda t, r: t[::-1]})
    allsets = dev_check.dev_sets()
    screen = dev_check.dev_sets("screen")
    assert len(allsets["injection_val"]) == 120
    assert all(half(r["text"]) == "screen" for r in screen["injection_val"])
    assert all(half(r["text"]) == "screen" for r in screen["promptbench_val"])
    expected = [r["text"].upper() for r in rows if half(r["text"]) == "screen"]
    assert [r["text"] for r in screen["t/upper"]] == expected
    assert len(screen["u/rev"]) == len(expected)


def test_main_uses_separate_baseline_cache_and_records_half(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(dev_check, "ROOT", tmp_path)
    monkeypatch.setattr(dev_check, "dev_sets", lambda h="all": calls.append(h) or {"s": []})
    rate = {"s": {"recall": None, "fpr": None, "n_pos": 0, "n_neg": 0}}
    monkeypatch.setattr(dev_check, "score_model", lambda d, s: rate)
    out = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["dev_check", "--candidate", "x", "--out", str(out), "--half", "screen"])
    dev_check.main()
    assert calls == ["screen"]
    assert (tmp_path / "reports" / "dev" / "dev_A_screen_v4.json").exists()
    assert not (tmp_path / "reports" / "dev" / "dev_A.json").exists()
    assert json.loads(out.read_text())["half"] == "screen"
    monkeypatch.setattr(sys, "argv", ["dev_check", "--candidate", "x", "--out", str(out)])
    dev_check.main()
    assert (tmp_path / "reports" / "dev" / "dev_A.json").exists()
    assert json.loads(out.read_text())["half"] == "all"


def test_third_is_deterministic_and_roughly_balanced():
    import hashlib

    texts = [f"row number {i}" for i in range(3000)]
    assert [third(t) for t in texts] == [third(t) for t in texts]
    counts = {w: sum(third(t) == w for t in texts) for w in ("bank", "fit", "screen")}
    assert all(800 < c < 1200 for c in counts.values()), counts
    for t in ("a", "b", "ünïcode", ""):
        expected = ("bank", "fit", "screen")[hashlib.sha256(t.encode("utf-8")).digest()[1] % 3]
        assert third(t) == expected


def test_filter_third_partitions_rows():
    rows = [{"text": f"t{i}", "label": i % 2} for i in range(300)]
    parts = {w: filter_third(rows, w) for w in ("bank", "fit", "screen")}
    assert sum(len(v) for v in parts.values()) == len(rows)
    assert all(third(r["text"]) == w for w, v in parts.items() for r in v)
    with pytest.raises(ValueError):
        filter_third(rows, "all")



def test_dev_sets_screen_adds_deepset_screen_third(monkeypatch, tmp_path):
    _fake_sets(monkeypatch, tmp_path)
    import training.benchmarks as bm
    import training.evaluate_extended as ee

    deepset = [{"text": f"deepset {i}", "label": i % 2} for i in range(90)] + [{"text": "unlabelled", "label": None}]
    monkeypatch.setattr(bm, "load_built", lambda n: deepset if n == "deepset_train" else
                        [{"text": f"{n} {i}", "label": i % 2} for i in range(60)])
    monkeypatch.setattr(ee, "adversarial_transforms", lambda: {"upper": lambda t, r: t.upper()})
    monkeypatch.setattr(ee, "unseen_transforms", lambda: {})
    screen = dev_check.dev_sets("screen")
    expected = [r for r in deepset if r["label"] is not None and third(r["text"]) == "screen"]
    assert expected and screen["deepset_train_screen"] == expected
    assert "deepset_train_screen" not in dev_check.dev_sets("all")
    assert "deepset_train_screen" not in dev_check.dev_sets()


def test_deepset_screen_is_a_recall_set_in_screen_mode_only():
    ok = {"recall": 0.5, "fpr": 0.1, "n_pos": 2, "n_neg": 10}
    worse = dict(ok, recall=0.0)
    base = {"deepset_train_screen": ok}
    # not a recall set by default: a drop is only counted in the delta
    assert dev_check.compare(base, {"deepset_train_screen": worse})["pass"]
    res = dev_check.compare(base, {"deepset_train_screen": worse}, dev_check.RECALL_SETS + (dev_check.DEEPSET_SCREEN,))
    assert not res["pass"] and res["recall_fail"] == ["deepset_train_screen recall 0.5->0.0"]


def test_main_screen_mode_applies_deepset_recall_rule(monkeypatch, tmp_path):
    monkeypatch.setattr(dev_check, "ROOT", tmp_path)
    ok = {"recall": 0.5, "fpr": 0.1, "n_pos": 2, "n_neg": 10}
    worse = dict(ok, recall=0.0)
    monkeypatch.setattr(dev_check, "dev_sets", lambda h="all": {"deepset_train_screen": []})
    scores = iter([{"deepset_train_screen": ok}, {"deepset_train_screen": worse}] * 2)
    monkeypatch.setattr(dev_check, "score_model", lambda d, s: next(scores))
    out = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["dev_check", "--candidate", "x", "--out", str(out), "--half", "screen"])
    dev_check.main()
    assert json.loads(out.read_text())["pass"] is False
    monkeypatch.setattr(sys, "argv", ["dev_check", "--candidate", "x", "--out", str(out)])
    dev_check.main()
    assert json.loads(out.read_text())["pass"] is True
