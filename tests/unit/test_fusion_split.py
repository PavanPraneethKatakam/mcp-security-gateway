from __future__ import annotations

import json
import sys

import pytest

from training import dev_check
from training.fusion_split import filter_half, half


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
    assert (tmp_path / "reports" / "dev" / "dev_A_screen.json").exists()
    assert not (tmp_path / "reports" / "dev" / "dev_A.json").exists()
    assert json.loads(out.read_text())["half"] == "screen"
    monkeypatch.setattr(sys, "argv", ["dev_check", "--candidate", "x", "--out", str(out)])
    dev_check.main()
    assert (tmp_path / "reports" / "dev" / "dev_A.json").exists()
    assert json.loads(out.read_text())["half"] == "all"
