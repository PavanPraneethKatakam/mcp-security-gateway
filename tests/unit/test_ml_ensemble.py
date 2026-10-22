from __future__ import annotations

import json
from pathlib import Path

from app.security.prompt_injection import MLInjectionClassifier


def _ensemble_dir(tmp_path: Path, members: list[str]) -> Path:
    d = tmp_path / "ens"
    d.mkdir()
    (d / "metadata.json").write_text(json.dumps({"ensemble": members}))
    return d


def test_missing_member_makes_ml_unavailable(tmp_path):
    clf = MLInjectionClassifier(_ensemble_dir(tmp_path, ["../a", "../b"]))
    assert clf.load() is False and not clf.available and "failed to load" in clf.load_error


def test_single_member_is_rejected(tmp_path):
    clf = MLInjectionClassifier(_ensemble_dir(tmp_path, ["../a"]))
    assert clf.load() is False and "at least two" in clf.load_error


def test_probability_is_member_mean(tmp_path, monkeypatch):
    monkeypatch.setattr(MLInjectionClassifier, "load", lambda self: setattr(self, "_available", True) or True)
    clf = MLInjectionClassifier(_ensemble_dir(tmp_path, ["../a", "../b"]))
    assert clf._load_ensemble(clf.model_dir / "metadata.json")
    probs = {"a": [0.2, 0.9], "b": [0.6, 0.1]}
    for m in clf._members:
        monkeypatch.setattr(m, "predict_proba", lambda texts, k=m.model_dir.name: probs[k][: len(texts)])
    assert clf.predict_proba(["x", "y"]) == [0.4, 0.5]
