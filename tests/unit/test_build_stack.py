from __future__ import annotations

import json

import numpy as np
import pytest

from training import build_stack
from training.fusion_split import half


def _write(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _rows(prefix, n, split):
    return [{"text": f"{prefix} {i}", "label": i % 2, "split": split} for i in range(n)]


@pytest.fixture
def data(tmp_path):
    proc = tmp_path / "processed"
    proc.mkdir()
    for n in build_stack.BANK_LOCAL:
        _write(proc / f"{n}.jsonl", [{"text": f"{n} {i}", "label": i % 2} for i in range(6)]
               + [{"text": f"{n} 0", "label": 0}])  # duplicate
    for n in build_stack.FIT_LOCAL:
        _write(proc / f"{n}.jsonl", [{"text": f"{n} {i}", "label": i % 2} for i in range(80)])
    seen: list[str] = []

    def loader(name):
        seen.append(name)
        split = "train" if name.endswith("_train") else "val"
        return _rows(name, 80 if split == "val" else 6, split)

    return proc, loader, seen


def test_bank_rows_use_training_files_only(data):
    proc, loader, seen = data
    texts, labels, counts = build_stack.load_bank_rows(proc, loader)
    assert set(counts) == set(build_stack.BANK_BUILT + build_stack.BANK_LOCAL)
    assert all(n.endswith("_train") for n in seen)
    assert len(texts) == len(set(texts)) == len(labels) == sum(counts.values())
    assert counts["injection_hardneg_train"] == 6  # duplicate dropped
    assert not any("test" in n or "val" in n for n in counts)


def test_bank_rejects_non_train_rows(data):
    proc, _, _ = data
    with pytest.raises(ValueError, match="non-train"):
        build_stack.load_bank_rows(proc, lambda n: _rows(n, 3, "val"))


def test_fit_rows_are_fit_half_of_validation_only(data):
    proc, loader, seen = data
    texts, labels, counts = build_stack.load_fit_rows(proc, loader)
    assert all(n.endswith("_val") for n in seen)
    assert len(texts) == len(labels) == sum(counts.values()) > 0
    assert all(half(t) == "fit" for t in texts)  # canonical form of these plain strings is unchanged
    assert set(counts) == set(build_stack.FIT_LOCAL + build_stack.FIT_BUILT)


def test_fit_rejects_non_validation_rows(data):
    proc, _, _ = data
    with pytest.raises(ValueError, match="non-validation"):
        build_stack.load_fit_rows(proc, lambda n: _rows(n, 3, "test"))


def test_source_name_guard():
    with pytest.raises(ValueError):
        build_stack._check_name("injection_test", "_train")


class FakeEmbedder:
    def embed(self, texts):
        out = np.array([[1.0 if "1" in t else 0.0, 1.0] for t in texts], dtype=np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class FakeClassifier:
    def predict_proba(self, texts):
        return [0.9 if t.endswith("1") else 0.1 for t in texts]


def test_build_writes_artifacts(data, tmp_path):
    pytest.importorskip("app.security.similarity")
    proc, loader, _ = data
    out = tmp_path / "I_test"
    meta = build_stack.build(out, "fake/embedder", 3, tmp_path / "base", embedder=FakeEmbedder(),
                             classifier=FakeClassifier(), processed=proc, loader=loader)
    assert (out / "bank.npz").exists() and (out / "fit_report.json").exists()
    assert not (out / "config.json").exists()
    on_disk = json.loads((out / "metadata.json").read_text())
    assert on_disk == meta
    st = meta["stack"]
    assert st["k"] == 3 and len(st["weights"]) == 3 and st["embedder"] == "embedder" and st["bank"] == "bank.npz"
    assert meta["embedder_id"] == "fake/embedder" and "bank_sources" in meta and "fit_sources" in meta
    rep = json.loads((out / "fit_report.json").read_text())
    assert rep["fit_rows"] == sum(meta["fit_sources"].values()) and 0 <= rep["fit_accuracy"] <= 1


def test_main_parses_args(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(build_stack, "build", lambda out, emb, k, base, **kw: got.update(out=out, emb=emb, k=k, base=base, kw=kw))
    build_stack.main(["--embedder", "x/y", "--k", "5", "--out", str(tmp_path / "o")])
    assert got["emb"] == "x/y" and got["k"] == 5 and got["base"].name == "prompt_classifier"
    j = {k: got["kw"][k] for k in ("deepset_split", "class_weight", "calibrate_recall")}
    assert j == {"deepset_split": False, "class_weight": "none", "calibrate_recall": False}
    assert got["kw"]["mode"] == "fusion" and got["kw"]["extra_sources"] is False   # candidate I/J rebuild unchanged


def test_main_parses_j_flags(monkeypatch, tmp_path):
    got = {}
    monkeypatch.setattr(build_stack, "build", lambda out, emb, k, base, **kw: got.update(kw))
    build_stack.main(["--embedder", "x/y", "--out", str(tmp_path / "o"), "--deepset-split",
                      "--class-weight", "balanced", "--calibrate-recall"])
    assert {k: got[k] for k in ("deepset_split", "class_weight", "calibrate_recall")} == {
        "deepset_split": True, "class_weight": "balanced", "calibrate_recall": True}
