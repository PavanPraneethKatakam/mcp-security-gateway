from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_EPS = 1e-4


class SentenceEmbedder:
    """Mean-pooled, L2-normalised sentence embeddings from a local transformers encoder."""

    def __init__(self, model_dir: Path, max_length: int = 128) -> None:
        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self._lock = threading.Lock()   # HF fast tokenizers are not safe for concurrent use
        self._tokenizer: Any = None
        self._model: Any = None

    def load(self) -> None:
        """Load tokenizer and encoder from ``model_dir`` (no network). Raises on failure."""
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True)
        model.eval()
        self._tokenizer, self._model = tokenizer, model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an ``(n, d)`` float32 array of unit-length embeddings."""
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("SentenceEmbedder not loaded")
        import torch

        rows: list[np.ndarray] = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            with self._lock, torch.inference_mode():
                encoded = self._tokenizer(
                    batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                )
                hidden = self._model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            rows.append(pooled.to(torch.float32).cpu().numpy())
        if not rows:
            return np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(rows, axis=0).astype(np.float32, copy=False)


class NLIScorer:
    """Zero-shot NLI score: logit of P(entailment) that a text (premise) entails one fixed hypothesis."""

    def __init__(self, model_dir: Path, hypothesis: str, max_length: int = 256) -> None:
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError("NLI hypothesis must be a non-empty string")
        self.model_dir = Path(model_dir)
        self.hypothesis = hypothesis
        self.max_length = max_length
        self._lock = threading.Lock()   # HF fast tokenizers are not safe for concurrent use
        self._tokenizer: Any = None
        self._model: Any = None
        self.entailment_index: int | None = None

    def load(self) -> None:
        """Load tokenizer and classifier from ``model_dir`` (no network). Raises if there is no entailment label."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), local_files_only=True)
        model.eval()
        index = [int(i) for i, label in model.config.id2label.items() if str(label).strip().lower() == "entailment"]
        if len(index) != 1:
            raise ValueError(f"NLI model labels {dict(model.config.id2label)} have no unique 'entailment' label")
        self._tokenizer, self._model, self.entailment_index = tokenizer, model, index[0]

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        """``(n,)`` float32 ``logit(clip(P(entailment), 1e-7, 1 - 1e-7))`` of each text against the hypothesis."""
        if self._model is None or self._tokenizer is None or self.entailment_index is None:
            raise RuntimeError("NLIScorer not loaded")
        import torch

        out: list[np.ndarray] = []
        batch_size = 16
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            with self._lock, torch.inference_mode():
                encoded = self._tokenizer(
                    batch, [self.hypothesis] * len(batch), truncation="only_first", padding=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                probs = torch.softmax(self._model(**encoded).logits.to(torch.float64), dim=1)[:, self.entailment_index]
            out.append(probs.cpu().numpy())
        if not out:
            return np.zeros(0, dtype=np.float32)
        p = np.clip(np.concatenate(out), 1e-7, 1.0 - 1e-7)
        return np.log(p / (1.0 - p)).astype(np.float32)


class SimilarityBank:
    """Labelled reference embeddings; scores a query by its nearest neighbours of each label."""

    def __init__(self, embeddings: np.ndarray, labels: np.ndarray) -> None:
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.labels = np.asarray(labels).astype(np.int8)
        if self.embeddings.ndim != 2 or self.labels.shape != (self.embeddings.shape[0],):
            raise ValueError("bank needs embeddings (n, d) and labels (n,)")
        self._pos = self.embeddings[self.labels == 1]
        self._neg = self.embeddings[self.labels == 0]

    @classmethod
    def load(cls, path: Path) -> SimilarityBank:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(data["embeddings"], data["labels"])

    def save(self, path: Path) -> None:
        np.savez_compressed(
            Path(path), embeddings=self.embeddings.astype(np.float16), labels=self.labels.astype(np.int8)
        )

    @staticmethod
    def _topk_mean(query: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
        if ref.shape[0] == 0 or k <= 0:
            return np.zeros(query.shape[0], dtype=np.float32)
        sims = query @ ref.T
        kk = min(k, ref.shape[0])
        top = np.partition(sims, ref.shape[0] - kk, axis=1)[:, ref.shape[0] - kk :]
        return top.mean(axis=1).astype(np.float32)

    def features(self, query: np.ndarray, k: int) -> np.ndarray:
        """``(n, 2)``: mean top-k cosine similarity to attack rows, and to benign rows."""
        q = np.asarray(query, dtype=np.float32)
        if q.ndim != 2:
            raise ValueError("query must be 2-D")
        return np.stack([self._topk_mean(q, self._pos, k), self._topk_mean(q, self._neg, k)], axis=1).astype(
            np.float32
        )


class LinearProbe:
    """A linear classifier on the frozen sentence embeddings; its logit ``E @ w + b`` is the override margin."""

    def __init__(self, weights: np.ndarray, bias: float) -> None:
        self.weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        self.bias = float(bias)

    @classmethod
    def load(cls, path: Path) -> LinearProbe:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(data["weights"], float(data["bias"].reshape(-1)[0]))

    def save(self, path: Path) -> None:
        np.savez_compressed(
            Path(path), weights=self.weights.astype(np.float32), bias=np.array([self.bias], dtype=np.float32)
        )

    def logits(self, E: np.ndarray) -> np.ndarray:
        """``(n,)`` float32 logits of ``(n, d)`` embeddings."""
        q = np.asarray(E, dtype=np.float32)
        if q.ndim != 2 or q.shape[1] != self.weights.shape[0]:
            raise ValueError(f"embeddings must be (n, {self.weights.shape[0]})")
        return (q @ self.weights + np.float32(self.bias)).astype(np.float32)


def fusion_features(p_ml: Sequence[float], sims: np.ndarray) -> np.ndarray:
    """``(n, 3)``: [logit(p), attack similarity, benign similarity]."""
    p = np.clip(np.asarray(p_ml, dtype=np.float64), _EPS, 1.0 - _EPS)
    logit = np.log(p / (1.0 - p))
    s = np.asarray(sims, dtype=np.float32).reshape(len(p), 2)
    return np.column_stack([logit.astype(np.float32), s]).astype(np.float32)


def fuse(features: np.ndarray, weights: Sequence[float], bias: float) -> list[float]:
    """sigmoid(features @ weights + bias) as Python floats."""
    z = np.asarray(features, dtype=np.float64) @ np.asarray(weights, dtype=np.float64) + float(bias)
    return [float(v) for v in 1.0 / (1.0 + np.exp(-z))]


def override(
    p_ml: Sequence[float],
    sims: np.ndarray,
    veto_margin: float | None,
    veto_cap: float,
    boost_margin: float | None,
    boost_floor: float,
) -> list[float]:
    """Model A's probability, changed only in two zones of the margin ``m = s_attack - s_benign``.

    ``m <= veto_margin`` caps the probability at ``veto_cap``; otherwise ``m >= boost_margin`` raises it to at
    least ``boost_floor``. A margin of None disables its zone. The veto wins if both zones would apply.
    """
    p = np.asarray(p_ml, dtype=np.float64)
    s = np.asarray(sims, dtype=np.float64).reshape(len(p), 2)
    m = s[:, 0] - s[:, 1]
    out: list[float] = []
    for pi, mi in zip(p, m):
        v = float(pi)
        if veto_margin is not None and mi <= veto_margin:
            v = min(v, float(veto_cap))
        elif boost_margin is not None and mi >= boost_margin:
            v = max(v, float(boost_floor))
        out.append(v)
    return out


def two_signal_override(
    p_ml: Sequence[float],
    z: Sequence[float],
    n: Sequence[float],
    veto_a: float | None,
    veto_b: float | None,
    boost_a: float | None,
    boost_b: float | None,
    veto_cap: float,
    boost_floor: float,
) -> list[float]:
    """Model A's probability, changed only where two signals agree (candidate L).

    Veto: ``z <= veto_a`` and ``n <= veto_b`` caps the probability at ``veto_cap``. Otherwise boost: ``z >= boost_a``
    and ``n >= boost_b`` raises it to at least ``boost_floor``. A zone whose pair is None is disabled (both of a pair
    are None or neither is). ``n`` may be NaN where it was not computed; NaN satisfies no condition. The veto wins if
    both zones would apply.
    """
    if (veto_a is None) != (veto_b is None) or (boost_a is None) != (boost_b is None):
        raise ValueError("a zone's two thresholds must both be set or both be None")
    p = np.asarray(p_ml, dtype=np.float64).reshape(-1)
    zz = np.asarray(z, dtype=np.float64).reshape(-1)
    nn = np.asarray(n, dtype=np.float64).reshape(-1)
    if not (len(p) == len(zz) == len(nn)):
        raise ValueError("p_ml, z and n must have the same length")
    out: list[float] = []
    for pi, zi, ni in zip(p, zz, nn):
        v = float(pi)
        if veto_a is not None and zi <= veto_a and ni <= veto_b:
            v = min(v, float(veto_cap))
        elif boost_a is not None and zi >= boost_a and ni >= boost_b:
            v = max(v, float(boost_floor))
        out.append(v)
    return out


def region_override(
    p_ml: Sequence[float],
    z_veto: Sequence[float],
    z_boost: Sequence[float],
    n: Sequence[float],
    veto_a: float | None,
    boost_a: float | None,
    boost_pre: float | None,
    boost_n: float | None,
    veto_cap: float,
    boost_floor: float,
) -> list[float]:
    """Model A's probability, changed by one probe per side of its 0.5 decision (candidate M).

    Flagged side (``p >= 0.5``): ``z_veto <= veto_a`` caps the probability at ``veto_cap``. Cleared side
    (``p < 0.5``): ``z_boost >= boost_a``, or ``z_boost >= boost_pre`` and ``n >= boost_n``, raises it to at least
    ``boost_floor``. A threshold of None disables its route (``boost_pre`` and ``boost_n`` are both None or neither
    is). ``n`` may be NaN where it was not computed; NaN satisfies no condition.
    """
    if (boost_pre is None) != (boost_n is None):
        raise ValueError("boost_pre and boost_n must both be set or both be None")
    p = np.asarray(p_ml, dtype=np.float64).reshape(-1)
    zv = np.asarray(z_veto, dtype=np.float64).reshape(-1)
    zb = np.asarray(z_boost, dtype=np.float64).reshape(-1)
    nn = np.asarray(n, dtype=np.float64).reshape(-1)
    if not (len(p) == len(zv) == len(zb) == len(nn)):
        raise ValueError("p_ml, z_veto, z_boost and n must have the same length")
    out: list[float] = []
    for pi, vi, bi, ni in zip(p, zv, zb, nn):
        v = float(pi)
        if pi >= 0.5:
            if veto_a is not None and vi <= veto_a:
                v = min(v, float(veto_cap))
        elif (boost_a is not None and bi >= boost_a) or (boost_pre is not None and bi >= boost_pre and ni >= boost_n):
            v = max(v, float(boost_floor))
        out.append(v)
    return out


def cascade_override(
    p_ml: Sequence[float],
    p_guard: Sequence[float],
    p_g: Sequence[float],
    p_f: Sequence[float],
    z_boost: Sequence[float],
    n: Sequence[float],
    *,
    veto_g_strict: float,
    veto_f_strict: float,
    veto_guard: float,
    veto_g: float,
    boost_guard: float,
    boost_g: float,
    boost_f: float,
    boost_a: float | None,
    boost_pre: float | None,
    boost_n: float | None,
    veto_cap: float,
    boost_floor: float,
) -> list[float]:
    """Candidate N cascade: base probability refined on the flagged side by docs/framing/guard agreement
    and on the cleared side by a high-precision guard gate confirmed by classifiers or probe/NLI.

    Uncomputed auxiliary signals may be NaN; NaN comparisons evaluate to False.
    """
    if (boost_pre is None) != (boost_n is None):
        raise ValueError("boost_pre and boost_n must both be set or both be None")
    arrays = [np.asarray(x, dtype=np.float64).reshape(-1) for x in (p_ml, p_guard, p_g, p_f, z_boost, n)]
    n_items = len(arrays[0])
    if any(len(a) != n_items for a in arrays):
        raise ValueError("all cascade signal sequences must have the same length")
    out: list[float] = []
    for pi, pgd, pgi, pfi, bi, ni in zip(*arrays):
        v = float(pi)
        if pi >= 0.5:
            dual_veto = pgi < veto_g_strict and pfi < veto_f_strict
            guard_veto = pgd < veto_guard and pgi < veto_g
            if dual_veto or guard_veto:
                v = min(v, float(veto_cap))
        elif pgd >= boost_guard:
            cls_boost = pgi >= boost_g and pfi >= boost_f
            probe_boost = boost_a is not None and bi >= boost_a
            nli_boost = boost_pre is not None and bi >= boost_pre and ni >= boost_n
            if cls_boost or probe_boost or nli_boost:
                v = max(v, float(boost_floor))
        out.append(v)
    return out
