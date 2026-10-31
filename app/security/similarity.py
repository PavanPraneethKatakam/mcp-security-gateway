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
