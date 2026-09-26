from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from app.config import Policy, get_policy, get_settings
from app.mcp.schemas import DimensionScore, HistoryEntry
from app.security.base import Analyzer, AnalysisContext, clamp

logger = logging.getLogger(__name__)

ROLES = ("research", "data", "admin", "unknown")


class FeatureExtractor:
    """Feature extraction for behavioural anomaly detection."""

    def __init__(self, policy: Policy, window: int) -> None:
        self.policy = policy
        self.window = window
        # sorted categories from policy, always including "unknown"
        self.categories = sorted({spec.category for spec in policy.tools.values()} | {"unknown"})
        self.transitions: dict[str, set[tuple[str, str]]] = {}
        # Session-boundary pairs: (last tool of a normal workflow, first tool of a normal workflow) per
        # role. A real session can run several legitimate workflows back to back; the training data has
        # one workflow per sequence, so without these pairs every workflow boundary looked "novel".
        self.boundary_transitions: dict[str, set[tuple[str, str]]] = {}
        self.tool_freq: dict[str, dict[str, float]] = {}
        self.fitted = False

    def _role_for(self, agent_id: str | None) -> str:
        if agent_id and agent_id in self.policy.agents:
            return self.policy.agents[agent_id].role
        return "unknown"

    def fit(self, sequences: list[tuple[str | None, list[HistoryEntry]]]) -> None:
        """Learn per-role transitions and tool frequencies from normal sequences."""
        role_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.transitions = {}
        firsts: dict[str, set[str]] = defaultdict(set)
        lasts: dict[str, set[str]] = defaultdict(set)
        for agent_id, history in sequences:
            role = self._role_for(agent_id)
            trans_set = self.transitions.setdefault(role, set())
            for prev, cur in zip(history, history[1:]):
                trans_set.add((prev.tool, cur.tool))
            if history:
                firsts[role].add(history[0].tool)
                lasts[role].add(history[-1].tool)
            for entry in history:
                role_counts[role][entry.tool] += 1
        self.boundary_transitions = {role: {(a, b) for a in lasts[role] for b in firsts[role]} for role in firsts}
        self.tool_freq = {}
        for role, counts in role_counts.items():
            total = sum(counts.values())
            if total > 0:
                self.tool_freq[role] = {tool: count / total for tool, count in counts.items()}
            else:
                self.tool_freq[role] = {}
        self.fitted = True

    def feature_names(self) -> list[str]:
        """Return the ordered feature names produced by transform."""
        names = [f"cat_frac_{cat}" for cat in self.categories]
        names += [
            "external_frac",
            "sensitive_frac",
            "violation_frac",
            "novel_transition_frac",
            "current_tool_rarity",
            "mean_log_dt",
            "min_log_dt",
            "burst_frac",
            "length_frac",
            "unique_tool_frac",
            "max_repeat_frac",
            "mean_base_risk",
            "max_base_risk",
            "current_base_risk",
        ]
        names += [f"role_{r}" for r in ROLES]
        return names

    def transform(self, agent_id: str | None, window: list[HistoryEntry]) -> np.ndarray:
        """Convert a window of history entries into a float64 feature vector."""
        features: list[float] = []
        if not window:
            return np.zeros(len(self.feature_names()), dtype=np.float64)
        if len(window) > self.window:
            window = window[-self.window :]
        n = len(window)

        # category fractions
        cat_counts: dict[str, int] = {cat: 0 for cat in self.categories}
        for entry in window:
            cat = entry.category if entry.category in self.categories else "unknown"
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        for cat in self.categories:
            features.append(cat_counts.get(cat, 0) / n)

        features.append(sum(1 for e in window if e.external) / n)
        features.append(sum(1 for e in window if e.sensitive) / n)
        features.append(sum(1 for e in window if e.permission_violation) / n)

        # novel transition fraction
        role = self._role_for(agent_id)
        manifest = self.policy.agents.get(agent_id) if agent_id else None
        allowed = set(manifest.allowed_tools) if manifest else set()
        if n >= 2:
            if self.fitted:
                trans_set = self.transitions.get(role, set()) | self.boundary_transitions.get(role, set())
                novel = sum(
                    1 for prev, cur in zip(window, window[1:]) if (prev.tool, cur.tool) not in trans_set
                )
            else:
                novel = sum(
                    1 for prev, cur in zip(window, window[1:]) if prev.tool not in allowed or cur.tool not in allowed
                )
            features.append(novel / (n - 1))
        else:
            features.append(0.0)

        # current tool rarity
        current_tool = window[-1].tool
        if not self.fitted:
            if manifest is None:
                features.append(1.0)
            else:
                features.append(0.0 if current_tool in allowed else 1.0)
        else:
            freq = self.tool_freq.get(role, {})
            max_freq = max(freq.values()) if freq else 0.0
            if max_freq > 0.0:
                p = freq.get(current_tool, 0.0)
                features.append(1.0 - p / max_freq)
            else:
                features.append(1.0)

        # inter-call timing
        if n >= 2:
            dts = [max(0.0, window[i].timestamp - window[i - 1].timestamp) for i in range(1, n)]
            log_dts = [np.log1p(dt) for dt in dts]
            features.append(float(np.mean(log_dts)))
            features.append(float(np.min(log_dts)))
            features.append(sum(1 for dt in dts if dt < 0.25) / len(dts))
        else:
            features.extend([0.0, 0.0, 0.0])

        features.append(n / self.window if self.window > 0 else 0.0)
        features.append(len({e.tool for e in window}) / n if n else 0.0)

        # longest run of the same tool
        max_run = 1
        run = 1
        for i in range(1, n):
            if window[i].tool == window[i - 1].tool:
                run += 1
            else:
                run = 1
            if run > max_run:
                max_run = run
        features.append(max_run / n if n else 0.0)

        # base risk
        risks = []
        for entry in window:
            spec = self.policy.tools.get(entry.tool)
            risks.append(spec.base_risk if spec else self.policy.unknown_tool_risk)
        features.append(float(np.mean(risks)) if risks else 0.0)
        features.append(float(np.max(risks)) if risks else 0.0)
        current_spec = self.policy.tools.get(current_tool)
        features.append(current_spec.base_risk if current_spec else self.policy.unknown_tool_risk)

        # role one-hot
        features.extend([1.0 if role == r else 0.0 for r in ROLES])

        return np.asarray(features, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Serialise learned state (sets become sorted lists)."""
        return {
            "categories": list(self.categories),
            "window": self.window,
            "fitted": self.fitted,
            "transitions": {
                role: sorted([list(pair) for pair in trans])
                for role, trans in self.transitions.items()
            },
            "tool_freq": {role: dict(freq) for role, freq in self.tool_freq.items()},
            "boundary_transitions": {
                role: sorted([list(pair) for pair in trans])
                for role, trans in self.boundary_transitions.items()
            },
        }

    @classmethod
    def from_dict(cls, policy: Policy, window: int, data: dict[str, Any]) -> "FeatureExtractor":
        """Reconstruct from a serialised dictionary."""
        obj = cls(policy, window)
        obj.categories = sorted(set(data.get("categories", obj.categories)) | {"unknown"})
        obj.fitted = bool(data.get("fitted", False))
        obj.transitions = {
            role: {tuple(pair) for pair in pairs}
            for role, pairs in data.get("transitions", {}).items()
        }
        obj.tool_freq = {role: dict(freq) for role, freq in data.get("tool_freq", {}).items()}
        # Absent in models trained before the session-boundary fix: those keep their original behaviour.
        obj.boundary_transitions = {
            role: {tuple(pair) for pair in pairs}
            for role, pairs in data.get("boundary_transitions", {}).items()
        }
        return obj


def windows_from_sequence(seq: list[HistoryEntry], window: int) -> list[list[HistoryEntry]]:
    """Return every prefix window ending at each position (minimum length 1)."""
    windows: list[list[HistoryEntry]] = []
    for i in range(len(seq)):
        start = max(0, i + 1 - window)
        windows.append(seq[start : i + 1])
    return windows


def sequence_to_history(
    agent_id: str | None,
    calls: list[dict],
    policy: Policy,
    start: float = 1_700_000_000.0,
) -> list[HistoryEntry]:
    """Convert generated dataset calls into HistoryEntry objects."""
    history: list[HistoryEntry] = []
    timestamp = start
    manifest = policy.agents.get(agent_id) if agent_id else None
    allowed = set(manifest.allowed_tools) if manifest else set()
    for call in calls:
        tool = call.get("tool", "")
        dt = float(call.get("dt_seconds", 0.0))
        timestamp += dt
        spec = policy.tools.get(tool)
        history.append(
            HistoryEntry(
                tool=tool,
                category=spec.category if spec else "unknown",
                timestamp=timestamp,
                external=spec.external if spec else False,
                sensitive=spec.accesses_sensitive_data if spec else False,
                permission_violation=(
                    agent_id is None
                    or agent_id not in policy.agents
                    or tool not in allowed
                ),
            )
        )
    return history


class FastIsolationForest:
    """Exact, vectorised re-implementation of ``IsolationForest.score_samples`` for small batches.

    sklearn scores a single sample by looping over every tree in Python (~8 ms for 200 trees). Here
    all trees are packed into padded arrays and traversed together, level by level, with the same
    rules sklearn uses: inputs cast to float32, ``x[f] <= threshold`` goes left, leaf depth =
    decision-path length + average path length of the leaf - 1, score = -2^(-mean depth / c(n)).
    It is verified equal to sklearn in tests (tests/unit/test_anomaly.py); if the sklearn internals it
    relies on are unavailable, or an input is not finite, it defers to sklearn.
    """

    def __init__(self, iforest: IsolationForest) -> None:
        from sklearn.ensemble._iforest import _average_path_length

        self.iforest = iforest
        trees = iforest.estimators_
        n_trees = len(trees)
        width = max(t.tree_.node_count for t in trees)
        self.left = np.full((n_trees, width), -1, dtype=np.int64)
        self.right = np.full((n_trees, width), -1, dtype=np.int64)
        self.feature = np.zeros((n_trees, width), dtype=np.int64)
        self.threshold = np.zeros((n_trees, width), dtype=np.float64)
        self.leaf_depth = np.zeros((n_trees, width), dtype=np.float64)
        subsample = iforest._max_features != iforest.n_features_in_
        for i, (tree, feats) in enumerate(zip(trees, iforest.estimators_features_)):
            tr, n = tree.tree_, tree.tree_.node_count
            f = np.asarray(tr.feature, dtype=np.int64)
            if subsample:
                f = np.where(f >= 0, np.asarray(feats, dtype=np.int64)[np.maximum(f, 0)], 0)
            self.left[i, :n] = tr.children_left
            self.right[i, :n] = tr.children_right
            self.feature[i, :n] = np.maximum(f, 0)
            self.threshold[i, :n] = tr.threshold
            self.leaf_depth[i, :n] = (np.asarray(iforest._decision_path_lengths[i], dtype=np.float64)
                                      + np.asarray(iforest._average_path_length_per_tree[i], dtype=np.float64) - 1.0)
        self.max_depth = max(t.tree_.max_depth for t in trees)
        self.denominator = n_trees * float(_average_path_length([iforest._max_samples])[0])
        self._rows = np.arange(n_trees)[:, None]

    @classmethod
    def try_build(cls, iforest: IsolationForest) -> "FastIsolationForest | None":
        try:
            return cls(iforest)
        except Exception as exc:  # noqa: BLE001 — sklearn internals changed: use sklearn itself
            logger.info("fast isolation forest unavailable (%s); using sklearn scoring", exc)
            return None

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or not np.isfinite(X).all():
            return self.iforest.score_samples(X)
        X = X.astype(np.float64)
        n = X.shape[0]
        cols = np.arange(n)[None, :]
        node = np.zeros((self.left.shape[0], n), dtype=np.int64)
        for _ in range(self.max_depth):
            left = self.left[self._rows, node]
            go_left = X[cols, self.feature[self._rows, node]] <= self.threshold[self._rows, node]
            node = np.where(left == -1, node, np.where(go_left, left, self.right[self._rows, node]))
        depths = self.leaf_depth[self._rows, node].sum(axis=0)
        if self.denominator == 0:
            return -np.ones(n)
        return -(2.0 ** (-depths / self.denominator))


class AnomalyModel:
    """IsolationForest anomaly model with feature extractor and normalisation constants.

    Scoring combines two signals and reports the larger:

    * **Isolation Forest** — raw ``-score_samples`` normalised so the training median maps to 0
      and the training 99.9th percentile (``p_ref``) maps to 0.5.
    * **Support check** — distance of each feature outside the [min, max] range seen in the
      normal training windows. Isolation Forest cannot split on features that were constant
      during training (e.g. permission violations or bursts, which never occur in normal data),
      so a value outside the training support would otherwise be invisible to it. Any
      out-of-support window scores at least 0.5, rising with the total excess.
    """

    def __init__(
        self,
        extractor: FeatureExtractor,
        iforest: IsolationForest,
        p50: float,
        p99: float,
        metadata: dict[str, Any] | None = None,
        p_ref: float | None = None,
        feature_min: np.ndarray | None = None,
        feature_max: np.ndarray | None = None,
    ) -> None:
        self.extractor = extractor
        self.iforest = iforest
        self.p50 = p50
        self.p99 = p99
        self.p_ref = p_ref if p_ref is not None else p99
        self.metadata = metadata or {}
        self.feature_min = feature_min
        self.feature_max = feature_max
        self._fast = FastIsolationForest.try_build(iforest)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        return self._fast.score_samples(X) if self._fast is not None else self.iforest.score_samples(X)

    def _support_excess(self, X: np.ndarray) -> dict[str, float]:
        """Per-feature distance outside the training range (empty when inside, or no range stored)."""
        if self.feature_min is None or self.feature_max is None:
            return {}
        excess = np.maximum(self.feature_min - X, 0.0) + np.maximum(X - self.feature_max, 0.0)
        return {name: round(float(e), 4)
                for name, e in zip(self.extractor.feature_names(), excess) if e > 1e-9}

    def score_window(self, agent_id: str | None, window: list[HistoryEntry]) -> tuple[float, dict]:
        """Return normalised anomaly score and details."""
        X = self.extractor.transform(agent_id, window)
        raw = float(-self.score_samples(X.reshape(1, -1))[0])
        iforest_score = clamp((raw - self.p50) / max(2.0 * (self.p_ref - self.p50), 1e-6))
        out_of_support = self._support_excess(X)
        support_score = clamp(0.5 + 0.5 * sum(out_of_support.values())) if out_of_support else 0.0
        features = {
            name: round(float(val), 4)
            for name, val in zip(self.extractor.feature_names(), X)
        }
        details = {"raw": raw, "features": features, "p50": self.p50, "p_ref": self.p_ref,
                   "iforest_score": round(iforest_score, 4), "support_score": round(support_score, 4),
                   "out_of_support": out_of_support}
        return max(iforest_score, support_score), details

    def score_batch(self, items: list[tuple[str | None, list[HistoryEntry]]]) -> list[float]:
        """Vectorised ``score_window`` (scores only) for offline evaluation."""
        if not items:
            return []
        X = np.vstack([self.extractor.transform(agent_id, window) for agent_id, window in items])
        raw = -self.score_samples(X)
        iforest_scores = np.clip((raw - self.p50) / max(2.0 * (self.p_ref - self.p50), 1e-6), 0.0, 1.0)
        if self.feature_min is None or self.feature_max is None:
            return [float(v) for v in iforest_scores]
        excess = (np.maximum(self.feature_min - X, 0.0) + np.maximum(X - self.feature_max, 0.0)).sum(axis=1)
        support = np.where(excess > 1e-9, np.clip(0.5 + 0.5 * excess, 0.0, 1.0), 0.0)
        return [float(v) for v in np.maximum(iforest_scores, support)]

    def save(self, path: Path) -> None:
        """Persist model and feature extractor with joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "iforest": self.iforest,
            "extractor": self.extractor.to_dict(),
            "p50": self.p50,
            "p99": self.p99,
            "p_ref": self.p_ref,
            "metadata": self.metadata,
            "feature_min": self.feature_min,
            "feature_max": self.feature_max,
        }
        joblib.dump(data, path)

    @classmethod
    def load(cls, path: Path, policy: Policy) -> "AnomalyModel":
        """Load a persisted model, raising on corrupt files."""
        data = joblib.load(path)
        if not isinstance(data, dict) or "iforest" not in data or "extractor" not in data:
            raise ValueError("corrupt anomaly model file")
        extractor_data = data["extractor"]
        window = int(extractor_data.get("window", 10))
        extractor = FeatureExtractor.from_dict(policy, window, extractor_data)
        return cls(
            extractor=extractor,
            iforest=data["iforest"],
            p50=float(data.get("p50", 0.0)),
            p99=float(data.get("p99", 1.0)),
            metadata=data.get("metadata", {}),
            p_ref=data.get("p_ref"),
            feature_min=data.get("feature_min"),
            feature_max=data.get("feature_max"),
        )


def train_anomaly_model(
    sequences: list[dict],
    policy: Policy,
    output_path: Path,
    window: int = 10,
    seed: int = 42,
    n_estimators: int = 200,
) -> dict:
    """Train IsolationForest on normal sequences and save the model."""
    start_time = time.time()
    agent_ids = [rec.get("agent_id") for rec in sequences]
    histories = [
        sequence_to_history(rec.get("agent_id"), rec.get("calls", []), policy)
        for rec in sequences
    ]

    extractor = FeatureExtractor(policy, window)
    extractor.fit(list(zip(agent_ids, histories)))

    X_list = []
    for agent_id, hist in zip(agent_ids, histories):
        for win in windows_from_sequence(hist, window):
            X_list.append(extractor.transform(agent_id, win))
    if not X_list:
        raise ValueError("no training windows: provide at least one normal sequence")
    X = np.vstack(X_list)

    iforest = IsolationForest(
        n_estimators=n_estimators,
        contamination="auto",
        random_state=seed,
        n_jobs=1,
    )
    iforest.fit(X)

    raw = -iforest.score_samples(X)
    p50 = float(np.percentile(raw, 50))
    p99 = float(np.percentile(raw, 99))
    p_ref = float(np.percentile(raw, 99.9))

    model = AnomalyModel(
        extractor=extractor,
        iforest=iforest,
        p50=p50,
        p99=p99,
        metadata={"trained_at": time.time()},
        p_ref=p_ref,
        feature_min=X.min(axis=0),
        feature_max=X.max(axis=0),
    )
    model.save(output_path)

    training_seconds = time.time() - start_time
    metadata = {
        "trained_at": time.time(),
        "n_sequences": len(sequences),
        "n_windows": len(X_list),
        "n_features": len(extractor.feature_names()),
        "feature_names": extractor.feature_names(),
        "window": window,
        "seed": seed,
        "p50": p50,
        "p99": p99,
        "p_ref": p_ref,
        "out_of_support_features": [n for n, lo, hi in zip(extractor.feature_names(), X.min(axis=0), X.max(axis=0)) if lo == hi],
        "training_seconds": training_seconds,
    }
    return metadata


class HeuristicAnomalyScorer:
    """Rule-based fallback that does not require training."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy
        window = int(policy.session.get("history_window", 10))
        self.extractor = FeatureExtractor(policy, window)

    def score(self, agent_id: str | None, window: list[HistoryEntry]) -> tuple[float, dict]:
        """Compute a heuristic anomaly score using extracted features."""
        features = self.extractor.transform(agent_id, window)
        names = self.extractor.feature_names()
        f = dict(zip(names, features))

        manifest = self.policy.agents.get(agent_id) if agent_id else None
        external_penalty = f["external_frac"] if (manifest and not manifest.external_communication) else 0.0

        score = clamp(
            0.35 * f["novel_transition_frac"]
            + 0.25 * f["violation_frac"]
            + 0.20 * external_penalty
            + 0.15 * f["burst_frac"]
            + 0.20 * f["current_tool_rarity"]
            + 0.10 * max(0.0, f["sensitive_frac"] - 0.5) * 2
        )
        details = {
            "features": {name: round(float(val), 4) for name, val in zip(names, features)},
            "method": "heuristic",
        }
        return score, details


class AnomalyDetector:
    """Lazily loads the ML model and falls back to heuristics when needed."""

    def __init__(self, mode: str, model_path: Path, policy: Policy) -> None:
        self.mode = mode
        self.model_path = model_path
        self.policy = policy
        self._model: AnomalyModel | None = None
        self._load_error: str | None = None
        self._lock = threading.Lock()
        self._heuristic = HeuristicAnomalyScorer(policy)

    def _ensure_model(self) -> None:
        if self.mode != "ml" or self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                if not self.model_path.exists():
                    raise FileNotFoundError(f"model file not found: {self.model_path}")
                self._model = AnomalyModel.load(self.model_path, self.policy)
                self._load_error = None
                logger.info("Loaded anomaly model from %s", self.model_path)
            except Exception as exc:  # noqa: BLE001
                self._load_error = str(exc)
                logger.warning("Failed to load anomaly model from %s: %s", self.model_path, exc)

    def score(self, agent_id: str | None, window: list[HistoryEntry]) -> tuple[float, str, dict]:
        """Return (score, method, details)."""
        if self.mode == "ml":
            self._ensure_model()
            if self._model is not None:
                score, details = self._model.score_window(agent_id, window)
                details["method"] = "ml"
                return score, "ml", details
            score, details = self._heuristic.score(agent_id, window)
            details["method"] = "fallback"
            return score, "fallback", details

        score, details = self._heuristic.score(agent_id, window)
        details["method"] = "heuristic"
        return score, "heuristic", details

    def info(self) -> dict[str, Any]:
        """Return detector status information."""
        return {
            "mode": self.mode,
            "model_path": str(self.model_path),
            "model_loaded": self._model is not None,
            "load_error": self._load_error,
            "heuristic": "available",
        }


@lru_cache(maxsize=1)
def get_anomaly_detector() -> AnomalyDetector:
    """Return a cached detector built from current settings and policy."""
    settings = get_settings()
    policy = get_policy()
    return AnomalyDetector(
        mode=settings.detection_mode,
        model_path=settings.anomaly_model_file,
        policy=policy,
    )


def reset_anomaly_detector() -> None:
    """Clear the cached detector so it is rebuilt on next call."""
    get_anomaly_detector.cache_clear()


class BehavioralAnomalyAnalyzer(Analyzer):
    """Behavioral anomaly analyzer using recent session tool-call patterns."""

    name = "behavioral_anomaly"

    def __init__(self, detector: AnomalyDetector | None = None) -> None:
        self.detector = detector or get_anomaly_detector()

    def warm_up(self) -> None:
        """Load the Isolation Forest eagerly (no-op in rules mode)."""
        self.detector._ensure_model()

    def _get_role(self, agent_id: str | None) -> str:
        if agent_id and agent_id in self.detector.policy.agents:
            return self.detector.policy.agents[agent_id].role
        return "unknown"

    def _build_reasons(
        self,
        agent_id: str | None,
        score: float,
        features: dict[str, float],
    ) -> list[str]:
        """Explain the top contributing features in plain language."""
        role = self._get_role(agent_id)
        candidates: list[tuple[float, str]] = []

        def add(name: str, threshold: float, text: str) -> None:
            val = float(features.get(name, 0.0))
            if val > threshold:
                candidates.append((val, text.format(val=val, role=role)))

        add("novel_transition_frac", 0.2, "{val:.0%} of recent transitions never seen for role '{role}'")
        add("burst_frac", 0.1, "burst of rapid calls")
        add("current_tool_rarity", 0.5, "current tool rarely used by this role")
        add("violation_frac", 0.2, "frequent permission violations")
        add("sensitive_frac", 0.2, "sensitive data access in recent calls")
        add("external_frac", 0.2, "external communication in recent calls")
        add("max_repeat_frac", 0.5, "one tool was repeated many times")

        mean_log_dt = float(features.get("mean_log_dt", 0.0))
        if mean_log_dt < 0.3:
            candidates.append((1.0 - mean_log_dt, "rapid consecutive calls"))

        candidates.sort(key=lambda x: x[0], reverse=True)
        reasons = [text for _, text in candidates[:3]]
        if not reasons and score > 0.5:
            reasons.append(f"behavioural anomaly score {score:.2f} exceeds normal profile")
        return reasons

    def analyze(self, ctx: AnalysisContext) -> DimensionScore:
        """Score the current call in the context of recent session history."""
        start = time.perf_counter()
        req = ctx.request
        spec = ctx.tool_spec
        trusted = req.context.timestamp if get_settings().trust_client_timestamps else None
        timestamp = trusted or time.time()

        sensitive = (
            bool(spec.accesses_sensitive_data if spec else False)
            or bool(
                ctx.prior.get("data_sensitivity")
                and ctx.prior["data_sensitivity"].score >= 0.5
            )
        )
        permission_violation = bool(
            ctx.prior.get("permission_scope")
            and ctx.prior["permission_scope"].score >= 0.9
        )

        current = HistoryEntry(
            tool=req.tool,
            category=spec.category if spec else "unknown",
            timestamp=timestamp,
            external=spec.external if spec else False,
            sensitive=sensitive,
            permission_violation=permission_violation,
        )

        W = int(ctx.policy.session.get("history_window", 10))
        recent = ctx.session.history[-(W - 1) :] if W > 1 else []
        window = recent + [current]

        score, method, details = self.detector.score(req.agent_id, window)

        features = details.get("features", {})
        reasons = self._build_reasons(req.agent_id, score, features)
        unseen = sorted(details.get("out_of_support", {}), key=lambda k: -details["out_of_support"][k])
        if unseen:
            reasons.append("outside the range seen in normal training data: " + ", ".join(unseen[:3]))
        if len(window) == 1 and not any("no session history" in r for r in reasons):
            reasons.append("no session history; limited behavioural context")

        details["current_entry"] = current.model_dump()
        latency_ms = (time.perf_counter() - start) * 1000.0

        return DimensionScore(
            name=self.name,
            score=score,
            reasons=reasons,
            details=details,
            method=method,
            latency_ms=latency_ms,
        )

