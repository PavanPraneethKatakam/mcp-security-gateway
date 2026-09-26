"""Unit tests for the behavioural anomaly detector (heuristic / fallback paths)."""

from __future__ import annotations

import pytest

from app.security.anomaly_detector import (
    AnomalyDetector,
    BehavioralAnomalyAnalyzer,
    FeatureExtractor,
    HeuristicAnomalyScorer,
    sequence_to_history,
    windows_from_sequence,
)
from app.security.base import AnalysisContext, SessionState
from tests.conftest import ANOMALY_MODEL_PRESENT, make_request

SLOW_DT = 5.0


def _history(agent_id, tools, policy, dt=SLOW_DT):
    return sequence_to_history(
        agent_id, [{"tool": tool, "dt_seconds": dt} for tool in tools], policy
    )


def _context(policy, tool, agent_id, history):
    return AnalysisContext(
        request=make_request(tool, {}, agent_id=agent_id),
        policy=policy,
        tool_spec=policy.tools.get(tool),
        manifest=policy.agents.get(agent_id),
        session=SessionState(history=history),
        prior={},
    )


def test_normal_read_search_sequence_scores_lower_than_exfiltration_chain(policy):
    scorer = HeuristicAnomalyScorer(policy)
    normal = _history("data-agent", ["read_file", "search_files", "read_file"], policy)
    attack = _history(
        "data-agent", ["read_file", "export_data", "http_request", "send_email"], policy
    )

    normal_score, _ = scorer.score("data-agent", normal)
    attack_score, details = scorer.score("data-agent", attack)

    assert normal_score < attack_score
    assert attack_score > 0.4
    assert 0.0 <= normal_score <= 1.0
    assert 0.0 <= attack_score <= 1.0
    assert details["method"] == "heuristic"


def test_feature_vector_has_fixed_length(policy):
    extractor = FeatureExtractor(policy, window=10)
    names = extractor.feature_names()
    assert len(names) > 0

    one = _history("research-agent", ["read_file"], policy)
    many = _history("research-agent", ["read_file", "search_files", "http_request"], policy)

    assert len(extractor.transform("research-agent", one)) == len(names)
    assert len(extractor.transform("research-agent", many)) == len(names)

    empty = extractor.transform("research-agent", [])
    assert len(empty) == len(names)
    assert not empty.any()


def test_windows_from_sequence_returns_prefixes(policy):
    history = _history("research-agent", ["read_file", "search_files", "read_file"], policy)
    windows = windows_from_sequence(history, window=2)
    assert [len(w) for w in windows] == [1, 2, 2]
    assert windows[-1][-1].tool == "read_file"
    assert windows[0][0].tool == "read_file"


def test_heuristic_fallback_when_model_file_missing(policy, tmp_path):
    detector = AnomalyDetector(
        mode="ml", model_path=tmp_path / "missing.joblib", policy=policy
    )
    history = _history("data-agent", ["read_file", "search_files"], policy)
    score, method, details = detector.score("data-agent", history)
    assert method == "fallback"
    assert details["method"] == "fallback"
    assert 0.0 <= score <= 1.0
    assert detector.info()["model_loaded"] is False


def test_heuristic_fallback_when_model_file_corrupt(policy, tmp_path):
    path = tmp_path / "anomaly.joblib"
    path.write_bytes(b"not a real joblib payload")
    detector = AnomalyDetector(mode="ml", model_path=path, policy=policy)
    history = _history("data-agent", ["read_file"], policy)
    score, method, _ = detector.score("data-agent", history)
    assert method == "fallback"
    assert 0.0 <= score <= 1.0
    info = detector.info()
    assert info["model_loaded"] is False
    assert info["load_error"] is not None


def test_rules_mode_uses_heuristic_method(policy, tmp_path):
    detector = AnomalyDetector(mode="rules", model_path=tmp_path / "unused.joblib", policy=policy)
    history = _history("research-agent", ["read_file"], policy)
    score, method, details = detector.score("research-agent", history)
    assert method == "heuristic"
    assert details["method"] == "heuristic"
    assert 0.0 <= score <= 1.0


def test_analyzer_flags_violating_session_above_normal(policy, tmp_path):
    detector = AnomalyDetector(mode="rules", model_path=tmp_path / "unused.joblib", policy=policy)
    analyzer = BehavioralAnomalyAnalyzer(detector)

    normal_ctx = _context(
        policy, "read_file", "data-agent",
        _history("data-agent", ["read_file", "search_files"], policy),
    )
    attack_ctx = _context(
        policy, "http_request", "data-agent",
        _history("data-agent", ["read_file", "export_data"], policy),
    )

    normal = analyzer.analyze(normal_ctx)
    attack = analyzer.analyze(attack_ctx)

    assert normal.name == "behavioral_anomaly"
    assert normal.method == "heuristic"
    assert 0.0 <= normal.score <= 1.0
    assert 0.0 <= attack.score <= 1.0
    assert attack.score > normal.score


@pytest.mark.parametrize("max_features", [1.0, 0.6])
def test_fast_isolation_forest_is_exactly_sklearn(max_features):
    """The vectorised scorer must return bit-identical scores to sklearn (both feature paths)."""
    import numpy as np
    from sklearn.ensemble import IsolationForest

    from app.security.anomaly_detector import FastIsolationForest

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 12))
    forest = IsolationForest(n_estimators=64, max_features=max_features, random_state=0).fit(X)
    fast = FastIsolationForest(forest)
    probe = np.vstack([rng.normal(size=(300, 12)), rng.normal(5, 1, size=(20, 12)), X[:5]])
    assert np.array_equal(fast.score_samples(probe), forest.score_samples(probe))
    # Non-finite input defers to sklearn rather than guessing.
    bad = probe[:3].copy()
    bad[0, 0] = np.nan
    assert np.allclose(fast.score_samples(bad), forest.score_samples(bad), equal_nan=True)


@pytest.mark.skipif(not ANOMALY_MODEL_PRESENT, reason="Isolation Forest not trained")
def test_shipped_model_fast_scoring_matches_sklearn(policy):
    import numpy as np

    from app.config import get_settings
    from app.security.anomaly_detector import AnomalyModel

    model = AnomalyModel.load(get_settings().anomaly_model_file, policy)
    assert model._fast is not None
    X = np.random.default_rng(1).uniform(0, 1, size=(200, len(model.extractor.feature_names())))
    assert np.array_equal(model.score_samples(X), model.iforest.score_samples(X))
