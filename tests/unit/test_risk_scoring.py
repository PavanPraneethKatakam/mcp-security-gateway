import pytest

from app.gateway.risk_scorer import score_risk
from app.mcp.schemas import DIMENSIONS, Decision, DimensionScore


def dims(**values):
    return {d: DimensionScore(name=d, score=values.get(d, 0.0), reasons=[f"{d} reason"],
                              details={"violation": None} if d == "permission_scope" else {})
            for d in DIMENSIONS}


def test_formula_is_transparent(policy):
    s = dims(tool_risk=0.5, data_sensitivity=0.2, external_risk=0.4)
    e = score_risk(s, policy)
    w = policy.weights
    weighted = (w["tool_risk"] * 0.5 + w["data_sensitivity"] * 0.2 + w["external_risk"] * 0.4) / sum(w.values())
    expected = (1 - policy.peak_blend) * weighted + policy.peak_blend * 0.5
    assert e.final_score == pytest.approx(round(expected, 4))
    assert e.weighted_score == pytest.approx(round(weighted, 4))
    assert e.peak_score == 0.5
    assert sum(e.contributions.values()) == pytest.approx(weighted, abs=1e-3)
    assert e.reasons[0].startswith("Composite")


def test_top_dimensions_identify_contributors(policy):
    e = score_risk(dims(prompt_injection=0.8, tool_risk=0.1), policy)
    assert e.top_dimensions[0] == "prompt_injection"
    assert any("Prompt injection" in r for r in e.reasons)


def test_all_zero_is_allow(policy):
    e = score_risk(dims(), policy)
    assert e.final_score == 0.0 and e.decision == Decision.ALLOW


def test_override_floor_raises_score(policy):
    s = dims(permission_scope=1.0)
    s["permission_scope"].details = {"violation": "tool_not_in_manifest"}
    e = score_risk(s, policy)
    assert "permission_violation" in e.overrides and e.decision == Decision.BLOCK


def test_weights_are_configurable(policy):
    s = dims(external_risk=0.6)
    base = score_risk(s, policy).final_score
    heavier = policy.model_copy(deep=True)
    heavier.weights = {**policy.weights, "external_risk": 2.0}
    assert score_risk(s, heavier).final_score > base


def test_missing_dimension_raises(policy):
    s = dims()
    s.pop("tool_risk")
    with pytest.raises(ValueError):
        score_risk(s, policy)
