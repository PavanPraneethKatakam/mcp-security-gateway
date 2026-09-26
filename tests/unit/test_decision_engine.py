import math

import pytest

from app.config import Policy
from app.gateway.decision_engine import decide
from app.mcp.schemas import Decision

T = {"log": 0.30, "approval": 0.70, "block": 0.90}


@pytest.mark.parametrize("score,expected", [
    (0.0, Decision.ALLOW), (0.2999, Decision.ALLOW), (0.30, Decision.ALLOW_AND_LOG),
    (0.6999, Decision.ALLOW_AND_LOG), (0.70, Decision.HUMAN_APPROVAL_REQUIRED),
    (0.8999, Decision.HUMAN_APPROVAL_REQUIRED), (0.90, Decision.BLOCK), (1.0, Decision.BLOCK),
    (0.29999999999, Decision.ALLOW_AND_LOG),   # rounded to 4 dp before comparison (documented)
])
def test_boundaries(score, expected):
    assert decide(score, T) == expected


@pytest.mark.parametrize("bad", [math.nan, -0.1, 1.01])
def test_invalid_scores_fail_closed(bad):
    assert decide(bad, T) == Decision.BLOCK


def test_policy_rejects_inconsistent_thresholds(policy):
    data = policy.model_dump()
    data["thresholds"] = {"log": 0.8, "approval": 0.7, "block": 0.9}
    with pytest.raises(ValueError):
        Policy(**data).validate_policy()


def test_policy_rejects_bad_weights(policy):
    data = policy.model_dump()
    data["weights"] = {**data["weights"], "tool_risk": -1.0}
    with pytest.raises(ValueError):
        Policy(**data).validate_policy()
