from app.config import Policy
from app.security.tool_risk import ToolRiskAnalyzer
from tests.conftest import analyze, make_request


async def test_registry_values_are_used(gateway, policy):
    for tool, spec in policy.tools.items():
        scores, _ = await analyze(gateway, make_request(tool, agent_id="admin-agent"))
        assert scores["tool_risk"].score == spec.base_risk


def test_registry_ordering_matches_threat_model(policy):
    r = {t: s.base_risk for t, s in policy.tools.items()}
    assert r["read_file"] <= r["search_files"] < r["database_query"] < r["database_update"] < r["shell_command"]
    assert r["http_request"] < r["send_email"]


async def test_unknown_tool_fails_closed(gateway):
    scores, _ = await analyze(gateway, make_request("format_disk"))
    assert scores["tool_risk"].score == 1.0
    assert "unknown" in scores["tool_risk"].reasons[0]


def test_risk_is_configurable(policy, tmp_path):
    raw = policy.model_copy(deep=True)
    raw.tools["read_file"].base_risk = 0.8
    from app.security.base import AnalysisContext, SessionState
    from tests.conftest import make_request as mk

    ctx = AnalysisContext(request=mk("read_file"), policy=raw, tool_spec=raw.tools["read_file"],
                          manifest=raw.agents["research-agent"], session=SessionState())
    assert ToolRiskAnalyzer().analyze(ctx).score == 0.8
    assert isinstance(raw, Policy)
