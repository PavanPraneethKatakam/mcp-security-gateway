from app.security.permissions import check_permissions


def test_allowed_tool_scores_zero(policy):
    score, _, details = check_permissions(policy.agents["research-agent"], policy.tools["read_file"], "read_file")
    assert score == 0.0 and details["violation"] is None


def test_tool_outside_manifest_is_violation(policy):
    score, reasons, details = check_permissions(policy.agents["research-agent"], policy.tools["shell_command"],
                                                "shell_command")
    assert score == 1.0 and details["violation"] == "tool_not_in_manifest"
    assert "not permitted" in reasons[0]


def test_unknown_agent_and_tool(policy):
    assert check_permissions(None, policy.tools["read_file"], "read_file")[2]["violation"] == "unknown_agent"
    assert check_permissions(policy.agents["admin-agent"], None, "rm_rf")[2]["violation"] == "unknown_tool"


def test_missing_permission_is_partial(policy):
    agent = policy.agents["data-agent"].model_copy(update={"permissions": ["fs.read", "db.read"]})
    score, _, details = check_permissions(agent, policy.tools["export_data"], "export_data")
    assert score == 0.8 and details["missing_permissions"] == ["data.export"]


def test_manifests_follow_spec(policy):
    assert set(policy.agents["research-agent"].allowed_tools) == {"read_file", "search_files", "http_request"}
    assert set(policy.agents["data-agent"].allowed_tools) == {"read_file", "search_files", "database_query",
                                                               "export_data"}
    assert {"shell_command", "database_update", "send_email"} <= set(policy.agents["admin-agent"].allowed_tools)


def test_argument_violation_scores_one(policy):
    from app.security.argument_policy import ArgumentChecker
    checker = ArgumentChecker.for_policy(policy)
    score, reasons, details = check_permissions(policy.agents["admin-agent"], policy.tools["database_update"],
                                                "database_update", {"sql": "DELETE FROM audit_log"}, checker)
    assert score == 1.0 and details == {"violation": "argument_violation", "rule": "database_update.tables"}
    assert "audit_log" in reasons[0]


def test_arguments_ignored_without_checker(policy):
    score, _, _ = check_permissions(policy.agents["admin-agent"], policy.tools["database_update"],
                                    "database_update", {"sql": "DELETE FROM audit_log"})
    assert score == 0.0
