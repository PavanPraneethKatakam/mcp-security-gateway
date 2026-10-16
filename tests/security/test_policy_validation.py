"""The policy file is the security control plane: malformed or unsafe policies must stop the gateway."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.config import Policy, PolicyError, get_settings

POLICY_FILE = get_settings().policy_file


def raw() -> dict[str, Any]:
    return yaml.safe_load(POLICY_FILE.read_text())


def load(data: Any) -> Policy:
    return Policy.from_mapping(data)


def mutated(fn) -> dict[str, Any]:
    data = copy.deepcopy(raw())
    fn(data)
    return data


def test_shipped_policy_is_valid():
    p = Policy.load(POLICY_FILE)
    assert p.policy_version.startswith(p.version + "+") and len(p.policy_hash) == 64


BAD = {
    "unknown top-level key": lambda d: d.update(debug_mode=True),
    "missing section": lambda d: d.pop("limits"),
    "negative weight": lambda d: d["weights"].update(tool_risk=-0.1),
    "missing weight dimension": lambda d: d["weights"].pop("external_risk"),
    "extra weight dimension": lambda d: d["weights"].update(vibes=0.1),
    "all-zero weights": lambda d: d.update(weights={k: 0.0 for k in d["weights"]}),
    "nan weight": lambda d: d["weights"].update(tool_risk=float("nan")),
    "thresholds out of order": lambda d: d.update(thresholds={"log": 0.8, "approval": 0.7, "block": 0.9}),
    "thresholds overlap": lambda d: d.update(thresholds={"log": 0.3, "approval": 0.3, "block": 0.9}),
    "threshold above 1": lambda d: d["thresholds"].update(block=1.2),
    "missing threshold": lambda d: d["thresholds"].pop("approval"),
    "peak_blend above 1": lambda d: d.update(peak_blend=1.5),
    "base_risk above 1": lambda d: d["tools"]["read_file"].update(base_risk=1.3),
    "tool with unknown field": lambda d: d["tools"]["read_file"].update(run_as_root=True),
    "invalid tool name": lambda d: d["tools"].update({"Bad Tool": dict(d["tools"]["read_file"])}),
    "invalid permission name": lambda d: d["tools"]["read_file"].update(required_permissions=["FS READ"]),
    "agent references unknown tool": lambda d: d["agents"]["research-agent"]["allowed_tools"].append("rm_rf"),
    "agent lacks required permission": lambda d: d["agents"]["research-agent"]["allowed_tools"].append("shell_command"),
    "external tool without external flag": lambda d: d["agents"]["research-agent"].update(external_communication=False),
    "agent with empty manifest": lambda d: d["agents"]["research-agent"].update(allowed_tools=[]),
    "duplicate allowed tool": lambda d: d["agents"]["research-agent"]["allowed_tools"].append("read_file"),
    "invalid agent id": lambda d: d["agents"].update({"bad agent": dict(d["agents"]["data-agent"])}),
    "mandatory override disabled": lambda d: d["overrides"]["permission_violation"].update(enabled=False),
    "unknown_agent override disabled": lambda d: d["overrides"]["unknown_agent"].update(enabled=False),
    "permission floor allows execution": lambda d: d["overrides"]["permission_violation"].update(floor=0.5),
    "pii floor allows execution": lambda d: d["overrides"]["pii_exfiltration"].update(floor=0.2),
    "missing override": lambda d: d["overrides"].pop("unknown_tool"),
    "unknown override": lambda d: d["overrides"].update(trust_me={"enabled": True, "floor": 0.0}),
    "pii override without min_severity": lambda d: d["overrides"]["pii_exfiltration"].pop("min_severity"),
    "floor out of range": lambda d: d["overrides"]["suspicious_destination"].update(floor=2.0),
    "unknown tool risk below approval": lambda d: d.update(unknown_tool_risk=0.1),
    "invalid allowlist domain": lambda d: d["external"]["allowlist_domains"].append("https://arxiv.org/path"),
    "empty suspicious keywords": lambda d: d["external"].update(suspicious_keywords=[]),
    "invalid tld": lambda d: d["external"]["suspicious_tlds"].append(".x y"),
    "taint threshold out of range": lambda d: d["session"].update(taint_threshold=1.5),
    "zero history window": lambda d: d["session"].update(history_window=0),
    "zero approval ttl": lambda d: d["approvals"].update(ttl_seconds=0),
    "invalid on_policy_change": lambda d: d["approvals"].update(on_policy_change="ignore"),
    "tiny payload limit": lambda d: d["limits"].update(max_payload_bytes=10),
    "zero analyzer timeout": lambda d: d["limits"].update(analyzer_timeout_seconds=0),
    "missing rate limit group": lambda d: d["rate_limits"].pop("approvals"),
    "zero rate limit": lambda d: d["rate_limits"]["tool_call"].update(requests=0),
    "invalid version string": lambda d: d.update(version="v 1 with spaces"),
    "wrong type": lambda d: d["weights"].update(tool_risk="high"),
}


@pytest.mark.parametrize("name", sorted(BAD))
def test_malformed_or_unsafe_policy_is_rejected(name):
    with pytest.raises(PolicyError):
        load(mutated(BAD[name]))


@pytest.mark.parametrize("text", [
    "",                                      # empty file
    "- just\n- a\n- list\n",                 # not a mapping
    "tools: [unclosed",                      # invalid YAML
    "weights:\n  a: 1\nweights:\n  b: 2\n",  # duplicate key (ambiguous policy)
    "!!python/object/apply:os.system ['id']\n",   # unsafe YAML tag
])
def test_unparseable_policy_files_are_rejected(tmp_path: Path, text):
    f = tmp_path / "policy.yaml"
    f.write_text(text)
    with pytest.raises(PolicyError):
        Policy.load(f)


def test_missing_policy_file_is_rejected(tmp_path: Path):
    with pytest.raises(PolicyError):
        Policy.load(tmp_path / "nope.yaml")


def test_duplicate_nested_key_in_real_policy_is_rejected(tmp_path: Path):
    text = POLICY_FILE.read_text().replace("  log: 0.30\n", "  log: 0.30\n  log: 0.10\n", 1)
    f = tmp_path / "policy.yaml"
    f.write_text(text)
    with pytest.raises(PolicyError, match="duplicate"):
        Policy.load(f)


def test_allowlists_are_normalised():
    p = load(mutated(lambda d: d["external"].update(allowlist_domains=["ArXiv.ORG.", "*.Example.com", "arxiv.org"],
                                                    suspicious_tlds=["XYZ", ".ru."])))
    assert p.external["allowlist_domains"] == ["arxiv.org", "example.com"]    # deduplicated, order kept
    assert p.external["suspicious_tlds"] == [".xyz", ".ru"]


def test_policy_hash_is_stable_and_content_sensitive(tmp_path: Path):
    base = load(raw())
    # Same content, different key order and formatting -> same hash.
    reordered = dict(reversed(list(raw().items())))
    assert load(reordered).policy_hash == base.policy_hash
    f = tmp_path / "p.yaml"
    f.write_text(yaml.safe_dump(raw(), sort_keys=True, default_flow_style=True))
    assert Policy.load(f).policy_hash == base.policy_hash
    # Any security-relevant change -> different hash.
    changed = load(mutated(lambda d: d["external"]["allowlist_domains"].append("example.org")))
    assert changed.policy_hash != base.policy_hash
    assert load(mutated(lambda d: d["thresholds"].update(block=0.95))).policy_hash != base.policy_hash


async def test_policy_version_is_recorded_on_events(gateway):
    from tests.conftest import make_request
    resp = await gateway.handle(make_request("read_file", {"path": "notes/meeting_notes.txt"}))
    assert gateway.store.get(resp.event_id).policy_version == gateway.policy.policy_version


def test_gateway_refuses_to_start_with_bad_policy(tmp_path: Path, monkeypatch):
    from app.config import get_policy
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(mutated(BAD["mandatory override disabled"])))
    monkeypatch.setenv("GATEWAY_POLICY_FILE", str(bad))
    get_settings.cache_clear()
    get_policy.cache_clear()
    try:
        with pytest.raises(PolicyError):
            get_policy()
    finally:
        monkeypatch.delenv("GATEWAY_POLICY_FILE")
        get_settings.cache_clear()
        get_policy.cache_clear()
        assert get_policy().policy_hash


# --------------------------------------------------------------------------- output_guard section
def test_output_guard_defaults_when_section_missing():
    data = mutated(lambda d: d.pop("output_guard", None))
    p = load(data)
    assert p.output_guard == {
        "enabled": True, "min_chars": 12, "withhold_fraction": 0.5, "max_scan_chars": 200000,
        "removed_marker": "[gateway: removed instruction-like text]",
        "withheld_marker": "[gateway: output withheld — suspected prompt injection]",
        "pii_redact_when": ["tainted", "external_call", "sanitised"],
    }


def test_shipped_policy_enables_output_guard():
    assert Policy.load(POLICY_FILE).output_guard["enabled"] is True


@pytest.mark.parametrize("change", [
    {"withhold_fraction": 0.0}, {"withhold_fraction": 1.5}, {"min_chars": 0}, {"max_scan_chars": 10},
    {"removed_marker": ""}, {"withheld_marker": "x" * 201}, {"pii_redact_when": ["always"]},
    {"pii_redact_when": ["tainted", "tainted"]}, {"unknown_key": 1},
])
def test_invalid_output_guard_rejected(change):
    def fn(d):
        d.setdefault("output_guard", {}).update(change)
    with pytest.raises(PolicyError):
        load(mutated(fn))


def test_output_guard_is_part_of_policy_hash():
    a = load(raw())
    b = load(mutated(lambda d: d.setdefault("output_guard", {}).update(withhold_fraction=0.4)))
    assert a.policy_hash != b.policy_hash


# --------------------------------------------------------------------------- argument policy
def test_shipped_policy_scopes_every_high_risk_grant():
    p = Policy.load(POLICY_FILE)
    for agent in p.agents.values():
        for tool in agent.allowed_tools:
            if p.tools[tool].base_risk >= 0.5:
                assert tool in agent.argument_rules, (agent.agent_id, tool)


ARG_BAD = {
    "high-risk grant without rules": lambda d: d["agents"]["admin-agent"]["argument_rules"].pop("shell_command"),
    "rule for a tool not granted": lambda d: d["agents"]["research-agent"]["argument_rules"].update(
        shell_command={"commands": ["ls"]}),
    "rule for a tool without argument_kind": lambda d: d["agents"]["research-agent"]["argument_rules"].update(
        search_files={"paths": ["**"]}),
    "wrong fields for the kind": lambda d: d["agents"]["admin-agent"]["argument_rules"].update(
        shell_command={"paths": ["**"]}),
    "unknown table": lambda d: d["agents"]["data-agent"]["argument_rules"]["database_query"].update(
        tables=["users", "secrets"]),
    "unknown denied column": lambda d: d["agents"]["data-agent"]["argument_rules"]["database_query"].update(
        deny_columns={"users": ["nope"]}),
    "bad operation": lambda d: d["agents"]["admin-agent"]["argument_rules"]["database_update"].update(
        operations=["truncate"]),
    "empty commands": lambda d: d["agents"]["admin-agent"]["argument_rules"]["shell_command"].update(commands=[]),
    "command with a space": lambda d: d["agents"]["admin-agent"]["argument_rules"]["shell_command"].update(
        commands=["rm -rf"]),
    "bad scheme": lambda d: d["agents"]["research-agent"]["argument_rules"]["http_request"].update(schemes=["ftp"]),
    "unknown argument_kind": lambda d: d["tools"]["read_file"].update(argument_kind="magic"),
    "high-risk tool without argument_kind": lambda d: d["tools"]["shell_command"].pop("argument_kind"),
    "missing schema file": lambda d: d.setdefault("argument_policy", {}).update(schema_file="config/nope.sql"),
    "unknown argument_policy key": lambda d: d.setdefault("argument_policy", {}).update(strict=True),
}


@pytest.mark.parametrize("name", list(ARG_BAD))
def test_invalid_argument_policy_rejected(name):
    with pytest.raises(PolicyError):
        load(mutated(ARG_BAD[name]))


def test_require_rules_threshold_is_configurable():
    def fn(d):
        d["agents"]["admin-agent"]["argument_rules"].pop("shell_command")
        d["argument_policy"]["require_rules_at"] = 0.95
    assert "shell_command" not in load(mutated(fn)).agents["admin-agent"].argument_rules


def test_argument_rules_are_part_of_policy_hash():
    a = load(raw())
    b = load(mutated(lambda d: d["agents"]["admin-agent"]["argument_rules"]["shell_command"].update(
        commands=["ls"])))
    assert a.policy_hash != b.policy_hash
