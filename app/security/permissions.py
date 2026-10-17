"""Dimension 3 — permission scope / least privilege against agent capability manifests."""

from __future__ import annotations

import time
from typing import Any

from app.config import AgentManifest, ToolSpec
from app.mcp.schemas import DimensionScore
from app.security.argument_policy import ArgumentChecker
from app.security.base import AnalysisContext, Analyzer


def check_permissions(manifest: AgentManifest | None, spec: ToolSpec | None, tool: str,
                      parameters: dict[str, Any] | None = None,
                      checker: ArgumentChecker | None = None) -> tuple[float, list[str], dict]:
    """Return (score, reasons, details) for a least-privilege check.

    * unknown agent / unknown tool / tool outside the manifest     -> 1.0 (violation)
    * tool in manifest but a required permission is not granted    -> 0.8
    * arguments outside the agent's argument_rules (with a checker) -> 1.0 (argument_violation)
    * tool in manifest with all required permissions               -> 0.0
    """
    if manifest is None:
        return 1.0, ["Agent identity is missing or has no capability manifest"], {"violation": "unknown_agent"}
    if spec is None:
        return 1.0, [f"Tool '{tool}' is unknown; no agent may call unregistered tools"], {"violation": "unknown_tool"}
    if tool not in manifest.allowed_tools:
        return (
            1.0,
            [f"Agent '{manifest.agent_id}' ({manifest.role}) is not permitted to call '{tool}'; "
             f"allowed: {', '.join(manifest.allowed_tools)}"],
            {"violation": "tool_not_in_manifest", "allowed_tools": manifest.allowed_tools},
        )
    missing = sorted(set(spec.required_permissions) - set(manifest.permissions))
    if missing:
        return (
            0.8,
            [f"Agent '{manifest.agent_id}' lacks permissions {missing} required by '{tool}'"],
            {"violation": "missing_permissions", "missing_permissions": missing},
        )
    if checker is not None:
        violation = checker.check(manifest, spec, tool, parameters or {})
        if violation is not None:
            return 1.0, [violation.reason], {"violation": "argument_violation", "rule": violation.rule}
    return 0.0, [f"'{tool}' is within the capability manifest of '{manifest.agent_id}'"], {"violation": None}


class PermissionScopeAnalyzer(Analyzer):
    """Explicit least-privilege check; a violation normally triggers the permission_violation override."""

    name = "permission_scope"

    def analyze(self, ctx: AnalysisContext) -> DimensionScore:
        start = time.perf_counter()
        score, reasons, details = check_permissions(ctx.manifest, ctx.tool_spec, ctx.request.tool,
                                                    ctx.request.parameters, ArgumentChecker.for_policy(ctx.policy))
        return DimensionScore(
            name=self.name,
            score=score,
            reasons=reasons,
            details=details,
            method="rules",
            latency_ms=(time.perf_counter() - start) * 1000,
        )
