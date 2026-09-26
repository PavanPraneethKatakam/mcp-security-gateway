"""Dimension 1 — static tool risk from the configurable registry in ``config/policy.yaml``."""

from __future__ import annotations

import time

from app.mcp.schemas import DimensionScore
from app.security.base import AnalysisContext, Analyzer, clamp


class ToolRiskAnalyzer(Analyzer):
    """Looks up the tool's baseline risk; unknown tools get ``policy.unknown_tool_risk`` (fail closed)."""

    name = "tool_risk"

    def analyze(self, ctx: AnalysisContext) -> DimensionScore:
        start = time.perf_counter()
        spec = ctx.tool_spec
        if spec is None:
            score = ctx.policy.unknown_tool_risk
            reasons = [f"Tool '{ctx.request.tool}' is not in the tool registry (unknown tool)"]
            details: dict = {"registered": False}
        else:
            score = spec.base_risk
            reasons = [f"Tool '{spec.name}' ({spec.category}) has baseline risk {spec.base_risk:.2f}"]
            details = {
                "registered": True,
                "category": spec.category,
                "base_risk": spec.base_risk,
                "external": spec.external,
                "accesses_sensitive_data": spec.accesses_sensitive_data,
            }
        return DimensionScore(
            name=self.name,
            score=clamp(score),
            reasons=reasons,
            details=details,
            method="rules",
            latency_ms=(time.perf_counter() - start) * 1000,
        )
