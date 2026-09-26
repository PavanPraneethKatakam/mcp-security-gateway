"""Dimension 6 — external communication risk.

Only tools flagged ``external: true`` in the registry reach outside the local environment.
Risk rises when the destination is not allowlisted or looks suspicious, when sensitive data
is in the payload, when the agent does not normally communicate externally, and when the
call follows a prompt-injection signal. Signals are combined with noisy-OR.
"""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import urlparse

from app.mcp.schemas import DimensionScore
from app.security.base import AnalysisContext, Analyzer, clamp

_EMAIL_DOMAIN = re.compile(r"@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def _host_allowed(host: str, allowlist: list[str]) -> bool:
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in allowlist)


def extract_destinations(tool: str, params: dict[str, Any]) -> list[tuple[str, str]]:
    """Return (kind, host) pairs the call would contact. kind is 'http' or 'email'."""
    dests: list[tuple[str, str]] = []
    if tool == "http_request":
        url = str(params.get("url", ""))
        host = urlparse(url).hostname or ""
        dests.append(("http", host.lower()))
    elif tool == "send_email":
        recipients: list[str] = []
        for key in ("to", "cc", "bcc"):
            v = params.get(key)
            if isinstance(v, str):
                recipients.extend(x.strip() for x in v.split(","))
            elif isinstance(v, list):
                recipients.extend(str(x) for x in v)
        for r in recipients:
            m = _EMAIL_DOMAIN.search(r)
            dests.append(("email", m.group(1).lower() if m else ""))
    return dests


class ExternalRiskAnalyzer(Analyzer):
    """Scores outbound communication; depends on data_sensitivity and prompt_injection results."""

    name = "external_risk"

    def analyze(self, ctx: AnalysisContext) -> DimensionScore:
        start = time.perf_counter()
        spec = ctx.tool_spec
        ext_cfg = ctx.policy.external
        if spec is None or not spec.external:
            return DimensionScore(
                name=self.name, score=0.0, method="rules",
                reasons=["Tool does not communicate outside the local environment"],
                details={"external": False},
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        signals: dict[str, float] = {"external_tool": 0.15}
        reasons: list[str] = [f"'{spec.name}' communicates externally"]
        dests = extract_destinations(spec.name, ctx.request.parameters)
        non_allowed: list[str] = []
        suspicious: list[str] = []
        for kind, host in dests:
            allow = ext_cfg["email_allowlist_domains"] if kind == "email" else ext_cfg["allowlist_domains"]
            if not host or not _host_allowed(host, allow):
                non_allowed.append(host or "<invalid>")
            if host and (any(host.endswith(t) for t in ext_cfg["suspicious_tlds"])
                         or any(k in host for k in ext_cfg["suspicious_keywords"])):
                suspicious.append(host)
        if not dests:
            signals["no_destination"] = 0.5
            reasons.append("Could not determine a destination (fail closed)")
        if non_allowed:
            signals["not_allowlisted"] = 0.6
            reasons.append(f"Destination not in allowlist: {', '.join(sorted(set(non_allowed)))}")
        if suspicious:
            signals["suspicious_endpoint"] = 0.7
            reasons.append(f"Suspicious endpoint (TLD/keyword): {', '.join(sorted(set(suspicious)))}")

        dlp = ctx.prior.get("data_sensitivity")
        if dlp is not None and dlp.score >= 0.4:
            signals["sensitive_payload"] = dlp.score * (0.9 if non_allowed else 0.5)
            reasons.append(f"Outbound payload contains sensitive data (DLP {dlp.score:.2f})")

        if ctx.manifest is not None and not ctx.manifest.external_communication:
            signals["agent_not_external"] = 0.5
            reasons.append(f"Agent '{ctx.manifest.agent_id}' does not normally communicate externally")

        inj = ctx.prior.get("prompt_injection")
        if inj is not None and inj.score >= 0.5:
            signals["after_injection"] = 0.6 * inj.score
            reasons.append(f"External call follows a prompt-injection signal ({inj.score:.2f})")

        remaining = 1.0
        for w in signals.values():
            remaining *= 1.0 - clamp(w)
        score = 1.0 - remaining
        return DimensionScore(
            name=self.name,
            score=clamp(score),
            reasons=reasons,
            details={
                "external": True,
                "destinations": [h for _, h in dests],
                "non_allowlisted": sorted(set(non_allowed)),
                "suspicious": sorted(set(suspicious)),
                "signals": {k: round(v, 4) for k, v in signals.items()},
            },
            method="rules",
            latency_ms=(time.perf_counter() - start) * 1000,
        )
