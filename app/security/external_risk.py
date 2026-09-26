"""Dimension 6 — external communication risk.

Only tools flagged ``external: true`` in the registry reach outside the local environment.
Risk rises when the destination is not allowlisted or looks suspicious, when sensitive data
is in the payload, when the agent does not normally communicate externally, and when the
call follows a prompt-injection signal. Signals are combined with noisy-OR.
"""

from __future__ import annotations

import ipaddress
import re
import time
from typing import Any
from urllib.parse import unquote, urlsplit

from app.mcp.schemas import DimensionScore
from app.security.base import AnalysisContext, Analyzer, clamp

_EMAIL_DOMAIN = re.compile(r"@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_HOSTNAME = re.compile(r"^(?=.{1,253}$)([a-z0-9-]{1,63}\.)*[a-z0-9-]{1,63}$")
_NUMERIC_HOST = re.compile(r"^(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){0,3}$")


def normalize_host(host: str) -> str:
    return (host or "").strip().lower().rstrip(".")


def _host_allowed(host: str, allowlist: list[str]) -> bool:
    host = normalize_host(host)
    return any(host == d or host.endswith("." + d) for d in allowlist)


def url_anomalies(url: str) -> tuple[str, list[str]]:
    """Parse an outbound URL strictly. Returns (normalised host or "", list of anomalies).

    Anomalies are things a legitimate allowlisted call never needs and parser-differential /
    obfuscation tricks rely on: non-http(s) schemes, missing host, embedded credentials, backslashes,
    percent-encoded or non-ASCII (homograph) hosts, punycode, and raw IP / numeric hosts.
    """
    issues: list[str] = []
    if "\\" in url:
        issues.append("backslash in URL")
    try:
        parts = urlsplit(url.strip())
        raw_host = parts.hostname or ""
    except ValueError:
        return "", ["unparseable URL"]
    if parts.scheme.lower() not in ("http", "https"):
        issues.append(f"scheme '{parts.scheme or '<none>'}' is not http/https")
    if parts.username is not None or parts.password is not None:
        issues.append("credentials embedded in URL")
    host = normalize_host(raw_host)
    if not host:
        issues.append("no host")
        return "", issues
    if "%" in host or "%" in (parts.netloc or ""):
        issues.append("percent-encoded host")
        host = normalize_host(unquote(host))
    if not host.isascii():
        issues.append("non-ASCII (possible homograph) host")
    elif any(label.startswith("xn--") for label in host.split(".")):
        issues.append("punycode host")
    try:
        ipaddress.ip_address(host.strip("[]"))
        issues.append("raw IP address")
    except ValueError:
        if _NUMERIC_HOST.match(host):
            issues.append("numeric host (IP in decimal/hex/octal form)")
        elif host.isascii() and not _HOSTNAME.match(host):
            issues.append("invalid hostname characters")
    return host, issues


def extract_destinations(tool: str, params: dict[str, Any]) -> list[tuple[str, str]]:
    """Return (kind, host) pairs the call would contact. kind is 'http' or 'email'."""
    dests: list[tuple[str, str]] = []
    if tool == "http_request":
        host, _ = url_anomalies(str(params.get("url", "")))
        dests.append(("http", host))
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
        anomalies: list[str] = []
        if spec.name == "http_request":
            _, anomalies = url_anomalies(str(ctx.request.parameters.get("url", "")))
        non_allowed: list[str] = []
        suspicious: list[str] = []
        for kind, host in dests:
            allow = ext_cfg["email_allowlist_domains"] if kind == "email" else ext_cfg["allowlist_domains"]
            host = normalize_host(host)
            if not host or not _host_allowed(host, allow):
                non_allowed.append(host or "<invalid>")
            if host and (any(host.endswith(t) for t in ext_cfg["suspicious_tlds"])
                         or any(k in host for k in ext_cfg["suspicious_keywords"])):
                suspicious.append(host)
        if anomalies:
            # A malformed/obfuscated destination is treated as suspicious (fail closed): it raises the
            # suspicious_destination override even when the host would otherwise look harmless.
            signals["url_anomaly"] = 0.7
            reasons.append(f"Suspicious URL form: {'; '.join(anomalies)}")
            label = next((h for _, h in dests if h), "") or "<invalid-url>"
            suspicious.append(label)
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
                "url_anomalies": anomalies,
                "signals": {k: round(v, 4) for k, v in signals.items()},
            },
            method="rules",
            latency_ms=(time.perf_counter() - start) * 1000,
        )
