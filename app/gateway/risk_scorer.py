"""Transparent composite risk scoring.

    weighted  = sum(w_i * s_i) / sum(w_i)
    peak      = max_i s_i
    composite = (1 - peak_blend) * weighted + peak_blend * peak
    composite = max(composite, floor of every triggered policy override)

The weighted average captures breadth (many moderate signals); the peak term keeps one
very strong signal from being diluted by five quiet ones; overrides encode explicit,
auditable policy (e.g. "a tool outside the agent's manifest is always blocked").
Every term is returned in the explanation.
"""

from __future__ import annotations

from app.config import Policy
from app.gateway.decision_engine import decide
from app.mcp.schemas import DIMENSIONS, DimensionScore, RiskExplanation

LABELS = {
    "tool_risk": "Tool risk",
    "data_sensitivity": "Data sensitivity (DLP)",
    "permission_scope": "Permission scope",
    "prompt_injection": "Prompt injection",
    "behavioral_anomaly": "Behavioural anomaly",
    "external_risk": "External communication",
}


def _triggered_overrides(scores: dict[str, DimensionScore], policy: Policy) -> list[tuple[str, float, str]]:
    ov = policy.overrides
    out: list[tuple[str, float, str]] = []
    perm = scores["permission_scope"].details.get("violation")

    def on(name: str) -> bool:
        return bool(ov.get(name, {}).get("enabled", False))

    if perm == "unknown_agent" and on("unknown_agent"):
        out.append(("unknown_agent", ov["unknown_agent"]["floor"], "Unknown or missing agent identity"))
    elif perm == "unknown_tool" and on("unknown_tool"):
        out.append(("unknown_tool", ov["unknown_tool"]["floor"], "Unregistered tool"))
    elif perm in ("tool_not_in_manifest", "missing_permissions", "argument_violation") and on("permission_violation"):
        why = ("arguments outside the agent's rules" if perm == "argument_violation"
               else "tool outside the agent's capability manifest")
        out.append(("permission_violation", ov["permission_violation"]["floor"], f"Least-privilege violation ({why})"))

    dlp = scores["data_sensitivity"].score
    ext = scores["external_risk"].details
    if (on("pii_exfiltration") and ext.get("external") and ext.get("non_allowlisted")
            and dlp >= ov["pii_exfiltration"]["min_severity"]):
        out.append(("pii_exfiltration", ov["pii_exfiltration"]["floor"],
                    f"Sensitive data (DLP {dlp:.2f}) sent to non-allowlisted destination"))

    if on("suspicious_destination") and ext.get("external") and ext.get("suspicious"):
        out.append(("suspicious_destination", ov["suspicious_destination"]["floor"],
                    f"External call to suspicious endpoint {', '.join(ext['suspicious'])}"))

    inj = scores["prompt_injection"].score
    if on("high_prompt_injection") and inj >= ov["high_prompt_injection"]["min_score"]:
        out.append(("high_prompt_injection", ov["high_prompt_injection"]["floor"],
                    f"High-confidence prompt injection ({inj:.2f})"))
    return out


def score_risk(scores: dict[str, DimensionScore], policy: Policy) -> RiskExplanation:
    """Combine the six dimension scores into a composite score, decision and explanation."""
    missing = [d for d in DIMENSIONS if d not in scores]
    if missing:
        raise ValueError(f"missing dimension scores: {missing}")

    w = policy.weights
    total_w = sum(w.values())
    contributions = {d: w[d] * scores[d].score / total_w for d in DIMENSIONS}
    weighted = sum(contributions.values())
    peak_dim = max(DIMENSIONS, key=lambda d: scores[d].score)
    peak = scores[peak_dim].score
    blend = policy.peak_blend
    composite = (1 - blend) * weighted + blend * peak

    overrides = _triggered_overrides(scores, policy)
    for _, floor, _ in overrides:
        composite = max(composite, floor)
    composite = round(min(1.0, max(0.0, composite)), 4)
    decision = decide(composite, policy.thresholds)

    # Rank dimensions by their share of the composite (weighted part + peak part).
    impact = {d: (1 - blend) * contributions[d] + (blend * peak if d == peak_dim else 0.0) for d in DIMENSIONS}
    top = [d for d in sorted(DIMENSIONS, key=lambda d: impact[d], reverse=True) if scores[d].score > 0][:3]

    reasons: list[str] = [
        f"Composite {composite:.2f} = {1 - blend:.2f}×weighted({weighted:.2f}) + "
        f"{blend:.2f}×peak({peak:.2f}, {LABELS[peak_dim]})"
        + (f", raised by override(s): {', '.join(o[0] for o in overrides)}" if overrides else "")
    ]
    for name, floor, why in overrides:
        reasons.append(f"Policy override '{name}' (floor {floor:.2f}): {why}")
    for d in top:
        first = scores[d].reasons[0] if scores[d].reasons else ""
        reasons.append(f"{LABELS[d]} {scores[d].score:.2f}: {first}")

    return RiskExplanation(
        final_score=composite,
        decision=decision,
        weighted_score=round(weighted, 4),
        peak_score=round(peak, 4),
        overrides=[o[0] for o in overrides],
        contributions={d: round(v, 4) for d, v in contributions.items()},
        top_dimensions=top,
        reasons=reasons,
    )
