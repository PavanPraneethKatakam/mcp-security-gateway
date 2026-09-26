"""Four-tier policy decision.

Boundary convention: each tier's lower bound is inclusive and its upper bound exclusive,
and 1.0 is BLOCK:

    [0.00, log)       ALLOW
    [log, approval)   ALLOW_AND_LOG
    [approval, block) HUMAN_APPROVAL_REQUIRED
    [block, 1.00]     BLOCK

With the default thresholds (0.30 / 0.70 / 0.90), a score of exactly 0.30 is ALLOW_AND_LOG,
0.70 is HUMAN_APPROVAL_REQUIRED, and 0.90 is BLOCK. Scores are rounded to 4 decimals
before comparison so floating-point noise cannot flip a tier.
"""

from __future__ import annotations

import math

from app.mcp.schemas import Decision


def decide(score: float, thresholds: dict[str, float]) -> Decision:
    """Map a composite score in [0,1] to a decision. NaN or out-of-range input fails closed (BLOCK)."""
    if score is None or math.isnan(score) or score < 0.0 or score > 1.0:
        return Decision.BLOCK
    s = round(score, 4)
    if s >= thresholds["block"]:
        return Decision.BLOCK
    if s >= thresholds["approval"]:
        return Decision.HUMAN_APPROVAL_REQUIRED
    if s >= thresholds["log"]:
        return Decision.ALLOW_AND_LOG
    return Decision.ALLOW


def executes_immediately(decision: Decision) -> bool:
    return decision in (Decision.ALLOW, Decision.ALLOW_AND_LOG)
