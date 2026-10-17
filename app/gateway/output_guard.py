"""Output guard: what an agent receives from a tool.

Runs after a tool executed and before its result is returned. Segments that score as prompt
injection are replaced by a marker (a string is withheld when most of it would be removed), and once
a session is risky, PII is masked. Pure: no I/O and no shared state; the gateway persists the sticky
``SessionState.pii_guard`` flag and records the outcome. Design:
docs/superpowers/specs/2026-10-15-output-guard-design.md
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from app.config import Policy, ToolSpec
from app.security.base import SessionState
from app.security.prompt_injection import sanitise_segments


class _Scorer(Protocol):
    def score_texts(self, texts: list[str]) -> list[dict[str, Any]]: ...


class _PII(Protocol):
    def detect(self, text: str) -> dict[str, Any]: ...
    def redact_value(self, value: Any) -> Any: ...


@dataclass(frozen=True)
class GuardOutcome:
    result: Any
    removed_segments: int = 0
    withheld_strings: int = 0
    pii_types: tuple[str, ...] = ()
    pii_guard: bool = False
    original_sha256: str | None = None
    actions: tuple[str, ...] = ()

    def summary(self) -> str:
        parts: list[str] = []
        if self.removed_segments:
            n = self.removed_segments
            parts.append(f"removed {n} instruction-like segment{'s' if n != 1 else ''}")
        if "withheld:error" in self.actions:
            parts.append("output withheld (guard error)")
        elif self.withheld_strings:
            n = self.withheld_strings
            parts.append(f"withheld {n} string{'s' if n != 1 else ''}")
        if self.pii_types:
            parts.append(f"PII redacted ({', '.join(self.pii_types)})")
        return "Output guard: " + "; ".join(parts)


def _collect(value: Any, out: list[str]) -> None:
    """Every string value (never dict keys), in a deterministic walk order."""
    if isinstance(value, dict):
        for v in value.values():
            _collect(v, out)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _collect(v, out)
    elif isinstance(value, str):
        out.append(value)


def _rebuild(value: Any, it: Iterator[str]) -> Any:
    """``value`` with each string value replaced by the next item of ``it`` (same walk order)."""
    if isinstance(value, dict):
        return {k: _rebuild(v, it) for k, v in value.items()}
    if isinstance(value, list):
        return [_rebuild(v, it) for v in value]
    if isinstance(value, tuple):
        return tuple(_rebuild(v, it) for v in value)
    if isinstance(value, str):
        return next(it)
    return value


def _is_text(s: str, min_chars: int) -> bool:
    # Same predicate as extract_text_values: natural-language strings, not ids, paths or keys.
    return len(s) >= min_chars and any(c.isspace() for c in s.strip())


def _marker(segment: str, marker: str) -> str:
    """The marker plus the segment's trailing whitespace, so the layout survives."""
    return marker + segment[len(segment.rstrip()):]


def result_sha256(value: Any) -> str:
    body = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(body.encode()).hexdigest()


class OutputGuard:
    def __init__(self, policy: Policy, detector: _Scorer, pii: _PII) -> None:
        self.cfg = policy.output_guard
        self.threshold = float(policy.session["taint_threshold"])
        self.detector = detector
        self.pii = pii

    def failed(self, result: Any) -> GuardOutcome:
        """Fail closed: every string becomes the withheld marker."""
        strings: list[str] = []
        _collect(result, strings)
        marker = self.cfg["withheld_marker"]
        return GuardOutcome(result=_rebuild(result, iter([marker] * len(strings))),
                            withheld_strings=len(strings), pii_guard=True,
                            original_sha256=result_sha256(result), actions=("withheld:error",))

    def apply(self, result: Any, session: SessionState, tool_spec: ToolSpec | None,
              output_score: float | None) -> GuardOutcome:
        cfg = self.cfg
        if not cfg["enabled"]:
            return GuardOutcome(result=result)

        strings: list[str] = []
        _collect(result, strings)
        new = list(strings)
        withheld = removed = 0

        # 1. Segment every eligible string within the scan budget; withhold what does not fit.
        units: dict[int, list[str]] = {}
        to_score: list[str] = []
        owners: list[tuple[int, int]] = []
        budget = cfg["max_scan_chars"]
        for i, s in enumerate(strings):
            if not _is_text(s, cfg["min_chars"]):
                continue
            if len(s) > budget:
                new[i] = cfg["withheld_marker"]
                withheld += 1
                continue
            budget -= len(s)
            units[i] = sanitise_segments(s)
            for j, seg in enumerate(units[i]):
                if seg.strip():
                    to_score.append(seg)
                    owners.append((i, j))

        # 2. Score all segments in one batch; replace or withhold flagged strings.
        flagged: dict[int, set[int]] = {}
        if to_score:
            for (i, j), verdict in zip(owners, self.detector.score_texts(to_score)):
                if verdict["score"] >= self.threshold:
                    flagged.setdefault(i, set()).add(j)
        for i, js in flagged.items():
            segs = units[i]
            if sum(len(segs[j]) for j in js) > cfg["withhold_fraction"] * len(strings[i]):
                new[i] = cfg["withheld_marker"]
                withheld += 1
            else:
                new[i] = "".join(_marker(seg, cfg["removed_marker"]) if j in js else seg
                                 for j, seg in enumerate(segs))
                removed += len(js)

        # 3. Injection spread over several segments: the whole output scores high, no part does.
        output_tainted = output_score is not None and output_score >= self.threshold
        if output_tainted and not flagged:
            for i in units:
                if new[i] is strings[i]:
                    new[i] = cfg["withheld_marker"]
                    withheld += 1

        sanitised = bool(removed or withheld)
        guarded = _rebuild(result, iter(new)) if sanitised else result

        # 4. PII, once the session is risky (sticky).
        conds = set(cfg["pii_redact_when"])
        risky = (session.pii_guard
                 or ("tainted" in conds and (session.injection_taint >= self.threshold or output_tainted))
                 or ("external_call" in conds and tool_spec is not None and tool_spec.external)
                 or ("sanitised" in conds and sanitised))
        pii_types: tuple[str, ...] = ()
        if risky:
            texts: list[str] = []
            _collect(guarded, texts)
            found = sorted({t for s in texts for t in self.pii.detect(s).get("types", [])})
            if found:
                pii_types = tuple(found)
                guarded = self.pii.redact_value(guarded)

        actions: list[str] = []
        if removed:
            actions.append(f"sanitised:{removed}")
        if withheld:
            actions.append(f"withheld:{withheld}")
        if pii_types:
            actions.append("pii_redacted:" + ",".join(pii_types))
        if not actions:
            return GuardOutcome(result=result, pii_guard=risky)
        return GuardOutcome(result=guarded, removed_segments=removed, withheld_strings=withheld,
                            pii_types=pii_types, pii_guard=risky,
                            original_sha256=result_sha256(result), actions=tuple(actions))
