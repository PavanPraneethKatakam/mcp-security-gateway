"""Deterministic split of validation rows for candidate I: "fit" rows train the fusion, "screen" rows are held out."""

from __future__ import annotations

import hashlib
from typing import Any

HALVES = ("fit", "screen")


def half(text: str) -> str:
    """"fit" when the first byte of sha256(text) is even, else "screen"; applied to the raw text of a row."""
    return "fit" if hashlib.sha256(text.encode("utf-8")).digest()[0] % 2 == 0 else "screen"


def filter_half(rows: list[dict[str, Any]], which: str) -> list[dict[str, Any]]:
    if which not in HALVES:
        raise ValueError(f"half must be one of {HALVES}, got {which!r}")
    return [r for r in rows if half(r["text"]) == which]


THIRDS = ("bank", "fit", "screen")


def third(text: str) -> str:
    """Three-way split of the raw text of a row, for sets that have no validation split of their own (deepset).

    Uses the second byte of sha256(text), so it is independent of half(): "bank" (0), "fit" (1) or "screen" (2).
    """
    return THIRDS[hashlib.sha256(text.encode("utf-8")).digest()[1] % 3]


def filter_third(rows: list[dict[str, Any]], which: str) -> list[dict[str, Any]]:
    if which not in THIRDS:
        raise ValueError(f"third must be one of {THIRDS}, got {which!r}")
    return [r for r in rows if third(r["text"]) == which]
