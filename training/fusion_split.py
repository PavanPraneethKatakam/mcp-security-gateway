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
