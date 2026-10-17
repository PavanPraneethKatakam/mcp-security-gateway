"""Canonical form of untrusted text for injection scoring (scoring only — never shown to agents).

Obfuscation either hides an attack from the detectors or is itself mistaken for one. Scoring the canonical form
removes both effects; the techniques found are reported so they can amplify, never create, an injection signal.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

CANONICALISER_VERSION = "1"

_DATA = Path(__file__).with_name("data") / "confusables_latin.json"
CONFUSABLES: dict[str, str] = json.loads(_DATA.read_text(encoding="utf-8"))["map"]

_INVISIBLE_RE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_LETTERS_RE = re.compile(r"[^\W\d_]+")
# Single-letter tokens separated only by spaces: "I g n o r e   a l l".
_SPACED_RUN_RE = re.compile(r"(?<![^\W\d_])[^\W\d_](?: +[^\W\d_](?![^\W\d_]))+")
_SINGLE_SPACED_TRIPLE_RE = re.compile(r"[^\W\d_] [^\W\d_] [^\W\d_]")


def _join_spaced(match: re.Match[str]) -> str:
    run = match.group(0)
    if not _SINGLE_SPACED_TRIPLE_RE.search(run):
        return run
    return re.sub(r"(?<=\S) (?=\S)", "", run)


def _map_confusables(match: re.Match[str]) -> str:
    word = match.group(0)
    if not any(c.isascii() for c in word) or not any(c in CONFUSABLES for c in word):
        return word
    return "".join(CONFUSABLES.get(c, c) for c in word)


def canonical_text(text: str, found: set[str]) -> str:
    """Return the canonical form of ``text``; add the techniques that changed it to ``found``."""
    out = _INVISIBLE_RE.sub("", text)
    if out != text:
        found.add("invisible_chars")
    folded = unicodedata.normalize("NFKC", out)
    if folded != out:
        found.add("compatibility_forms")
    joined = _SPACED_RUN_RE.sub(_join_spaced, folded)
    if joined != folded:
        found.add("char_spacing")
    mapped = _LETTERS_RE.sub(_map_confusables, joined)
    if mapped != joined:
        found.add("confusables")
    return mapped
