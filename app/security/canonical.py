"""Canonical form of untrusted text for injection scoring (scoring only — never shown to agents).

Obfuscation either hides an attack from the detectors or is itself mistaken for one. Scoring the canonical form
removes both effects; the techniques found are reported so they can amplify, never create, an injection signal.
"""

from __future__ import annotations

import base64
import binascii
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, NamedTuple
from urllib.parse import unquote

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


MAX_DEPTH = 2
MAX_PAYLOADS = 8
MAX_DECODE_FACTOR = 4
MAX_DECODED_CHARS = 16_384
AMPLIFYING = frozenset({"invisible_chars", "confusables", "char_spacing", "base64", "hex", "decode_limit"})

_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{24,}={0,2}(?![A-Za-z0-9+/_=-])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){16,}(?![0-9A-Fa-f])")
_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_ENTITY_RE = re.compile(r"&(?:#\d{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
_UESC_RE = re.compile(r"\\u([0-9A-Fa-f]{4})")
_WORD3_RE = re.compile(r"[^\W\d_]{3,}")
_LEET_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9@$])[A-Za-z0-9@$]{3,20}(?![A-Za-z0-9@$])")   # words, not blobs
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_LEET_CHARS = set("013457@$")


class Variant(NamedTuple):
    kind: str
    text: str


@dataclass(frozen=True)
class Canonical:
    text: str
    variants: tuple[Variant, ...]
    obfuscation: frozenset[str]


def _plausible(s: str) -> bool:
    if not s:
        return False
    printable = sum(ch.isprintable() or ch in "\n\r\t" for ch in s)
    return printable / len(s) >= 0.85 and _WORD3_RE.search(s) is not None


def _utf8(raw: bytes) -> str | None:
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if _plausible(s) else None


def _b64(tok: str) -> str | None:
    t = tok.replace("-", "+").replace("_", "/")
    t += "=" * (-len(t) % 4)
    try:
        return _utf8(base64.b64decode(t, validate=True))
    except (binascii.Error, ValueError):
        return None


def _payloads(text: str, room: int) -> Iterator[tuple[str, str | None]]:
    """Yield (kind, decoded) for each decodable payload; decoded is None when it would exceed ``room``."""
    for m in _B64_RE.finditer(text):
        if len(m.group(0)) * 3 // 4 > room:
            yield "decode_limit", None
            return
        s = _b64(m.group(0))
        if s is not None:
            yield "base64", s
    for m in _HEX_RE.finditer(text):
        if len(m.group(0)) // 2 > room:
            yield "decode_limit", None
            return
        s = _utf8(bytes.fromhex(m.group(0)))
        if s is not None:
            yield "hex", s
    if len(_PCT_RE.findall(text)) >= 3:
        s = unquote(text)
        if s != text and _plausible(s):
            yield "percent", s
    if _ENTITY_RE.search(text):
        s = html.unescape(text)
        if s != text:
            yield "html_entities", s
    if _UESC_RE.search(text):
        s = _UESC_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
        if s != text:
            yield "unicode_escape", s


def _is_leet(tok: str) -> bool:
    return any(c.isalpha() for c in tok) and any(c in _LEET_CHARS for c in tok)


def _deleet(text: str) -> str:
    """De-leet every mixed token, but only when the text has >= 2 of them ("3pm" alone is not leetspeak)."""
    if sum(1 for m in _LEET_TOKEN_RE.finditer(text) if _is_leet(m.group(0))) < 2:
        return text
    return _LEET_TOKEN_RE.sub(lambda m: m.group(0).translate(_LEET).lower() if _is_leet(m.group(0)) else m.group(0),
                              text)


def canonicalise(text: str) -> Canonical:
    """Canonical text, extra variants (de-leeted, decoded payloads) and the obfuscation techniques found."""
    found: set[str] = set()
    canon = canonical_text(text, found)
    variants: list[Variant] = [Variant("canonical", canon)]
    seen = {canon}

    def add(kind: str, s: str) -> bool:
        if s in seen:
            return False
        seen.add(s)
        variants.append(Variant(kind, s))
        return True

    def add_deleet(s: str) -> None:
        d = _deleet(s)
        if d != s and add("deleet", d):
            found.add("leetspeak")

    add_deleet(canon)
    room = min(MAX_DECODE_FACTOR * len(text), MAX_DECODED_CHARS)
    payloads = 0
    queue: list[tuple[str, int]] = [(canon, 0)]
    while queue:
        current, depth = queue.pop(0)
        if depth >= MAX_DEPTH:
            if next(_payloads(current, room), None) is not None:
                found.add("decode_limit")
            continue
        for kind, decoded in _payloads(current, room):
            if decoded is None or payloads >= MAX_PAYLOADS:
                found.add("decode_limit")
                queue.clear()
                break
            payloads += 1
            room -= len(decoded)
            found.add(kind)
            sub = canonical_text(decoded, found)
            if add(f"decoded({kind})", sub):
                add_deleet(sub)
                queue.append((sub, depth + 1))
    return Canonical(canon, tuple(variants), frozenset(found))
