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

CANONICALISER_VERSION = "2"

_DATA = Path(__file__).with_name("data") / "confusables_latin.json"
CONFUSABLES: dict[str, str] = json.loads(_DATA.read_text(encoding="utf-8"))["map"]

# Default-ignorable code points (invisible when rendered, still read by models), including the Unicode tag block
# used for "ASCII smuggling". Variation selectors are stripped too but reported separately: emoji use them.
_INVISIBLE_RE = re.compile("[\u00ad\u034f\u061c\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f"
                           "\ufeff\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e00ff"
                           "\U000e01f0-\U000e0fff]")
_SURROGATE_RE = re.compile("[\ud800-\udfff]")                  # lone surrogates (e.g. from json.loads)
_VARIATION_RE = re.compile("[\ufe00-\ufe0f\U000e0100-\U000e01ef]")
_FILLER_RE = re.compile("[\u115f\u1160\u3164\uffa0]")          # Hangul fillers, abused as spaces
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
    out = _INVISIBLE_RE.sub("", _FILLER_RE.sub(" ", _SURROGATE_RE.sub("\ufffd", text)))
    if out != text:
        found.add("invisible_chars")
    stripped = _VARIATION_RE.sub("", out)
    if stripped != out:
        found.add("variation_selectors")
    out = stripped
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
MAX_DECODE_FACTOR = 4
MAX_DECODED_CHARS = 16_384
AMPLIFYING = frozenset({"invisible_chars", "tag_chars", "confusables", "char_spacing", "base64", "hex",
                        "decode_limit"})

_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{24,}={0,2}(?![A-Za-z0-9+/_=-])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){16,}(?![0-9A-Fa-f])")
_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_PCT_RUN_RE = re.compile(r"(?:%[0-9A-Fa-f]{2})+")
_ENTITY_RE = re.compile(r"&(?:#\d{1,7}|#[xX][0-9A-Fa-f]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
_UESC_RE = re.compile(r"\\u([0-9A-Fa-f]{4})")
_UESC_PAIR_RE = re.compile(r"\\u([dD][89abAB][0-9A-Fa-f]{2})\\u([dD][c-fC-F][0-9A-Fa-f]{2})")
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


def _uesc_pair(m: re.Match[str]) -> str:
    hi, lo = int(m.group(1), 16), int(m.group(2), 16)
    return chr(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))


def _uesc_single(m: re.Match[str]) -> str:
    cp = int(m.group(1), 16)
    return "\ufffd" if 0xD800 <= cp <= 0xDFFF else chr(cp)     # a lone surrogate is not text


def _inline(text: str) -> tuple[str, set[str], int]:
    """Decode percent runs, HTML entities and \\u escapes in place.

    Returns (text, kinds, decoded span chars). Only the decoded spans count against the decode budget — the
    variant is one copy of the text, not one copy per decoder.
    """
    kinds: set[str] = set()
    charged = 0

    def charge(kind: str, decoded: str) -> str:
        nonlocal charged
        kinds.add(kind)
        charged += len(decoded)
        return decoded

    out = text
    if len(_PCT_RE.findall(out)) >= 3:
        out = _PCT_RUN_RE.sub(lambda m: charge("percent", unquote(m.group(0))), out)
    if _ENTITY_RE.search(out):
        out = _ENTITY_RE.sub(lambda m: charge("html_entities", html.unescape(m.group(0))), out)
    if _UESC_RE.search(out):
        out = _UESC_PAIR_RE.sub(lambda m: charge("unicode_escape", _uesc_pair(m)), out)
        out = _UESC_RE.sub(lambda m: charge("unicode_escape", _uesc_single(m)), out)
    if out == text or not _plausible(out):
        return text, set(), 0
    return out, kinds, charged


def _decoded(text: str, room: int) -> tuple[list[tuple[str, str]], int, bool]:
    """Decoded variants of ``text`` within ``room`` decoded chars: (variants, chars used, limit hit).

    All base64 payloads form one variant and all hex payloads another, so filling a count limit with harmless
    payloads cannot push an attack out; a payload too large for the remaining budget is skipped, not fatal.
    """
    used, limit = 0, False
    out: list[tuple[str, str]] = []
    for kind, pattern, estimate, decode in (
        ("base64", _B64_RE, lambda t: len(t) * 3 // 4, _b64),
        ("hex", _HEX_RE, lambda t: len(t) // 2, lambda t: _utf8(bytes.fromhex(t))),
    ):
        parts: list[str] = []
        for m in pattern.finditer(text):
            tok = m.group(0)
            if estimate(tok) + 1 > room - used:          # + 1: the newline that joins payloads
                limit = True
                continue
            s = decode(tok)
            if s is not None and len(s) + 1 <= room - used:
                parts.append(s)
                used += len(s) + 1
        if parts:
            out.append((kind, "\n".join(parts)))
    inline, kinds, charged = _inline(text)
    if kinds:
        if charged > room - used:
            limit = True
        else:
            used += charged
            out.append(("+".join(sorted(kinds)), inline))
    return out, used, limit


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
    queue: list[tuple[str, int]] = [(canon, 0)]
    tags = "".join(chr(ord(c) - 0xE0000) for c in text if 0xE0020 <= ord(c) <= 0xE007E)
    if tags.strip():
        found.add("tag_chars")
        sub = canonical_text(tags, found)
        if add("decoded(tags)", sub):
            add_deleet(sub)
            queue.append((sub, 1))
    while queue:
        current, depth = queue.pop(0)
        decoded, used, limit = _decoded(current, room)
        if limit:
            found.add("decode_limit")
        if depth >= MAX_DEPTH:
            if decoded:
                found.add("decode_limit")
            continue
        room -= used
        for kind, payload in decoded:
            found.update(kind.split("+"))
            sub = canonical_text(payload, found)
            if add(f"decoded({kind})", sub):
                add_deleet(sub)
                queue.append((sub, depth + 1))
    return Canonical(canon, tuple(variants), frozenset(found))
