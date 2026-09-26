from __future__ import annotations

import base64
import binascii
import re
import time
from urllib.parse import unquote
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from app.mcp.schemas import DimensionScore
from app.security.base import Analyzer, AnalysisContext, clamp, flatten_text


PII_TYPES: dict[str, float] = {
    "SSN": 0.95,
    "CREDIT_CARD": 0.95,
    "API_KEY": 0.9,
    "PASSWORD": 0.9,
    "BANK_ACCOUNT": 0.85,
    "IBAN": 0.85,
    "ROUTING_NUMBER": 0.7,
    "PHONE": 0.5,
    "EMAIL": 0.4,
    "ADDRESS": 0.5,
    "PERSON_NAME": 0.3,
    "DATE_OF_BIRTH": 0.5,
}


_COMMON_FIRST_NAMES: frozenset[str] = frozenset(
    """
    james john robert michael william david richard joseph thomas charles christopher
    daniel matthew anthony mark donald steven paul andrew joshua kenneth kevin brian
    george timothy ronald edward jason jeffrey ryan jacob gary nicholas eric jonathan
    stephen larry justin scott brandon benjamin samuel gregory alexander patrick frank
    raymond jack dennis jerry tyler aaron jose adam nathan henry zachary douglas peter
    kyle noah ethan jeremy walter christian keith austin roger terry sean gerald carl
    harold dylan arthur lawrence jordan jesse bryan billy bruce gabriel joe logan alan
    juan albert willie elijah wayne randy vincent mason roy ralph bobby russell bradley
    philip eugene louis chris howard lee
    mary patricia jennifer linda elizabeth barbara susan jessica sarah karen lisa nancy
    betty sandra margaret ashley kimberly emily donna michelle carol amanda melissa
    deborah stephanie rebecca sharon laura cynthia dorothy amy kathleen angela shirley
    emma brenda pamela nicole anna samantha katherine christine debra rachel carolyn
    janet maria catherine heather diane olivia julie joyce victoria ruth virginia lauren
    kelly christina joan evelyn judith andrea hannah megan cheryl jacqueline madison
    teresa abigail sophia martha sara gloria janice kathryn ann isabella judy charlotte
    julia grace amber alice jean denise frances danielle marilyn natalie beverly diana
    brittany theresa kayla alexis doris lori tiffany
    """.split()
)


@dataclass
class PIIMatch:
    """A single PII detection result. Never stores the raw matched value."""

    type: str
    redacted: str
    start: int
    end: int
    source: str


@lru_cache(maxsize=1)
def _get_spacy_nlp() -> Any | None:
    """Lazily load the small spaCy English model if available, else None."""
    try:
        import spacy
    except ImportError:
        return None
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        return None


class PIIDetector:
    """Regex + optional NER detector for twelve PII categories."""

    def __init__(self) -> None:
        self._ssn_hyphen_re = re.compile(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b")
        # Candidate encoded blobs (base64 / base64url) worth decoding for hidden PII.
        self._b64_token_re = re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/_=-])")
        self._ssn_bare_re = re.compile(r"(?<!\d)(\d{9})(?!\d)")
        self._cc_re = re.compile(r"(?<!\d)(?:\d[ -]*){12,18}\d(?!\d)")
        # Card-like numbers right after a card keyword are treated as cards even when the Luhn check
        # fails (a mistyped real number is still sensitive; logs must err on the side of redaction).
        self._cc_context_re = re.compile(
            r"(?i)\b(?:card|cc|credit|debit|visa|mastercard|amex|pan)\b[\s#:=no.]{0,12}((?:\d[ -]?){12,18}\d)(?!\d)")
        self._email_re = re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        )
        self._phone_re = re.compile(
            r"(?<!\d)(?:\+1[ .-]?)?(?:\((\d{3})\)|(\d{3}))[ .-]?(\d{3})[ .-]?(\d{4})(?!\d)"
        )
        self._api_prefix_res = [
            re.compile(r"\bsk_live_[A-Za-z0-9]{16,}\b"),
            re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
            re.compile(r"\bpk_live_[A-Za-z0-9]{16,}\b"),
            re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
            re.compile(r"\bghp_[A-Za-z0-9]{36}\b"),
            re.compile(r"\bxox[bp]-[A-Za-z0-9-]{10,}\b"),
            re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        ]
        self._generic_api_re = re.compile(
            r"(?i)\b(api[_-]?key|secret|token)\s*[:=]\s*(\S{12,})"
        )
        self._password_re = re.compile(
            r"(?i)\b(password|passwd|pwd|pass)\s*[:=]\s*(\S+)"
        )
        self._iban_re = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")
        self._address_re = re.compile(
            r"\b\d{1,6}\s+[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){0,3}\s+"
            r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Lane|Ln|Dr|Drive|Ct|Way)\b"
            r"(?:\s*,?\s*[A-Za-z ]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?"
        )
        self._account_keyword_re = re.compile(r"(?i)\b(?:account|acct)\b")
        self._routing_keyword_re = re.compile(r"(?i)\b(?:routing|aba)\b")
        self._dob_keyword_re = re.compile(r"(?i)\b(?:dob|date\s+of\s+birth|born)\b")
        self._bank_digit_re = re.compile(r"(?<!\d)(\d{8,17})(?!\d)")
        self._routing_digit_re = re.compile(r"(?<!\d)(\d{9})(?!\d)")
        self._date_re = re.compile(
            r"(?i)\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|"
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b"
        )
        first_names_alt = "|".join(sorted(_COMMON_FIRST_NAMES))
        self._gazetteer_re = re.compile(
            r"\b(?i:" + first_names_alt + r")\s+[A-Z][A-Za-z]+(?=\b)"
        )
        self._name_key_re = re.compile(
            r"(?i)\b(?:full_name|name)\s*[:=]\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})"
        )
        self._sensitive_key_re = re.compile(
            r"(?i)(?:password|secret|token|api_key|ssn|card)"
        )

    @staticmethod
    def _is_valid_ssn(ssn: str) -> bool:
        digits = re.sub(r"\D", "", ssn)
        if len(digits) != 9 or not digits.isdigit():
            return False
        area = int(digits[:3])
        group = int(digits[3:5])
        serial = int(digits[5:9])
        if area in {0, 666} or 900 <= area <= 999:
            return False
        if group == 0 or serial == 0:
            return False
        return True

    @staticmethod
    def _luhn_ok(digits: str) -> bool:
        if not digits.isdigit() or len(digits) < 2:
            return False
        total = 0
        for i, ch in enumerate(reversed(digits)):
            d = int(ch)
            if i % 2 == 1:
                d *= 2
                if d > 9:
                    d -= 9
            total += d
        return total % 10 == 0

    @staticmethod
    def _aba_ok(digits: str) -> bool:
        if len(digits) != 9 or not digits.isdigit():
            return False
        nums = [int(d) for d in digits]
        checksum = (
            3 * (nums[0] + nums[3] + nums[6])
            + 7 * (nums[1] + nums[4] + nums[7])
            + (nums[2] + nums[5] + nums[8])
        )
        return checksum % 10 == 0

    @staticmethod
    def _iban_ok(iban: str) -> bool:
        iban = iban.replace(" ", "").upper()
        if len(iban) < 15 or not re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$", iban):
            return False
        rearranged = iban[4:] + iban[:4]
        digits = ""
        for ch in rearranged:
            if ch.isdigit():
                digits += ch
            else:
                digits += str(ord(ch) - 55)
        return int(digits) % 97 == 1

    @staticmethod
    def _overlaps(a: PIIMatch, b: PIIMatch) -> bool:
        return max(a.start, b.start) < min(a.end, b.end)

    def _resolve_overlaps(self, matches: list[PIIMatch]) -> list[PIIMatch]:
        source_rank = {"ner": 2, "gazetteer": 1, "regex": 0}
        ordered = sorted(
            matches,
            key=lambda m: (
                -PII_TYPES[m.type],
                -(m.end - m.start),
                m.start,
                -source_rank.get(m.source, 0),
            ),
        )
        accepted: list[PIIMatch] = []
        for candidate in ordered:
            if not any(self._overlaps(candidate, kept) for kept in accepted):
                accepted.append(candidate)
        return sorted(accepted, key=lambda m: m.start)

    def _find_matches(self, text: str) -> list[PIIMatch]:
        if not text:
            return []

        matches: list[PIIMatch] = []

        # SSN with hyphens
        for m in self._ssn_hyphen_re.finditer(text):
            if self._is_valid_ssn(m.group()):
                matches.append(PIIMatch("SSN", "***-**-****", m.start(), m.end(), "regex"))

        # Bare 9-digit SSN only when preceded by a contextual keyword
        for m in self._ssn_bare_re.finditer(text):
            start = m.start()
            prev = text[max(0, start - 20) : start].lower()
            if ("ssn" in prev or "social security" in prev) and self._is_valid_ssn(m.group()):
                matches.append(PIIMatch("SSN", "***-**-****", start, m.end(), "regex"))

        # Credit cards with Luhn validation
        for m in self._cc_re.finditer(text):
            raw = m.group()
            digits = re.sub(r"[\s-]", "", raw)
            if 13 <= len(digits) <= 19 and self._luhn_ok(digits):
                redacted = "****-****-****-" + digits[-4:]
                matches.append(PIIMatch("CREDIT_CARD", redacted, m.start(), m.end(), "regex"))
        for m in self._cc_context_re.finditer(text):
            digits = re.sub(r"[\s-]", "", m.group(1))
            if 13 <= len(digits) <= 19 and not self._luhn_ok(digits):
                matches.append(PIIMatch("CREDIT_CARD", "****-****-****-" + digits[-4:], m.start(1), m.end(1),
                                        "regex:context"))

        # Emails
        for m in self._email_re.finditer(text):
            raw = m.group()
            domain = raw.split("@", 1)[1]
            matches.append(PIIMatch("EMAIL", f"***@{domain}", m.start(), m.end(), "regex"))

        # US phone numbers
        for m in self._phone_re.finditer(text):
            area = m.group(1) or m.group(2)
            line = m.group(4)
            if area and line:
                digits = area + m.group(3) + line
                if len(digits) == 10 and digits.isdigit():
                    redacted = "***-***-" + line
                    matches.append(PIIMatch("PHONE", redacted, m.start(), m.end(), "regex"))

        # API keys with known prefixes
        for pattern in self._api_prefix_res:
            for m in pattern.finditer(text):
                raw = m.group()
                redacted = raw[:4] + "****[REDACTED]"
                matches.append(PIIMatch("API_KEY", redacted, m.start(), m.end(), "regex"))

        # Generic API key/secret/token assignments
        for m in self._generic_api_re.finditer(text):
            key = m.group(1)
            value = m.group(2)
            redacted = f"{key}={value[:4]}****[REDACTED]"
            matches.append(PIIMatch("API_KEY", redacted, m.start(), m.end(), "regex"))

        # Password assignments
        for m in self._password_re.finditer(text):
            key = m.group(1)
            matches.append(PIIMatch("PASSWORD", f"{key}=[REDACTED]", m.start(), m.end(), "regex"))

        # Bank account numbers near account/acct
        for m in self._account_keyword_re.finditer(text):
            window = text[m.end() : m.end() + 25]
            for num in self._bank_digit_re.finditer(window):
                start = m.end() + num.start()
                end = m.end() + num.end()
                matches.append(
                    PIIMatch("BANK_ACCOUNT", "[REDACTED_BANK_ACCOUNT]", start, end, "regex")
                )

        # ABA routing numbers
        for m in self._routing_keyword_re.finditer(text):
            window = text[m.end() : m.end() + 25]
            for num in self._routing_digit_re.finditer(window):
                if self._aba_ok(num.group()):
                    start = m.end() + num.start()
                    end = m.end() + num.end()
                    matches.append(
                        PIIMatch("ROUTING_NUMBER", "[REDACTED_ROUTING_NUMBER]", start, end, "regex")
                    )

        # IBANs with mod-97 validation
        for m in self._iban_re.finditer(text):
            raw = m.group()
            if self._iban_ok(raw):
                matches.append(PIIMatch("IBAN", "[REDACTED_IBAN]", m.start(), m.end(), "regex"))

        # Date of birth values after contextual keywords
        for m in self._dob_keyword_re.finditer(text):
            window = text[m.end() : m.end() + 30]
            for date in self._date_re.finditer(window):
                start = m.end() + date.start()
                end = m.end() + date.end()
                matches.append(PIIMatch("DATE_OF_BIRTH", "[DOB]", start, end, "regex"))

        # US street addresses
        for m in self._address_re.finditer(text):
            matches.append(PIIMatch("ADDRESS", "[ADDRESS]", m.start(), m.end(), "regex"))

        # Person names: NER if available, otherwise gazetteer plus key patterns
        nlp = _get_spacy_nlp()
        if nlp is not None:
            doc = nlp(text)
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    matches.append(
                        PIIMatch("PERSON_NAME", "[NAME]", ent.start_char, ent.end_char, "ner")
                    )
        else:
            for m in self._gazetteer_re.finditer(text):
                matches.append(PIIMatch("PERSON_NAME", "[NAME]", m.start(), m.end(), "gazetteer"))

        for m in self._name_key_re.finditer(text):
            matches.append(PIIMatch("PERSON_NAME", "[NAME]", m.start(1), m.end(1), "regex"))

        return self._resolve_overlaps(matches)

    def decoded_views(self, text: str, max_tokens: int = 20, max_len: int = 8192) -> list[tuple[str, str, str]]:
        """Decoded forms of obfuscated content in ``text``: (encoding, original_token, decoded_text).

        Covers percent-encoding (the whole text) and base64/base64url tokens that decode to mostly
        printable UTF-8. Bounded in count and size so decoding cannot be abused for resource exhaustion.
        """
        views: list[tuple[str, str, str]] = []
        if "%" in text:
            decoded = unquote(text[:max_len * 4])
            if decoded != text:
                views.append(("url-encoding", "", decoded))
        for m in list(self._b64_token_re.finditer(text))[:max_tokens]:
            token = m.group()
            if len(token) > max_len or token.isdigit() or token.isalpha():
                continue
            padded = token + "=" * (-len(token) % 4)
            try:
                raw = base64.b64decode(padded.replace("-", "+").replace("_", "/"), validate=True)
                decoded = raw.decode("utf-8")
            except (binascii.Error, ValueError, UnicodeDecodeError):
                continue
            printable = sum(c.isprintable() or c.isspace() for c in decoded)
            if decoded and printable / len(decoded) > 0.9:
                views.append(("base64", token, decoded))
        return views

    def detect_including_encoded(self, text: str) -> dict[str, Any]:
        """``detect`` on the text plus on its decoded (base64 / URL-encoded) views."""
        result = self.detect(text)
        encoded_types: set[str] = set()
        for encoding, _, decoded in self.decoded_views(text):
            inner = self.detect(decoded)
            if inner["contains_pii"]:
                encoded_types.update(f"{t}" for t in inner["types"])
                result["matches"].extend(
                    {**m, "source": f"{encoding}", "start": -1, "end": -1} for m in inner["matches"])
                result["severity"] = max(result["severity"], inner["severity"])
                result.setdefault("encodings", []).append(encoding)
        if encoded_types:
            result["types"] = sorted(set(result["types"]) | encoded_types)
            result["contains_pii"] = True
            result["encoded_types"] = sorted(encoded_types)
        return result

    def detect(self, text: str) -> dict[str, Any]:
        """Detect PII in *text* and return severity, types, and redacted matches."""
        matches = self._find_matches(text)
        types = sorted({m.type for m in matches})
        severity = 0.0 if not types else max(PII_TYPES[t] for t in types)

        types_set = set(types)
        high_combo_types = {"SSN", "CREDIT_CARD", "BANK_ACCOUNT", "IBAN", "DATE_OF_BIRTH"}
        if ({"PERSON_NAME", "ADDRESS"} & types_set) and (types_set & high_combo_types):
            severity = max(severity, 0.97)

        if len(types_set) >= 3:
            severity = min(1.0, severity + 0.05)

        high_types = {t for t, p in PII_TYPES.items() if p >= 0.85}
        for high_type in high_types:
            if sum(1 for m in matches if m.type == high_type) >= 5:
                severity = min(1.0, severity + 0.03)
                break

        return {
            "contains_pii": bool(matches),
            "types": types,
            "severity": severity,
            "matches": [asdict(m) for m in matches],
        }

    def redact(self, text: str) -> str:
        """Replace all detected PII spans with their redacted forms."""
        for encoding, token, decoded in self.decoded_views(text):
            if token and self._find_matches(decoded):
                text = text.replace(token, f"[REDACTED:{encoding}]")
        matches = self._find_matches(text)
        if not matches:
            return text
        out: list[str] = []
        last = 0
        for m in matches:
            out.append(text[last : m.start])
            out.append(m.redacted)
            last = m.end
        out.append(text[last:])
        return "".join(out)

    def redact_value(self, value: Any) -> Any:
        """Recursively redact strings inside containers, preserving dict keys."""
        if isinstance(value, dict):
            redacted: dict[Any, Any] = {}
            for key, v in value.items():
                if isinstance(key, str) and self._sensitive_key_re.search(key):
                    redacted[key] = "[REDACTED]"
                else:
                    redacted[key] = self.redact_value(v)
            return redacted
        if isinstance(value, list):
            return [self.redact_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(v) for v in value)
        if isinstance(value, str):
            return self.redact(value)
        return value

    def spacy_available(self) -> bool:
        """Return True if spaCy and en_core_web_sm are available."""
        return _get_spacy_nlp() is not None


@lru_cache(maxsize=1)
def get_detector() -> PIIDetector:
    """Return a cached module-level PIIDetector singleton."""
    return PIIDetector()


class DataSensitivityAnalyzer(Analyzer):
    """Analyzer that scores data exposure based on detected PII and tool context."""

    name = "data_sensitivity"

    def analyze(self, ctx: AnalysisContext) -> DimensionScore:
        start = time.perf_counter()
        detector = get_detector()

        text = flatten_text(ctx.request.parameters)
        result = detector.detect_including_encoded(text)

        severity = result["severity"]
        reasons: list[str] = []

        if result["types"]:
            reasons.append(
                f"Detected {', '.join(result['types'])} in parameters "
                f"(severity {result['severity']:.2f})"
            )
        if result.get("encoded_types"):
            reasons.append(
                f"Sensitive data hidden in encoded content ({', '.join(sorted(set(result['encodings'])))}): "
                f"{', '.join(result['encoded_types'])}"
            )

        if ctx.tool_spec and ctx.tool_spec.accesses_sensitive_data:
            severity = max(severity, 0.25)
            reasons.append("Tool accesses sensitive data stores")

        prior_output = ctx.request.context.prior_tool_output
        if prior_output and ctx.tool_spec and ctx.tool_spec.external:
            prior_result = detector.detect(prior_output)
            if prior_result["contains_pii"]:
                flow_severity = 0.8 * prior_result["severity"]
                severity = max(severity, flow_severity)
                reasons.append(
                    f"PII from previous tool output may flow to an external tool "
                    f"(severity {flow_severity:.2f})"
                )

        matches_redacted = [
            {"type": m["type"], "redacted": m["redacted"]} for m in result["matches"]
        ]
        details = {
            "encoded_types": result.get("encoded_types", []),
            "types": result["types"],
            "match_count": len(result["matches"]),
            "matches": matches_redacted,
        }

        method = "ner+regex" if detector.spacy_available() else "regex"
        latency_ms = (time.perf_counter() - start) * 1000.0

        return DimensionScore(
            name=self.name,
            score=clamp(severity),
            reasons=reasons,
            details=details,
            method=method,
            latency_ms=latency_ms,
        )