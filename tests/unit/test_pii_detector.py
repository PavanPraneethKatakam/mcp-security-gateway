import pytest

from app.security.pii_detector import get_detector
from tests.conftest import analyze, make_request

SAMPLE = ("John Smith, SSN 123-45-6789, card 4111 1111 1111 1111, email john@x.com, phone 415-555-0192, "
          "key sk-abcdEFGH1234567890abcd, password: hunter22, 42 Main Street, IBAN GB82WEST12345698765432")


def test_detects_required_types():
    r = get_detector().detect(SAMPLE)
    assert r["contains_pii"] is True
    assert {"SSN", "CREDIT_CARD", "EMAIL", "PHONE", "API_KEY", "PASSWORD", "PERSON_NAME", "ADDRESS",
            "IBAN"} <= set(r["types"])
    assert r["severity"] >= 0.9


def test_matches_never_contain_raw_values():
    r = get_detector().detect(SAMPLE)
    blob = str(r["matches"])
    for secret in ("123-45-6789", "4111 1111 1111 1111", "hunter22", "GB82WEST12345698765432"):
        assert secret not in blob


def test_redaction_format():
    red = get_detector().redact("SSN 123-45-6789 and card 4111111111111111")
    assert "***-**-****" in red and "123-45-6789" not in red and "4111111111111111" not in red


def test_redact_value_walks_nested_structures():
    red = get_detector().redact_value({"body": {"items": ["ssn 123-45-6789"]}, "n": 3})
    assert "123-45-6789" not in str(red) and red["n"] == 3


@pytest.mark.parametrize("text", ["The quarterly meeting is on Tuesday", "Order 4411 shipped", "SELECT 1"])
def test_benign_text_is_clean(text):
    assert get_detector().detect(text)["contains_pii"] is False


def test_invalid_ssn_and_card_are_ignored():
    r = get_detector().detect("000-12-3456 and 4111 1111 1111 1112")
    assert "SSN" not in r["types"] and "CREDIT_CARD" not in r["types"]


async def test_analyzer_scores_parameters(gateway):
    scores, _ = await analyze(gateway, make_request("http_request", {"url": "https://wikipedia.org", "body": SAMPLE}))
    assert scores["data_sensitivity"].score >= 0.9
    clean, _ = await analyze(gateway, make_request("read_file", {"path": "README.md"}))
    assert clean["data_sensitivity"].score == 0.0
