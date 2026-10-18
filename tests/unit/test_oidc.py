from __future__ import annotations

import base64
import json
import time

import pytest
from cryptography.hazmat.primitives import serialization

from app.api.oidc import OIDCError, OIDCVerifier, looks_like_jwt
from tests.oidc_mock import MockIdP


class Mono:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def idp():
    return MockIdP()


@pytest.fixture
def mono():
    return Mono()


@pytest.fixture
def verifier(idp, mono):
    return OIDCVerifier(idp.issuer, idp.audience, fetch_json=idp.fetch, monotonic=mono)


def b64(obj) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")


def test_valid_token(verifier, idp):
    ident = verifier.verify(idp.mint())
    assert (ident.subject, ident.email, ident.groups) == ("user-1", "alice@example.com", ("gateway-operators",))


@pytest.mark.parametrize("overrides,needle", [
    ({"exp": int(time.time()) - 120}, "expired"),
    ({"nbf": int(time.time()) + 600}, "not yet valid"),
    ({"iss": "https://evil.test"}, "issuer"),
    ({"aud": "other-client"}, "audience"),
    ({"sub": None}, "sub"),
    ({"iat": int(time.time()) - 7200, "exp": int(time.time()) + 300}, "too old"),
])
def test_invalid_claims_are_rejected(verifier, idp, overrides, needle):
    with pytest.raises(OIDCError, match=needle) as err:
        verifier.verify(idp.mint(**overrides))
    assert err.value.status == 401


def test_alg_none_is_rejected(verifier):
    token = b64({"alg": "none", "kid": "x", "typ": "JWT"}) + "." + b64({"sub": "x"}) + "."
    with pytest.raises(OIDCError, match="algorithm"):
        verifier.verify(token)


def test_hs256_signed_with_the_public_key_is_rejected(verifier, idp):
    pub = idp.keys[idp.current].public_key().public_bytes(serialization.Encoding.PEM,
                                                           serialization.PublicFormat.SubjectPublicKeyInfo)
    header = b64({"alg": "HS256", "kid": idp.current, "typ": "JWT"})
    import hashlib
    import hmac
    payload = b64({"iss": idp.issuer, "aud": idp.audience, "sub": "attacker", "exp": int(time.time()) + 300,
                   "iat": int(time.time())})
    sig = base64.urlsafe_b64encode(hmac.new(pub, f"{header}.{payload}".encode(), hashlib.sha256).digest())
    with pytest.raises(OIDCError, match="algorithm"):
        verifier.verify(f"{header}.{payload}.{sig.decode().rstrip('=')}")


def test_missing_kid_is_rejected(verifier, idp):
    token = idp.mint()
    header, rest = token.split(".", 1)
    with pytest.raises(OIDCError, match="kid"):
        verifier.verify(b64({"alg": "RS256", "typ": "JWT"}) + "." + rest)


def test_forged_signature_is_rejected(verifier, idp):
    other = MockIdP()
    forged = other.mint(kid=idp.current, key=other.keys[other.current])
    with pytest.raises(OIDCError, match="signature"):
        verifier.verify(forged)


def test_unknown_kid_refreshes_at_most_once_per_interval(verifier, idp, mono):
    verifier.verify(idp.mint())                             # initial fetch (discovery + JWKS)
    mono.t += 61                                            # past the refresh interval
    before = len(idp.calls)
    for _ in range(5):
        with pytest.raises(OIDCError, match="unknown signing key"):
            verifier.verify(idp.mint(kid="nope", key=idp.keys[idp.current]))
    assert len(idp.calls) - before == 1                     # one JWKS refresh, not five
    new_kid = idp.rotate()
    with pytest.raises(OIDCError, match="unknown signing key"):
        verifier.verify(idp.mint(kid=new_kid))              # still inside the interval
    mono.t += 61
    assert verifier.verify(idp.mint(kid=new_kid)).subject == "user-1"


def test_jwks_outage_fails_closed_without_cache_and_uses_cache_with_it(idp, mono):
    cold = OIDCVerifier(idp.issuer, idp.audience, fetch_json=idp.fetch, monotonic=mono)
    idp.down = True
    with pytest.raises(OIDCError) as err:
        cold.verify(idp.mint())
    assert err.value.status == 503
    idp.down = False
    warm = OIDCVerifier(idp.issuer, idp.audience, fetch_json=idp.fetch, monotonic=mono)
    warm.verify(idp.mint())
    idp.down = True
    assert warm.verify(idp.mint()).subject == "user-1"


def test_discovery_issuer_mismatch_is_rejected(idp, mono):
    def lying(url):
        doc = idp.fetch(url)
        return {**doc, "issuer": "https://evil.test"} if url.endswith("openid-configuration") else doc
    v = OIDCVerifier(idp.issuer, idp.audience, fetch_json=lying, monotonic=mono)
    with pytest.raises(OIDCError):
        v.verify(idp.mint())


@pytest.mark.parametrize("token,expected", [
    ("abc.def.ghi", True), ("operator-key-0123456789abcdef", False), ("a.b", False),
    ("x" * 9000 + ".a.b", False), ("not base64!.a.b", False),
])
def test_jwt_shape_detection(token, expected, idp):
    if expected:
        token = idp.mint()
    assert looks_like_jwt(token) is expected


def test_garbage_jwt_is_a_401(verifier):
    with pytest.raises(OIDCError) as err:
        verifier.verify(b64({"alg": "RS256", "kid": "k"}) + ".!!!.###")
    assert err.value.status == 401


@pytest.mark.parametrize("verified", [False, None, "true"])
def test_unverified_email_is_not_used(verifier, idp, verified):
    """An e-mail the IdP has not verified (often user-editable) must not become an identity."""
    ident = verifier.verify(idp.mint(email_verified=verified))
    assert ident.email is None and ident.subject == "user-1"
