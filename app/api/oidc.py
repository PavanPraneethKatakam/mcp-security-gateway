"""OpenID Connect ID-token verification (the gateway never trusts an identity header).

Signature: JWKS from the provider (discovery), cached; an unknown ``kid`` refreshes the set at most once per
``refresh_interval`` so forged key ids cannot make the gateway hammer the provider. Only asymmetric algorithms are
accepted (``none`` and HMAC algorithms are rejected before any key is chosen, which rules out key confusion).
Claims: issuer, audience, exp/nbf/iat with leeway, sub, maximum token age.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jwt

ALLOWED_ALGS = ("RS256", "ES256", "PS256")
MAX_JWT_CHARS = 8192
MAX_DOC_BYTES = 1_000_000


class OIDCError(Exception):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass(frozen=True)
class OIDCIdentity:
    subject: str
    email: str | None
    groups: tuple[str, ...]


def _b64json(segment: str) -> Any:
    pad = "=" * (-len(segment) % 4)
    return json.loads(base64.urlsafe_b64decode(segment + pad))


def looks_like_jwt(token: str) -> bool:
    """Three base64url segments whose first decodes to a JSON object with ``alg``."""
    if len(token) > MAX_JWT_CHARS or token.count(".") != 2:
        return False
    head = token.split(".", 1)[0]
    if not head or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" for c in head):
        return False
    try:
        header = _b64json(head)
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(header, dict) and "alg" in header


def _fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=5) as resp:          # noqa: S310 - URL comes from configuration
        body = resp.read(MAX_DOC_BYTES + 1)
    if len(body) > MAX_DOC_BYTES:
        raise OSError("identity provider document too large")
    data = json.loads(body)
    if not isinstance(data, dict):
        raise OSError("identity provider document is not an object")
    return data


class OIDCVerifier:
    def __init__(self, issuer: str, audience: str, *, jwks_uri: str | None = None,
                 fetch_json: Callable[[str], dict[str, Any]] | None = None,
                 allowed_algs: tuple[str, ...] = ALLOWED_ALGS, leeway: int = 60, max_token_age: int = 3600,
                 groups_claim: str = "groups", refresh_interval: float = 60.0,
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        self.issuer, self.audience = issuer.rstrip("/"), audience
        self.jwks_uri = jwks_uri
        self.fetch = fetch_json or _fetch_json
        self.algs, self.leeway, self.max_age = allowed_algs, leeway, max_token_age
        self.groups_claim, self.refresh_interval, self.mono = groups_claim, refresh_interval, monotonic
        self._keys: dict[str, Any] = {}
        self._last_refresh: float | None = None

    def _refresh(self) -> None:
        self._last_refresh = self.mono()
        try:
            uri = self.jwks_uri
            if uri is None:
                doc = self.fetch(f"{self.issuer}/.well-known/openid-configuration")
                if str(doc.get("issuer", "")).rstrip("/") != self.issuer:
                    raise OSError("discovery issuer does not match the configured issuer")
                uri = str(doc["jwks_uri"])
                self.jwks_uri = uri                      # discovery once; later refreshes fetch only the JWKS
            keys = jwt.PyJWKSet.from_dict(self.fetch(uri)).keys
            self._keys = {k.key_id: k for k in keys if k.key_id}
        except (OSError, KeyError, ValueError, jwt.PyJWKSetError) as exc:
            if not self._keys:
                raise OIDCError(503, "identity provider unavailable") from exc

    def _key(self, kid: str) -> Any:
        if kid not in self._keys and (self._last_refresh is None
                                      or self.mono() - self._last_refresh >= self.refresh_interval):
            self._refresh()
        if kid not in self._keys:
            raise OIDCError(401, "unknown signing key")
        return self._keys[kid]

    def verify(self, token: str) -> OIDCIdentity:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise OIDCError(401, "malformed token") from exc
        alg = header.get("alg")
        if alg not in self.algs:
            raise OIDCError(401, "token algorithm not allowed")
        kid = header.get("kid")
        if not kid or not isinstance(kid, str):
            raise OIDCError(401, "token has no kid")
        key = self._key(kid)
        try:
            claims = jwt.decode(token, key=key.key, algorithms=[alg], audience=self.audience, issuer=self.issuer,
                                leeway=self.leeway, options={"require": ["exp", "iat", "iss", "aud", "sub"]})
        except jwt.ExpiredSignatureError as exc:
            raise OIDCError(401, "token expired") from exc
        except jwt.ImmatureSignatureError as exc:
            raise OIDCError(401, "token not yet valid") from exc
        except jwt.InvalidIssuerError as exc:
            raise OIDCError(401, "wrong issuer") from exc
        except jwt.InvalidAudienceError as exc:
            raise OIDCError(401, "wrong audience") from exc
        except jwt.MissingRequiredClaimError as exc:
            raise OIDCError(401, f"missing claim {exc.claim}") from exc
        except jwt.InvalidSignatureError as exc:
            raise OIDCError(401, "bad signature") from exc
        except jwt.PyJWTError as exc:
            raise OIDCError(401, "invalid token") from exc
        if time.time() - float(claims["iat"]) > self.max_age + self.leeway:
            raise OIDCError(401, "token too old")
        sub = claims.get("sub")
        if not isinstance(sub, str) or not sub:
            raise OIDCError(401, "missing claim sub")
        groups = claims.get(self.groups_claim)
        groups_t = tuple(g for g in groups if isinstance(g, str)) if isinstance(groups, list) else ()
        # Only an e-mail the provider has verified counts (many IdPs let users edit their e-mail); otherwise the
        # person is identified and named by ``sub`` alone.
        email = claims.get("email") if isinstance(claims.get("email"), str) and claims.get("email_verified") is True \
            else None
        return OIDCIdentity(sub, email, groups_t)
