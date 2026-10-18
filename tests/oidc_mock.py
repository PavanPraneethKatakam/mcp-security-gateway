"""In-process OpenID provider for tests: RSA keys, discovery, JWKS and token minting. No network."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm


class MockIdP:
    def __init__(self, issuer: str = "https://idp.test", audience: str = "gateway-console") -> None:
        self.issuer, self.audience = issuer, audience
        self.keys: dict[str, Any] = {}
        self.calls: list[str] = []
        self.down = False
        self.current = self.rotate()

    def rotate(self) -> str:
        kid = uuid.uuid4().hex[:8]
        self.keys[kid] = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.current = kid
        return kid

    def jwks(self) -> dict[str, Any]:
        out = []
        for kid, key in self.keys.items():
            jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
            jwk.update(kid=kid, use="sig", alg="RS256")
            out.append(jwk)
        return {"keys": out}

    def fetch(self, url: str) -> dict[str, Any]:
        self.calls.append(url)
        if self.down:
            raise OSError("identity provider unreachable")
        if url == f"{self.issuer}/.well-known/openid-configuration":
            return {"issuer": self.issuer, "jwks_uri": f"{self.issuer}/jwks"}
        if url == f"{self.issuer}/jwks":
            return self.jwks()
        raise OSError(f"unexpected url {url}")

    def mint(self, kid: str | None = None, alg: str = "RS256", key: Any = None,
             headers: dict[str, Any] | None = None, **overrides: Any) -> str:
        now = int(time.time())
        claims = {"iss": self.issuer, "aud": self.audience, "sub": "user-1", "email": "alice@example.com", "email_verified": True,
                  "groups": ["gateway-operators"], "iat": now, "nbf": now, "exp": now + 300}
        claims.update(overrides)
        claims = {k: v for k, v in claims.items() if v is not None}
        kid = kid or self.current
        signing_key = key if key is not None else self.keys[kid]
        return jwt.encode(claims, signing_key, algorithm=alg, headers={"kid": kid, **(headers or {})})
