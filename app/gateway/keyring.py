"""Approval keyring: the first key signs and encrypts new records; every key still verifies and decrypts.

Key derivation is unchanged from the single-secret design, so a record created under GATEWAY_APPROVAL_SECRET keeps
verifying when that secret becomes keyring entry "default".
"""

from __future__ import annotations

import base64
import hashlib
import re
from dataclasses import dataclass

from cryptography.fernet import Fernet, MultiFernet

KID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")
MIN_SECRET_CHARS = 32
DEFAULT_KID = "default"


@dataclass(frozen=True)
class Keyring:
    entries: tuple[tuple[str, str], ...]          # (kid, secret), current first

    @classmethod
    def parse(cls, spec: str) -> "Keyring":
        entries: list[tuple[str, str]] = []
        for item in [x.strip() for x in (spec or "").split(",") if x.strip()]:
            kid, sep, secret = item.partition(":")
            if not sep or not KID_RE.match(kid):
                raise ValueError("approval keyring entries must be kid:secret (kid: 1-32 of A-Z a-z 0-9 _ . -)")
            if len(secret) < MIN_SECRET_CHARS:
                raise ValueError(f"approval secret {kid!r} must be at least {MIN_SECRET_CHARS} characters")
            entries.append((kid, secret))
        if not entries:
            raise ValueError("approval keyring is empty")
        kids = [k for k, _ in entries]
        if len(set(kids)) != len(kids):
            raise ValueError("approval keyring kids must be unique")
        return cls(tuple(entries))

    @classmethod
    def single(cls, secret: str) -> "Keyring":
        return cls(((DEFAULT_KID, secret),))

    @classmethod
    def coerce(cls, value: "Keyring | str") -> "Keyring":
        return value if isinstance(value, Keyring) else cls.single(value)

    @property
    def current_kid(self) -> str:
        return self.entries[0][0]

    @property
    def kids(self) -> tuple[str, ...]:
        return tuple(k for k, _ in self.entries)

    def _secret(self, kid: str) -> str | None:
        return next((s for k, s in self.entries if k == kid), None)

    def hmac_key(self, kid: str | None) -> bytes | None:
        secret = self._secret(kid) if kid else None
        return hashlib.sha256(("approval-hmac:" + secret).encode()).digest() if secret else None

    def multifernet(self) -> MultiFernet:
        return MultiFernet([
            Fernet(base64.urlsafe_b64encode(hashlib.sha256(("approval-store:" + s).encode()).digest()))
            for _, s in self.entries])
