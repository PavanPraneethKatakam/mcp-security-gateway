# Identity & Secrets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Per-person sign-in through any OIDC provider with cryptographic verification in the gateway, separation of
duties for approvals (no self-approval, two approvers for high-risk tools), and zero-downtime rotation of every secret.

**Architecture:** `app/api/oidc.py` verifies ID tokens against the provider's JWKS; `Authenticator` routes JWT-shaped
bearer tokens there and everything else to the existing API-key path, and hot-reloads the key file. An approval
`Keyring` (current + previous keys) replaces the single approval secret in `ApprovalManager` and the state stores.
Approval records gain submitter identities, a required-approvals count and an HMAC-protected approver list; the
second approval of a two-person tool is a compare-and-set in every state backend. OIDC is an opt-in deployment
overlay (oauth2-proxy + Caddy `forward_auth`), so the existing Basic-Auth production stack keeps working.

**Tech Stack:** Python 3.12, FastAPI, PyJWT[crypto] 2.x (already in `requirements.lock`), cryptography (Fernet /
MultiFernet), SQLite, Redis, Caddy 2, oauth2-proxy 7, Keycloak (test profile only).

**Spec:** `docs/superpowers/specs/2026-10-17-identity-secrets-design.md`

## Global Constraints

- Branch `feature/identity-secrets`; `master` and tag `v1.0-presentation` untouched; use `.venv/bin/python`.
- OIDC algorithms: only `RS256`, `ES256`, `PS256`; `none` and every `HS*` rejected; `kid` required; leeway 60 s;
  unknown-`kid` JWKS refresh at most once per 60 s; JWKS outage with empty cache -> 503, with cache -> cached keys.
- Claims: `iss` exact, `aud` contains the client id, `exp`/`nbf`/`iat`, `sub` required, token age <= `max_token_age_seconds` (default 3600).
- A JWT-shaped bearer token is never retried as an API key; OIDC principals never get the `agent` role.
- No self-approval; `approvals.two_person_tools: [shell_command, database_update, export_data]`; any deny ends the record.
- Approval secrets >= 32 characters, kids unique, first entry current; `GATEWAY_APPROVAL_SECRET` = single-entry keyring kid `default`.
- API-key file re-read at most every 5 s; a parse error keeps the previous keys (fail safe); expiry warning 14 days.
- Never log or audit secret material or tokens.
- The 1,000-trace gateway evaluation decisions stay identical to `master` (D does not touch scoring).

## Review Focus

- A real IdP ID token is longer than the current 512-character bearer limit - JWTs up to 8 KB must be accepted, API keys keep the 512 limit; pinned in Task 4.
- An operator who is offline when a two-person call is held: the record expires and the agent sees the expiry, nothing executes; pinned in Task 5 (expiry between approvals).
- Upgrading a running deployment from `GATEWAY_APPROVAL_SECRET` to a keyring while approvals are pending: those approvals still verify and decrypt; pinned in Task 1 (legacy record test).
- The current Basic-Auth production stack (Azure/presentation) after merge: separation-of-duties rules inactive unless OIDC is configured, console flow unchanged; pinned in Task 5 (`separation_of_duties: oidc` test).
- A hand-edited API-key file with a typo on a live server: the gateway keeps serving the previous keys and records `config_reload_failed`; pinned in Task 2.

---

## File Structure

| File | Responsibility |
|---|---|
| `app/gateway/keyring.py` (new) | `Keyring`: parse `kid:secret` lists, derive HMAC and Fernet keys, `MultiFernet`. |
| `app/gateway/state.py` | Stores take a `Keyring`; `transition(..., guard=, mutate=)`; new `update_pending`. |
| `app/gateway/approval.py` | `key_id` on records, verify with the record's key, approver list + MAC, `add_partial`. |
| `app/gateway/factory.py` | `approval_keyring(settings)`; refuse to start when pending records use a missing kid. |
| `app/api/oidc.py` (new) | `OIDCVerifier`, `OIDCIdentity`, `OIDCError`. |
| `app/api/auth.py` | JWT routing, `Principal.subject/email/owner/identities`, key `not_before`/`owner`, hot reload, expiry warnings. |
| `app/config.py` | Settings `approval_secrets`, `approval_allow_orphaned`, `oidc_*`; policy `identity:` and `approvals:` fields. |
| `app/gateway/gateway.py`, `app/main.py` | Submitter identities into approvals; separation-of-duties checks; HTTP mapping. |
| `app/mcp/schemas.py` | `ApprovalRecord.key_id/submitter/submitter_ids/required_approvals/approvals/approvals_mac`. |
| `scripts/rotate_secret.py` (new) | Approval keyring add/retire/check; API-key add/retire in the key file. |
| `deploy/production/docker-compose.oidc.yml`, `Caddyfile.oidc`, `keycloak/realm-gateway.json` (new) | Opt-in OIDC overlay and Keycloak test IdP. |
| `deploy/production/docker-compose.prod.yml`, `make_secrets.py`, `verify.py` | Redis ACL user with rotatable passwords; OIDC checks. |
| `tests/oidc_mock.py` (new) | In-process mock IdP (keys, JWKS, discovery, token minting). |
| `docs/operations-rotation.md` (new), `docs/security-model.md`, `docs/deployment.md`, `README.md`, `reports/identity_check.md` (new) | Runbook and evidence. |

---

### Task 0: Spec refinements from planning

**Files:** Modify `docs/superpowers/specs/2026-10-17-identity-secrets-design.md`

- [ ] **Step 1: Edit the spec**
  - §4.2: issuer, audience and (optional) `jwks_uri` come from Settings (`GATEWAY_OIDC_ISSUER`, `GATEWAY_OIDC_AUDIENCE`, `GATEWAY_OIDC_JWKS_URI`); OIDC is enabled iff `GATEWAY_OIDC_ISSUER` is set. The policy `identity.oidc` section keeps `groups_claim`, `role_map`, `max_token_age_seconds`, `require_for_approvals`. Reason: issuer URLs are per deployment; one `policy.yaml` serves every deployment.
  - §4.4: OIDC is an opt-in overlay (`docker-compose.oidc.yml` + `Caddyfile.oidc`); the Basic-Auth stack stays available unchanged (it is what the Azure/presentation deployment runs).
  - §5.2: add `approvals.separation_of_duties: oidc | always | off` (shipped `oidc`): the self-approval and two-person rules apply when OIDC is configured (`oidc`), always, or never. Self-approval compares identities: OIDC `sub:`/`email:`, key owner, and API-key name `key:<name>`. Reason: the Basic-Auth console uses one service key for submitting scenarios and approving, which the rules would otherwise lock out.
  - §5.1: `ApprovalRecord.approvals` entries are `{"principal", "ids", "at"}` dicts (`ids` = the approver's identities, used for duplicate detection).
  - §6.3: Redis password rotation = ACL dual password + restart of the gateway container (single-VM stack; rolling restart with several replicas avoids the blip). The gateway does not re-read the Redis URL at runtime.
  - §6.4: the offline CLI cannot write to the audit log; the gateway audits `approval_keyring_loaded` (kids only) at startup, `api_keys_reloaded` / `config_reload_failed` on reload and `credential_expiring`; the CLI prints the change it made.
  - Policy version bump to `2026.10-3` (new `identity` section and `approvals` fields).

- [ ] **Step 2: Record the suite baseline**

Run: `.venv/bin/python -m pytest -q 2>&1 | tail -1`
Expected: `703 passed, 3 xfailed` (master after C). Note the number in the commit message.

- [ ] **Step 3: Commit**

```bash
git add docs/superpowers/specs/2026-10-17-identity-secrets-design.md docs/superpowers/plans/2026-10-17-identity-secrets.md
git commit -m "Identity & secrets: plan and spec refinements (OIDC settings from env, opt-in overlay, separation_of_duties mode)

"
```

---

### Task 1: Approval keyring

**Files:**
- Create: `app/gateway/keyring.py`, `tests/unit/test_keyring.py`
- Modify: `app/gateway/state.py` (`_fernet`, `StateStore.__init__`, `build_state_store`), `app/gateway/approval.py` (`ApprovalManager.__init__`, `request_hash`, `verify_hash`, `create`), `app/gateway/factory.py` (`approval_secret`), `app/gateway/gateway.py` (the `verify_hash` call in `_revalidate`), `app/config.py` (Settings), `app/mcp/schemas.py` (`ApprovalRecord.key_id`)

**Interfaces:**
- Produces: `Keyring.parse(spec) -> Keyring`, `Keyring.single(secret) -> Keyring`, `.current_kid`, `.kids`,
  `.hmac_key(kid: str | None) -> bytes | None` (None kid = `"default"`), `.multifernet() -> MultiFernet`;
  `ApprovalManager(state, ttl, keyring: Keyring | str, audit=None)`; `ApprovalManager.verify_hash(req, expected, kid) -> bool`;
  `approval_keyring(settings) -> Keyring`; `check_keyring(state, keyring, allow_orphaned) -> int` (pending records with a missing kid; raises unless allowed).

- [ ] **Step 1: Write the failing tests** (`tests/unit/test_keyring.py`)

```python
from __future__ import annotations

import pytest

from app.gateway.approval import ApprovalManager
from app.gateway.factory import check_keyring
from app.gateway.keyring import Keyring
from app.gateway.state import SQLiteStateStore
from tests.conftest import approval_test_policy, make_request

OLD, NEW = "o" * 40, "n" * 40


def _create(manager: ApprovalManager):
    req = make_request("http_request", {"url": "https://example.com", "method": "GET"})
    rec = manager.create(event_id="e1", request=req, redacted_params={}, risk_score=0.7, reasons=[],
                         policy=approval_test_policy())
    return req, rec


@pytest.mark.parametrize("spec,needle", [
    ("", "empty"), ("k1:" + "x" * 31, "at least 32"), ("k1:" + OLD + ",k1:" + NEW, "unique"),
    ("bad kid:" + OLD, "kid:secret"), (OLD, "kid:secret"),
])
def test_invalid_keyrings_are_rejected(spec, needle):
    with pytest.raises(ValueError, match=needle):
        Keyring.parse(spec)


def test_current_key_is_first_and_unknown_kid_has_no_key():
    ring = Keyring.parse(f"k1:{NEW},k0:{OLD}")
    assert ring.current_kid == "k1" and ring.kids == ("k1", "k0")
    assert ring.hmac_key("k0") and ring.hmac_key("zz") is None and ring.hmac_key(None) is None


def test_records_survive_rotation_and_fail_closed_after_retirement(tmp_path):
    db = tmp_path / "state.db"
    before = ApprovalManager(SQLiteStateStore(db, Keyring.parse(f"k0:{OLD}")), 900, Keyring.parse(f"k0:{OLD}"))
    req, rec = _create(before)
    assert rec.key_id == "k0"

    rotated_ring = Keyring.parse(f"k1:{NEW},k0:{OLD}")
    rotated = ApprovalManager(SQLiteStateStore(db, rotated_ring), 900, rotated_ring)
    assert rotated.verify_hash(req, rec.request_hash, rec.key_id)
    assert rotated.load_request(rec.approval_id) is not None
    _, fresh = _create(rotated)
    assert fresh.key_id == "k1"

    retired_ring = Keyring.parse(f"k1:{NEW}")
    retired = ApprovalManager(SQLiteStateStore(db, retired_ring), 900, retired_ring)
    assert not retired.verify_hash(req, rec.request_hash, rec.key_id)
    assert retired.load_request(rec.approval_id) is None


def test_legacy_single_secret_records_verify_after_upgrade(tmp_path):
    db = tmp_path / "state.db"
    legacy = ApprovalManager(SQLiteStateStore(db, OLD), 900, OLD)          # plain string = old behaviour
    req, rec = _create(legacy)
    assert rec.key_id == "default"
    ring = Keyring.parse(f"k1:{NEW},default:{OLD}")
    upgraded = ApprovalManager(SQLiteStateStore(db, ring), 900, ring)
    assert upgraded.verify_hash(req, rec.request_hash, rec.key_id)
    assert upgraded.load_request(rec.approval_id) is not None


def test_startup_refuses_pending_records_with_a_missing_kid(tmp_path):
    db = tmp_path / "state.db"
    ring0 = Keyring.parse(f"k0:{OLD}")
    _create(ApprovalManager(SQLiteStateStore(db, ring0), 900, ring0))
    ring1 = Keyring.parse(f"k1:{NEW}")
    store = SQLiteStateStore(db, ring1)
    with pytest.raises(RuntimeError, match="1 pending approval"):
        check_keyring(store, ring1, allow_orphaned=False)
    assert check_keyring(store, ring1, allow_orphaned=True) == 1
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/unit/test_keyring.py -q`
Expected: FAIL - `ModuleNotFoundError: No module named 'app.gateway.keyring'`.

- [ ] **Step 3: Implement `app/gateway/keyring.py`**

```python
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
```

Wire it in:
- `app/gateway/state.py`: delete `_fernet`; `StateStore.__init__(self, secret: "Keyring | str")` sets
  `self._crypto = Keyring.coerce(secret).multifernet()` (MultiFernet encrypts with the first key, decrypts with any).
  Type hints of `secret` parameters in the backends and `build_state_store` become `Keyring | str`.
- `app/mcp/schemas.py` `ApprovalRecord`: add `key_id: str | None = None` after `request_hash`.
- `app/gateway/approval.py`:

```python
    def __init__(self, state: StateStore, ttl_seconds: float, secret: "Keyring | str",
                 audit: AuditHook | None = None) -> None:
        self.state = state
        self.ttl = float(ttl_seconds)
        self.keyring = Keyring.coerce(secret)
        self._audit = audit or (lambda *a, **k: None)

    def request_hash(self, req: ToolCallRequest, kid: str | None = None) -> str:
        key = self.keyring.hmac_key(kid or self.keyring.current_kid)
        if key is None:
            raise ApprovalError(f"approval key {kid!r} is not in the keyring", 409, "unknown_key")
        return hmac.new(key, canonical_request(req).encode(), hashlib.sha256).hexdigest()

    def verify_hash(self, req: ToolCallRequest, expected: str, kid: str | None = None) -> bool:
        key = self.keyring.hmac_key(kid or DEFAULT_KID)
        if key is None:
            return False                                 # retired key: fail closed
        actual = hmac.new(key, canonical_request(req).encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(actual, expected)
```
  and in `create(...)` set `key_id=self.keyring.current_kid` on the record. Records without `key_id` (created before
  this change) verify with kid `default`.
- `app/gateway/gateway.py`: find the call with `grep -n "verify_hash" app/gateway/gateway.py` and pass `rec.key_id`
  as the third argument.
- `app/config.py` Settings, next to `approval_secret`:

```python
    # Rotatable approval keyring "kid:secret,kid:secret" (first = current). Overrides approval_secret.
    approval_secrets: str | None = None
    # Start even if pending approvals use a key that is no longer in the keyring (they then fail closed).
    approval_allow_orphaned: bool = False
```
- `app/gateway/factory.py`: replace `approval_secret` with

```python
def approval_keyring(settings: Settings) -> Keyring:
    """The approval keyring. Production requires an explicit value shared by all replicas."""
    if settings.approval_secrets:
        return Keyring.parse(settings.approval_secrets)
    if settings.approval_secret:
        if len(settings.approval_secret) < 32:
            raise RuntimeError("GATEWAY_APPROVAL_SECRET must be at least 32 characters")
        return Keyring.single(settings.approval_secret)
    if settings.is_production:
        raise RuntimeError("GATEWAY_APPROVAL_SECRETS (or GATEWAY_APPROVAL_SECRET) is required in production "
                           "(shared by all replicas)")
    return Keyring.single(_DEV_SECRET)


def approval_secret(settings: Settings) -> str:
    """Current approval secret (kept for callers that need the raw value)."""
    ring = approval_keyring(settings)
    return ring.entries[0][1]


def check_keyring(state: StateStore, keyring: Keyring, allow_orphaned: bool) -> int:
    """Count PENDING approvals whose key is missing from ``keyring``; refuse to start unless allowed."""
    orphans = [r for r in state.list_approvals()
               if r.status == ApprovalStatus.PENDING and (r.key_id or DEFAULT_KID) not in keyring.kids]
    if orphans and not allow_orphaned:
        kids = sorted({r.key_id or DEFAULT_KID for r in orphans})
        raise RuntimeError(f"{len(orphans)} pending approval(s) use retired approval key(s) {kids}; keep the key "
                           "until they expire or set GATEWAY_APPROVAL_ALLOW_ORPHANED=true")
    return len(orphans)
```
  In `build_gateway`, use `keyring = approval_keyring(settings)` where `secret` was used (state store and
  `ApprovalManager`), call `check_keyring(state, keyring, settings.approval_allow_orphaned)` after the state store is
  built, and audit `store.audit("approval_keyring_loaded", principal="gateway", kids=list(keyring.kids),
  current=keyring.current_kid)`. Grep for other `approval_secret(` users: `grep -rn "approval_secret(" app tests scripts`
  and keep them working through the compatibility function above.

- [ ] **Step 4: Run the tests and the approval suites**

Run: `.venv/bin/python -m pytest tests/unit/test_keyring.py tests/integration/test_approval.py tests/security/test_approval_security.py tests/integration/test_redis_state.py -q`
Expected: all PASS (the existing approval suites prove the derivation is unchanged).

- [ ] **Step 5: Commit**

```bash
git add app/gateway/keyring.py app/gateway/state.py app/gateway/approval.py app/gateway/factory.py app/gateway/gateway.py app/config.py app/mcp/schemas.py tests/unit/test_keyring.py
git commit -m "Approval keyring: rotate the approval secret with overlap; records carry their key id; startup refuses orphaned pending approvals

"
```

---

### Task 2: API keys - not_before, owner, hot reload, expiry warnings

**Files:**
- Modify: `app/api/auth.py` (`KeyEntry`, `_entry`, `parse_keys`, `Principal`, `Authenticator`), `app/main.py` (`lifespan`)
- Test: `tests/unit/test_api_keys.py` (new)

**Interfaces:**
- Produces: `KeyEntry(name, role, key_sha256, agent_id=None, expires_at=None, not_before=None, owner=None)`;
  `Principal(name, role, agent_id=None, via="api_key", subject=None, email=None, owner=None)` with property
  `identities -> frozenset[str]`; `Authenticator(settings, policy=None, audit=None, clock=time.time)`;
  `Authenticator.reload_if_changed() -> bool`; `RELOAD_CHECK_SECONDS = 5.0`; `EXPIRY_WARNING_SECONDS = 14 * 86400`.
  Identity strings: `key:<name>`, `sub:<subject>`, `email:<lower-case email>`, `dev:local-dev`; a key `owner`
  containing `@` adds `email:<owner lower>`, otherwise `sub:<owner>`.

- [ ] **Step 1: Write the failing tests** (`tests/unit/test_api_keys.py`)

```python
from __future__ import annotations

import json
import os
import time

import pytest

from app.api.auth import AuthError, Authenticator, Principal, hash_key
from app.config import get_settings

TOKEN, NEW = "first-key-0123456789abcdef", "second-key-0123456789abcdef"


class Req:
    def __init__(self, token: str) -> None:
        self.headers = {"authorization": f"Bearer {token}"}
        self.client = None


class Clock:
    def __init__(self) -> None:
        self.t = 1_000_000.0

    def __call__(self) -> float:
        return self.t


def write(path, entries):
    path.write_text(json.dumps(entries))
    st = path.stat()
    os.utime(path, (st.st_atime, st.st_mtime + 1))          # force a new mtime even on coarse filesystems


def auth_for(path, clock, events):
    settings = get_settings().model_copy(update={"env": "production", "api_keys": "", "api_keys_file": path})
    return Authenticator(settings, audit=lambda kind, **f: events.append((kind, f)), clock=clock)


def test_owner_and_not_before_are_parsed_and_enforced(tmp_path):
    clock, events = Clock(), []
    f = tmp_path / "keys.json"
    write(f, [{"name": "bot", "role": "agent", "key_sha256": hash_key(TOKEN), "agent_id": "research-agent",
               "owner": "Alice@Example.com", "not_before": clock.t + 60}])
    auth = auth_for(f, clock, events)
    with pytest.raises(AuthError, match="not yet valid"):
        auth.authenticate(Req(TOKEN))
    clock.t += 61
    p = auth.authenticate(Req(TOKEN))
    assert p.owner == "Alice@Example.com"
    assert p.identities == frozenset({"key:bot", "email:alice@example.com"})


def test_key_file_is_hot_reloaded(tmp_path):
    clock, events = Clock(), []
    f = tmp_path / "keys.json"
    write(f, [{"name": "a", "role": "operator", "key_sha256": hash_key(TOKEN)}])
    auth = auth_for(f, clock, events)
    write(f, [{"name": "b", "role": "operator", "key_sha256": hash_key(NEW)}])
    clock.t += 1                                             # within the check interval: not re-read yet
    assert auth.authenticate(Req(TOKEN)).name == "a"
    clock.t += 5
    assert auth.authenticate(Req(NEW)).name == "b"
    with pytest.raises(AuthError):
        auth.authenticate(Req(TOKEN))
    assert ("api_keys_reloaded", {"principal": "gateway", "keys": 1}) in events


def test_broken_key_file_keeps_the_previous_keys(tmp_path):
    clock, events = Clock(), []
    f = tmp_path / "keys.json"
    write(f, [{"name": "a", "role": "operator", "key_sha256": hash_key(TOKEN)}])
    auth = auth_for(f, clock, events)
    f.write_text("[{not json")
    os.utime(f, (time.time(), time.time() + 5))
    clock.t += 6
    assert auth.authenticate(Req(TOKEN)).name == "a"
    assert any(kind == "config_reload_failed" for kind, _ in events)


def test_keys_expiring_soon_are_reported(tmp_path):
    clock, events = Clock(), []
    f = tmp_path / "keys.json"
    write(f, [{"name": "soon", "role": "viewer", "key_sha256": hash_key(TOKEN), "expires_at": clock.t + 3 * 86400},
              {"name": "later", "role": "viewer", "key_sha256": hash_key(NEW), "expires_at": clock.t + 90 * 86400}])
    auth_for(f, clock, events)
    expiring = [f["key"] for kind, f in events if kind == "credential_expiring"]
    assert expiring == ["soon"]


def test_principal_identities_by_kind():
    assert Principal("local-dev", "admin", via="dev_local").identities == frozenset({"dev:local-dev"})
    p = Principal("alice@example.com", "operator", via="oidc", subject="s-1", email="Alice@Example.com")
    assert p.identities == frozenset({"sub:s-1", "email:alice@example.com"})
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/unit/test_api_keys.py -q`
Expected: FAIL - `TypeError: Authenticator.__init__() got an unexpected keyword argument 'audit'`.

- [ ] **Step 3: Implement**

In `app/api/auth.py`:

```python
RELOAD_CHECK_SECONDS = 5.0
EXPIRY_WARNING_SECONDS = 14 * 86400
_OWNER_RE = re.compile(r"^[^\s:,]{1,254}$")


@dataclass(frozen=True)
class Principal:
    name: str
    role: str
    agent_id: str | None = None
    via: str = "api_key"          # api_key | oidc | dev_local
    subject: str | None = None    # OIDC sub
    email: str | None = None
    owner: str | None = None      # person responsible for an API key (sub or e-mail)

    @property
    def identities(self) -> frozenset[str]:
        """Identities used for separation of duties (never shown to clients)."""
        if self.via == "dev_local":
            return frozenset({f"dev:{self.name}"})
        ids: set[str] = set()
        if self.via == "oidc":
            if self.subject:
                ids.add(f"sub:{self.subject}")
            if self.email:
                ids.add(f"email:{self.email.lower()}")
        else:
            ids.add(f"key:{self.name}")
        if self.owner:
            ids.add(f"email:{self.owner.lower()}" if "@" in self.owner else f"sub:{self.owner}")
        return frozenset(ids)
```
(keep `allows` unchanged.) `KeyEntry` gains `not_before: float | None = None` and `owner: str | None = None`;
`_entry(name, role, digest, agent_id, expires, not_before=None, owner=None)` validates `owner` with `_OWNER_RE`
(`ValueError(f"API key {name!r}: invalid owner")`) and parses `not_before` like `expires`; `parse_keys` passes
`d.get("not_before")` and `d.get("owner")` from the file (the env-string format is unchanged).

`Authenticator`:

```python
    def __init__(self, settings: Settings, policy: Any = None, audit: Callable[..., None] | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.settings = settings
        self.audit = audit or (lambda *a, **k: None)
        self.clock = clock
        self._file = Path(settings.api_keys_file) if settings.api_keys_file else None
        self._file_sig = self._signature()
        self._last_check = clock()
        self.keys = parse_keys(settings.api_keys, settings.api_keys_file)
        # ... existing production / dev setup unchanged ...
        self._warn_expiring()

    def _signature(self) -> tuple[float, int] | None:
        try:
            st = self._file.stat() if self._file else None
        except OSError:
            return None
        return (st.st_mtime, st.st_size) if st else None

    def _warn_expiring(self) -> None:
        now = self.clock()
        for e in self.keys:
            if e.expires_at is not None and now < e.expires_at <= now + EXPIRY_WARNING_SECONDS:
                metrics.record_security("credential_expiring")
                self.audit("credential_expiring", principal="gateway", key=e.name, expires_at=e.expires_at)

    def reload_if_changed(self) -> bool:
        """Re-read the key file when it changed (checked at most every RELOAD_CHECK_SECONDS)."""
        now = self.clock()
        if self._file is None or now - self._last_check < RELOAD_CHECK_SECONDS:
            return False
        self._last_check = now
        sig = self._signature()
        if sig == self._file_sig:
            return False
        self._file_sig = sig
        try:
            keys = parse_keys(self.settings.api_keys, self._file)
        except (OSError, ValueError) as exc:
            metrics.record_security("config_reload_failed")
            self.audit("config_reload_failed", principal="gateway", source="api_keys_file", error=type(exc).__name__)
            return False
        self.keys = keys
        self.audit("api_keys_reloaded", principal="gateway", keys=len(keys))
        self._warn_expiring()
        return True
```
(`metrics` is imported the way `app/main.py` imports it - `grep -n "import.*metrics" app/main.py`.)
In `authenticate`, call `self.reload_if_changed()` first; after a digest match add, before the expiry check:
`if match.not_before is not None and self.clock() < match.not_before: raise AuthError(401, "credentials not yet valid")`,
use `self.clock()` for the expiry check too, and return
`Principal(match.name, match.role, match.agent_id, "api_key", owner=match.owner)`.

In `app/main.py` `lifespan`: build the gateway first, then
`app.state.auth = Authenticator(settings, policy=app.state.gateway.policy, audit=app.state.gateway.store.audit)`.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/unit/test_api_keys.py tests/security/test_api_security.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add app/api/auth.py app/main.py tests/unit/test_api_keys.py
git commit -m "API keys: owner, not_before overlap windows, hot reload of the key file (fail safe), expiry warnings

"
```

---

### Task 3: OIDC token verifier and mock IdP

**Files:**
- Create: `app/api/oidc.py`, `tests/oidc_mock.py`, `tests/unit/test_oidc.py`
- Modify: `requirements.txt` (add `PyJWT[crypto]>=2.8` with a comment; it is already pinned in `requirements.lock`)

**Interfaces:**
- Produces: `OIDCVerifier(issuer, audience, *, jwks_uri=None, fetch_json=None, allowed_algs=ALLOWED_ALGS, leeway=60,
  max_token_age=3600, groups_claim="groups", refresh_interval=60.0, monotonic=time.monotonic)`;
  `OIDCVerifier.verify(token: str) -> OIDCIdentity`; `OIDCIdentity(subject, email, groups: tuple[str, ...])`;
  `OIDCError(status: int, reason: str)`; `looks_like_jwt(token: str) -> bool`; `ALLOWED_ALGS = ("RS256", "ES256", "PS256")`.
  Test helper `tests/oidc_mock.py`: `MockIdP(issuer="https://idp.test", audience="gateway-console")` with `.fetch(url)`,
  `.calls`, `.mint(**claims_overrides, kid=None, alg="RS256", key=None, headers=None) -> str`, `.rotate()`, `.down`.

- [ ] **Step 1: Write the mock IdP** (`tests/oidc_mock.py`)

```python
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
        claims = {"iss": self.issuer, "aud": self.audience, "sub": "user-1", "email": "alice@example.com",
                  "groups": ["gateway-operators"], "iat": now, "nbf": now, "exp": now + 300}
        claims.update(overrides)
        claims = {k: v for k, v in claims.items() if v is not None}
        kid = kid or self.current
        signing_key = key if key is not None else self.keys[kid]
        return jwt.encode(claims, signing_key, algorithm=alg, headers={"kid": kid, **(headers or {})})
```

- [ ] **Step 2: Write the failing tests** (`tests/unit/test_oidc.py`)

```python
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
```

- [ ] **Step 3: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/unit/test_oidc.py -q`
Expected: FAIL - `ModuleNotFoundError: No module named 'app.api.oidc'`.

- [ ] **Step 4: Implement `app/api/oidc.py`**

```python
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
        email = claims.get("email") if isinstance(claims.get("email"), str) else None
        return OIDCIdentity(sub, email, groups_t)
```

Note on `test_missing_kid_is_rejected`: the rebuilt token has a valid header without `kid`; the check runs before any
key lookup. Note on `sub: None` in `mint`: the helper drops `None` claims, so PyJWT reports the missing required
claim (`missing claim sub`).

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/unit/test_oidc.py -q`
Expected: all PASS. If `test_hs256_signed_with_the_public_key_is_rejected` fails with a different message, the
algorithm check is not running before key selection - fix the order, never relax the test.

- [ ] **Step 6: Commit**

```bash
git add app/api/oidc.py tests/oidc_mock.py tests/unit/test_oidc.py requirements.txt
git commit -m "OIDC: ID-token verification against the provider JWKS (asymmetric algs only, throttled refresh, fail closed)

"
```

---

### Task 4: Authenticator accepts OIDC tokens; identity policy and settings

**Files:**
- Modify: `app/config.py` (Settings `oidc_issuer`, `oidc_audience`, `oidc_jwks_uri`; `IdentityOIDCSpec`, `IdentitySpec`, `PolicySchema.identity`, `Policy.identity`), `config/policy.yaml` (`identity:` section, version `2026.10-3`), `app/api/auth.py` (`Authenticator.__init__`, `authenticate`)
- Test: `tests/security/test_oidc_auth.py` (new)

**Interfaces:**
- Consumes: `OIDCVerifier`, `OIDCError`, `looks_like_jwt` (Task 3); `Authenticator(settings, policy, audit, clock)` (Task 2).
- Produces: `Policy.identity == {"oidc": {"groups_claim", "role_map", "max_token_age_seconds", "require_for_approvals"}}`;
  `Settings.oidc_enabled -> bool` property; `Authenticator.oidc: OIDCVerifier | None` (tests may replace it).

- [ ] **Step 1: Write the failing tests** (`tests/security/test_oidc_auth.py`)

```python
from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.auth import Authenticator, hash_key
from app.api.oidc import OIDCVerifier
from app.config import Policy, get_settings
from app.main import app
from tests.oidc_mock import MockIdP

OPERATOR_KEY = "operator-key-0123456789abcdef"


@pytest.fixture
def idp() -> MockIdP:
    return MockIdP()


@pytest.fixture
def oidc_client(idp) -> Iterator[TestClient]:
    with TestClient(app) as client:
        client.post("/admin/reset")
        settings = get_settings().model_copy(update={
            "env": "production", "api_keys": f"o:operator:{hash_key(OPERATOR_KEY)}",
            "oidc_issuer": idp.issuer, "oidc_audience": idp.audience})
        original = app.state.auth
        auth = Authenticator(settings, policy=app.state.gateway.policy, audit=app.state.gateway.store.audit)
        auth.oidc = OIDCVerifier(idp.issuer, idp.audience, fetch_json=idp.fetch)
        app.state.auth = auth
        yield client
        app.state.auth = original


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_operator_group_can_read_and_is_attributed(oidc_client, idp):
    r = oidc_client.get("/approvals", headers=bearer(idp.mint()))
    assert r.status_code == 200


def test_viewer_group_cannot_approve(oidc_client, idp):
    tok = idp.mint(groups=["gateway-viewers"])
    assert oidc_client.get("/events", headers=bearer(tok)).status_code == 200
    assert oidc_client.post("/approvals/x/approve", headers=bearer(tok), json={}).status_code == 403


def test_no_mapped_group_is_forbidden(oidc_client, idp):
    assert oidc_client.get("/events", headers=bearer(idp.mint(groups=["staff"]))).status_code == 403


def test_highest_mapped_role_wins(oidc_client, idp):
    tok = idp.mint(groups=["gateway-viewers", "gateway-admins"])
    assert oidc_client.post("/admin/reset", headers=bearer(tok)).status_code == 200


def test_bad_tokens_are_401_never_api_keys(oidc_client, idp):
    other = MockIdP()
    assert oidc_client.get("/events", headers=bearer(other.mint(kid=idp.current,
                                                                key=other.keys[other.current]))).status_code == 401
    assert oidc_client.get("/events", headers=bearer(idp.mint(exp=1))).status_code == 401


def test_long_real_world_tokens_are_accepted(oidc_client, idp):
    tok = idp.mint(groups=["gateway-operators"] + [f"team-{i:04d}" for i in range(150)])
    assert len(tok) > 512
    assert oidc_client.get("/events", headers=bearer(tok)).status_code == 200


def test_api_keys_still_work_alongside_oidc(oidc_client):
    assert oidc_client.get("/events", headers=bearer(OPERATOR_KEY)).status_code == 200


def test_jwt_without_oidc_configured_is_401(idp):
    with TestClient(app) as client:
        settings = get_settings().model_copy(update={"env": "production",
                                                     "api_keys": f"o:operator:{hash_key(OPERATOR_KEY)}"})
        original = app.state.auth
        app.state.auth = Authenticator(settings, policy=app.state.gateway.policy)
        try:
            assert client.get("/events", headers=bearer(idp.mint())).status_code == 401
        finally:
            app.state.auth = original


def test_identity_policy_is_strict():
    from app.config import get_policy

    raw = get_policy().model_dump(mode="json")
    for t in raw["tools"].values():
        t.pop("name")
    for a in raw["agents"].values():
        a.pop("agent_id")
    raw["identity"] = {"oidc": {"role_map": {"g": "agent"}}}          # OIDC can never grant the agent role
    with pytest.raises(ValueError):
        Policy.from_mapping(raw)
    raw["identity"] = {"oidc": {"unknown_key": 1}}
    with pytest.raises(ValueError):
        Policy.from_mapping(raw)
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/security/test_oidc_auth.py -q`
Expected: FAIL - Settings has no field `oidc_issuer` (pydantic `ValidationError` from `model_copy` is not raised;
the failure shows as 401 for OIDC tokens / `AttributeError: 'Authenticator' object has no attribute 'oidc'`).

- [ ] **Step 3: Implement**

`app/config.py` Settings (after `trust_forwarded_for`):

```python
    # ---- OIDC (docs/security-model.md, identity). Enabled when an issuer is configured.
    oidc_issuer: str | None = None                        # e.g. https://login.microsoftonline.com/<tenant>/v2.0
    oidc_audience: str | None = None                      # the client id the ID token is issued for
    oidc_jwks_uri: str | None = None                      # optional; default: discovery

    @property
    def oidc_enabled(self) -> bool:
        return bool(self.oidc_issuer)
```
Policy models (next to `OutputGuardSpec`):

```python
class IdentityOIDCSpec(_Strict):
    groups_claim: str = Field(default="groups", min_length=1, max_length=64)
    role_map: dict[str, Literal["viewer", "operator", "admin"]] = Field(default_factory=dict)
    max_token_age_seconds: int = Field(default=3600, ge=60, le=86400)
    require_for_approvals: bool = True


class IdentitySpec(_Strict):
    oidc: IdentityOIDCSpec = Field(default_factory=IdentityOIDCSpec)
```
`PolicySchema.identity: IdentitySpec = Field(default_factory=IdentitySpec)`; `Policy.identity: dict[str, Any] =
Field(default_factory=lambda: IdentitySpec().model_dump())`; follow how `output_guard` is copied from the schema into
`Policy` in `Policy.from_mapping` (grep `output_guard` in `app/config.py`) and do the same for `identity`.

`config/policy.yaml`: set `version: "2026.10-3"` and add

```yaml
# Who may sign in to the console and with which role (OIDC; enabled by GATEWAY_OIDC_ISSUER).
identity:
  oidc:
    groups_claim: groups
    role_map:
      gateway-admins: admin
      gateway-operators: operator
      gateway-viewers: viewer
    max_token_age_seconds: 3600
    require_for_approvals: true
```
Then `grep -rn '2026.10-2' tests docs README.md` and update expectations that pin the version string.

`app/api/auth.py`: import `OIDCError, OIDCVerifier, looks_like_jwt`; in `Authenticator.__init__`:

```python
        ident = (policy.identity if policy is not None else {}).get("oidc", {})
        self.role_map: dict[str, str] = dict(ident.get("role_map", {}))
        self.oidc: OIDCVerifier | None = None
        if settings.oidc_enabled:
            if not settings.oidc_audience:
                raise RuntimeError("GATEWAY_OIDC_AUDIENCE is required when GATEWAY_OIDC_ISSUER is set")
            if not self.role_map:
                raise RuntimeError("identity.oidc.role_map must map at least one group when OIDC is enabled")
            self.oidc = OIDCVerifier(settings.oidc_issuer, settings.oidc_audience, jwks_uri=settings.oidc_jwks_uri,
                                     groups_claim=ident.get("groups_claim", "groups"),
                                     max_token_age=int(ident.get("max_token_age_seconds", 3600)))
```
and change the production check to `if self.production and not self.keys and self.oidc is None:`.
In `authenticate`, replace the `_TOKEN_RE` check with:

```python
        if looks_like_jwt(token):
            return self._oidc_principal(token)
        if not _TOKEN_RE.match(token):
            raise AuthError(401, "malformed bearer token")
```
and add

```python
    def _oidc_principal(self, token: str) -> Principal:
        if self.oidc is None:
            raise AuthError(401, "invalid credentials")
        try:
            ident = self.oidc.verify(token)
        except OIDCError as exc:
            raise AuthError(exc.status, exc.reason) from exc
        roles = [self.role_map[g] for g in ident.groups if g in self.role_map]
        if not roles:
            raise AuthError(403, "no role for this identity")
        role = max(roles, key=ROLE_LEVEL.__getitem__)
        return Principal(ident.email or ident.subject, role, via="oidc", subject=ident.subject, email=ident.email)
```
Check `app/main.py` `_authenticate`: it maps `AuthError` to `HTTPException(exc.status_code, ...)` - a 403 from here
must not be counted as an auth failure for throttling; if `_authenticate` throttles every `AuthError`, limit the
throttle to `status_code == 401`.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/security/test_oidc_auth.py tests/security/test_api_security.py tests/security/test_policy_validation.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add app/config.py config/policy.yaml app/api/auth.py app/main.py tests/security/test_oidc_auth.py tests docs README.md
git commit -m "Authentication: OIDC ID tokens alongside API keys; group-to-role mapping in policy (2026.10-3)

"
```

---

### Task 5: Separation of duties for approvals

**Files:**
- Modify: `app/config.py` (`ApprovalsSpec`), `config/policy.yaml` (`approvals:`), `app/mcp/schemas.py` (`ApprovalRecord`),
  `app/gateway/state.py` (`transition(..., guard=None, mutate=None)` and new `update_pending` in all three backends),
  `app/gateway/approval.py` (`create`, `approvals_mac`, `verify_approvals`, `add_partial`), `app/gateway/gateway.py`
  (`handle`, `_handle_session`, `resolve_approval`, `_sod_active`), `app/main.py` (`tool_call`/`evaluate` and `_resolve`)
- Test: `tests/integration/test_separation_of_duties.py` (new), `tests/integration/test_redis_state.py` (one test)

**Interfaces:**
- Consumes: `Principal.identities`, `Principal.via` (Task 2); `ApprovalManager.keyring` (Task 1).
- Produces: `ApprovalRecord.submitter: str | None`, `.submitter_ids: list[str]`, `.required_approvals: int = 1`,
  `.approvals: list[dict[str, Any]]` (`{"principal", "ids", "at"}`), `.approvals_mac: str | None`;
  `SecurityGateway.handle(req, submitted_by=None, submitter_ids=None)`;
  `SecurityGateway.resolve_approval(approval_id, approve, reviewer=None, note=None, expected_request_hash=None,
  reviewer_ids=None)`; `ApprovalManager.add_partial(approval_id, entry, now) -> str` returning
  `"added" | "duplicate" | "full" | "not_pending" | "expired" | "tampered"`;
  `StateStore.update_pending(approval_id, fn: Callable[[ApprovalRecord], bool]) -> bool`;
  `ApprovalError` kinds `self_approval` (403), `duplicate_approver` (409).

- [ ] **Step 1: Policy fields**

`ApprovalsSpec` gains:

```python
    separation_of_duties: Literal["oidc", "always", "off"] = "oidc"
    forbid_self_approval: bool = True
    two_person_tools: list[str] = Field(default_factory=list)
```
and in `PolicySchema._invariants` reject unknown tools in `approvals.two_person_tools`
(`raise ValueError(f"approvals.two_person_tools: unknown tool {t!r}")`). `config/policy.yaml` `approvals:` gains:

```yaml
  # Separation of duties: "oidc" = when console sign-in is OIDC, "always", or "off".
  separation_of_duties: oidc
  forbid_self_approval: true
  two_person_tools: [shell_command, database_update, export_data]
```

- [ ] **Step 2: Write the failing tests** (`tests/integration/test_separation_of_duties.py`)

```python
from __future__ import annotations

import asyncio

import pytest

from app.config import Policy
from app.gateway.approval import ApprovalError
from app.gateway.factory import build_gateway
from app.mcp.schemas import ApprovalStatus, Decision
from tests.conftest import approval_test_policy
from tests.security.test_approval_security import CountingExecutor, held_request

ALICE = frozenset({"sub:alice", "email:alice@example.com"})
BOB = frozenset({"sub:bob", "email:bob@example.com"})
CAROL = frozenset({"sub:carol"})


def sod_policy(mode: str = "always", two_person: tuple[str, ...] = ("http_request",)) -> Policy:
    data = approval_test_policy().model_dump(mode="json")
    for t in data["tools"].values():
        t.pop("name")
    for a in data["agents"].values():
        a.pop("agent_id")
    data["approvals"].update(separation_of_duties=mode, forbid_self_approval=True, two_person_tools=list(two_person))
    return Policy.from_mapping(data)


def make_gw(tmp_path, policy: Policy):
    gw = build_gateway(events_db=tmp_path / "events.db", detection_mode="rules", policy=policy)
    gw.executor = CountingExecutor(gw.executor)
    return gw


@pytest.fixture
def gw(tmp_path, sandbox):
    return make_gw(tmp_path, sod_policy())


async def held(gw, submitter_ids=ALICE) -> str:
    """Submit the call approval_test_policy() deterministically holds; return its approval id."""
    resp = await gw.handle(held_request(), submitted_by="alice@example.com", submitter_ids=submitter_ids)
    assert resp.decision == Decision.HUMAN_APPROVAL_REQUIRED, resp.reasons
    return resp.approval_id


async def test_self_approval_is_refused_and_audited(gw):
    aid = await held(gw)
    with pytest.raises(ApprovalError) as err:
        await gw.resolve_approval(aid, True, "alice@example.com", reviewer_ids=ALICE)
    assert err.value.status_code == 403 and err.value.kind == "self_approval"
    assert gw.state.get_approval(aid).status == ApprovalStatus.PENDING
    assert gw.store.audit_log(kind="self_approval_attempt")
    assert gw.executor.calls == []


async def test_agent_key_owner_cannot_approve_their_agents_call(gw):
    aid = await held(gw, submitter_ids=frozenset({"key:bot", "email:alice@example.com"}))
    with pytest.raises(ApprovalError):
        await gw.resolve_approval(aid, True, "alice@example.com", reviewer_ids=ALICE)


async def test_two_person_tool_needs_two_distinct_approvers(gw):
    aid = await held(gw)
    first = await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    assert first.status == ApprovalStatus.PENDING and len(first.approvals) == 1
    assert gw.executor.calls == []                       # nothing runs on the first approval
    with pytest.raises(ApprovalError) as err:
        await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    assert err.value.status_code == 409 and err.value.kind == "duplicate_approver"
    final = await gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL)
    assert final.status == ApprovalStatus.APPROVED and final.executed
    assert [a["principal"] for a in final.approvals] == ["bob@example.com", "carol"]
    assert len(gw.executor.calls) == 1


async def test_deny_after_first_approval_ends_it(gw):
    aid = await held(gw)
    await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    denied = await gw.resolve_approval(aid, False, "carol", reviewer_ids=CAROL)
    assert denied.status == ApprovalStatus.DENIED and not denied.executed


async def test_expiry_between_approvals(gw):
    aid = await held(gw)
    await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)
    gw.state.update_pending(aid, lambda r: setattr(r, "expires_at", 0) or True)
    with pytest.raises(ApprovalError) as err:
        await gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL)
    assert err.value.status_code == 410
    assert gw.state.get_approval(aid).status == ApprovalStatus.EXPIRED


async def test_tampered_approver_list_fails_closed(gw):
    aid = await held(gw)
    await gw.resolve_approval(aid, True, "bob@example.com", reviewer_ids=BOB)

    def forge(r):
        r.approvals[0]["principal"] = "mallory"
        return True

    gw.state.update_pending(aid, forge)
    with pytest.raises(ApprovalError):
        await gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL)
    rec = gw.state.get_approval(aid)
    assert rec.status == ApprovalStatus.DENIED and not rec.executed and "approver list" in (rec.resolution or "")


async def test_concurrent_first_approvals_by_different_people_execute_once(gw):
    aid = await held(gw)
    await asyncio.gather(gw.resolve_approval(aid, True, "bob", reviewer_ids=BOB),
                         gw.resolve_approval(aid, True, "carol", reviewer_ids=CAROL),
                         return_exceptions=True)
    rec = gw.state.get_approval(aid)
    assert rec.status == ApprovalStatus.APPROVED and rec.executed and len(gw.executor.calls) == 1
    assert sorted(x["principal"] for x in rec.approvals) == ["bob", "carol"]


async def test_one_person_tools_need_one_approval(tmp_path, sandbox):
    gw = make_gw(tmp_path, sod_policy(two_person=()))
    aid = await held(gw)
    rec = await gw.resolve_approval(aid, True, "bob", reviewer_ids=BOB)
    assert rec.status == ApprovalStatus.APPROVED and [a["principal"] for a in rec.approvals] == ["bob"]


async def test_rules_inactive_in_oidc_mode_without_oidc(tmp_path, sandbox):
    """The Basic-Auth production stack: one service key submits and approves - unchanged behaviour."""
    gw = make_gw(tmp_path, sod_policy(mode="oidc"))
    ids = frozenset({"key:console-operator"})
    aid = await held(gw, submitter_ids=ids)
    rec = await gw.resolve_approval(aid, True, "console-operator", reviewer_ids=ids)
    assert rec.status == ApprovalStatus.APPROVED
```

Add to `tests/integration/test_redis_state.py` a test that builds a gateway on `RedisStateStore` (follow the existing
gateway-on-Redis test there), sets `sod_policy()`, holds one call, approves once as BOB, then runs two final
approvals (CAROL and a third principal) concurrently in a `ThreadPoolExecutor` with `asyncio.run`, and asserts
exactly one succeeded, the executor ran once and `len(rec.approvals) == 2`.

- [ ] **Step 3: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/integration/test_separation_of_duties.py -q`
Expected: FAIL - `TypeError: SecurityGateway.handle() got an unexpected keyword argument 'submitter_ids'`.

- [ ] **Step 4: Implement**

`app/mcp/schemas.py` `ApprovalRecord` (after `policy_hash`):

```python
    submitter: str | None = None                        # display name of the person/key that submitted
    submitter_ids: list[str] = Field(default_factory=list)
    required_approvals: int = 1
    approvals: list[dict[str, Any]] = Field(default_factory=list)   # {"principal", "ids", "at"}
    approvals_mac: str | None = None
```

`app/gateway/state.py`: every backend's `transition` gains `guard: Callable[[ApprovalRecord], bool] | None = None,
mutate: Callable[[ApprovalRecord], None] | None = None`; inside the existing atomic block, after the PENDING/expiry
checks: `if guard is not None and not guard(rec): return False`, then the existing field updates, then
`if mutate is not None: mutate(rec)`. Add to the ABC `@abstractmethod def update_pending(self, approval_id: str, fn:
Callable[[ApprovalRecord], bool]) -> bool` and implement it per backend with the same locking/transaction pattern as
`transition`: load the record, return False if missing or not PENDING, call `fn(rec)`; if it returns True persist the
record (memory: in place; SQLite: `UPDATE approvals SET body=? WHERE approval_id=? AND status='PENDING'` and return
`rowcount == 1`; Redis: inside `_atomic`, `pipe.multi(); pipe.set(k, rec.model_dump_json())`).

`app/gateway/approval.py`:

```python
    def approvals_mac(self, rec: ApprovalRecord, approvals: list[dict[str, Any]]) -> str | None:
        key = self.keyring.hmac_key(rec.key_id or DEFAULT_KID)
        if key is None:
            return None
        body = json.dumps([rec.approval_id, rec.request_hash,
                           [[a["principal"], sorted(a["ids"]), a["at"]] for a in approvals]],
                          sort_keys=True, separators=(",", ":"))
        return hmac.new(key, body.encode(), hashlib.sha256).hexdigest()

    def verify_approvals(self, rec: ApprovalRecord) -> bool:
        if not rec.approvals:
            return rec.approvals_mac is None
        expected = self.approvals_mac(rec, rec.approvals)
        return expected is not None and rec.approvals_mac is not None and hmac.compare_digest(expected, rec.approvals_mac)

    def add_partial(self, approval_id: str, entry: dict[str, Any], now: float) -> str:
        """Record one approval of a multi-approver record without resolving it (atomic)."""
        outcome = "not_pending"

        def fn(rec: ApprovalRecord) -> bool:
            nonlocal outcome
            if now >= rec.expires_at:
                outcome = "expired"
                return False
            if not self.verify_approvals(rec):
                outcome = "tampered"
                return False
            if any(set(a["ids"]) & set(entry["ids"]) for a in rec.approvals):
                outcome = "duplicate"
                return False
            if len(rec.approvals) >= rec.required_approvals - 1:
                outcome = "full"
                return False
            rec.approvals = [*rec.approvals, entry]
            rec.approvals_mac = self.approvals_mac(rec, rec.approvals)
            outcome = "added"
            return True

        self.state.update_pending(approval_id, fn)
        return outcome
```
`create(...)` gains `submitter: str | None = None, submitter_ids: list[str] | None = None, required_approvals: int = 1`
and stores them on the record. `transition` passes `guard`/`mutate` through to the state store.

`app/gateway/gateway.py`:
- `handle(self, req, submitted_by=None, submitter_ids=None)` and `_handle_session(..., submitter_ids=None)` thread the
  ids through; in the approval branch compute
  `required = 2 if (self._sod_active() and req.tool in self.policy.approvals.get("two_person_tools", [])) else 1`
  and call `self.approvals.create(..., submitter=submitted_by, submitter_ids=sorted(submitter_ids or []),
  required_approvals=required)`; extend the "Held for human approval" reason with `f", {required} approvals required"`
  when `required > 1`.
- add

```python
    def _sod_active(self) -> bool:
        mode = self.policy.approvals.get("separation_of_duties", "oidc")
        return mode == "always" or (mode == "oidc" and self.settings.oidc_enabled)
```
- `resolve_approval(..., reviewer_ids: frozenset[str] | None = None)`. After the existing PENDING/expiry checks:

```python
        ids = sorted(reviewer_ids or ({f"name:{reviewer}"} if reviewer else set()))
        if (self._sod_active() and self.policy.approvals.get("forbid_self_approval", True)
                and set(ids) & set(rec.submitter_ids)):
            metrics.record_security("self_approval_attempt")
            self.store.audit("self_approval_attempt", principal=reviewer, event_id=rec.event_id,
                             approval_id=approval_id, action="approve" if approve else "deny")
            raise ApprovalError("the submitter of a call may not approve or deny it", 403, "self_approval")
```
  Deny path unchanged. Approve path, before `raw = self.approvals.load_request(...)`:

```python
        entry = {"principal": reviewer, "ids": ids, "at": now}
        if rec.required_approvals > 1:
            outcome = self.approvals.add_partial(approval_id, entry, now)
            if outcome == "added":
                rec = self.state.get_approval(approval_id) or rec
                self.store.audit("approval_partial", principal=reviewer, event_id=rec.event_id,
                                 approval_id=approval_id, approvals=len(rec.approvals),
                                 required=rec.required_approvals)
                self.store.annotate(rec.event_id, "approval_partial",
                                    {"reason": f"Approved by {reviewer}; "
                                               f"{rec.required_approvals - len(rec.approvals)} more approval(s) needed"})
                return rec
            if outcome == "duplicate":
                raise ApprovalError("this principal has already approved the call", 409, "duplicate_approver")
            if outcome == "expired":
                self.approvals.expire_due(now)
                raise self._replay(self.state.get_approval(approval_id) or rec, reviewer, "approve")
            if outcome == "not_pending":
                raise self._replay(self.state.get_approval(approval_id) or rec, reviewer, "approve")
            rec = self.state.get_approval(approval_id) or rec          # "full" or "tampered": final path
            if outcome == "tampered" or not self.approvals.verify_approvals(rec):
                self.approvals.transition(approval_id, ApprovalStatus.DENIED, now=now, decided_by=reviewer,
                                          note=note, resolution="revalidation_failed: approver list does not verify")
                metrics.record_security("approval_revalidation_failed")
                self.store.audit("approval_revalidation_failed", principal=reviewer, event_id=rec.event_id,
                                 approval_id=approval_id, reason="approver list")
                raise ApprovalError("approver list does not verify", 409, "revalidation_failed")
            if any(set(a["ids"]) & set(ids) for a in rec.approvals):
                raise ApprovalError("this principal has already approved the call", 409, "duplicate_approver")
        prior = list(rec.approvals)
```
  and change the final `transition(... APPROVED ...)` call to pass

```python
            guard=lambda r: r.approvals == prior and self.approvals.verify_approvals(r),
            mutate=lambda r: (setattr(r, "approvals", [*r.approvals, entry]),
                              setattr(r, "approvals_mac", self.approvals.approvals_mac(r, r.approvals)))
```
  (`approvals` is recorded for one-person tools too, so every record names its approver.)

`app/main.py`:
- `tool_call` / `evaluate` handlers: `gw(request).handle(_bind_agent(principal, call), submitted_by=principal.name,
  submitter_ids=principal.identities)` (find both call sites with `grep -n "submitted_by=" app/main.py`).
- `_resolve`: before calling the gateway,

```python
    ident = gw(request).policy.identity.get("oidc", {})
    if (request.app.state.auth.oidc is not None and ident.get("require_for_approvals", True)
            and principal.via != "oidc"):
        gw(request).store.audit("authz_failure", principal=principal.name, role=principal.role,
                                path=request.url.path, method=request.method, reason="approvals require OIDC")
        raise HTTPException(403, "approvals require a signed-in person (OIDC)")
```
  and pass `reviewer_ids=principal.identities` to `resolve_approval`. `ApprovalError` with status 403 maps through the
  existing `HTTPException(exc.status_code, ...)`.

Add an API-level test to `tests/security/test_oidc_auth.py`: with the `oidc_client` fixture and a gateway policy whose
`separation_of_duties` is `oidc`, a call submitted by an OIDC operator token for Alice is held, Alice's approve is 403,
an operator API key's approve is 403 ("require a signed-in person"), and Bob's approve succeeds (one-person tool) -
or records a partial approval (two-person tool).

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/integration/test_separation_of_duties.py tests/integration/test_approval.py tests/security/test_approval_security.py tests/integration/test_redis_state.py tests/security/test_oidc_auth.py -q`
Expected: all PASS.

- [ ] **Step 6: Full suite and commit**

Run: `.venv/bin/python -m pytest -q 2>&1 | tail -1` - Expected: all pass, 3 xfailed.

```bash
git add app config tests
git commit -m "Approvals: no self-approval, two distinct approvers for high-risk tools, HMAC-protected approver list, atomic in every backend

"
```

---

### Task 6: Rotation tooling, Redis ACL, runbook

**Files:**
- Create: `scripts/rotate_secret.py`, `tests/unit/test_rotate_secret.py`, `docs/operations-rotation.md`, `deploy/production/redis-users.acl.template`
- Modify: `deploy/production/docker-compose.prod.yml` (Redis ACL + keyring env), `deploy/production/make_secrets.py`

**Interfaces:**
- Consumes: `Keyring.parse` (Task 1), `parse_keys`/`hash_key` (Task 2), `build_state_store`.
- Produces CLI: `rotate_secret.py approval add [--kid KID] --out FILE`, `approval retire --kid KID --out FILE
  [--check] [--force]`, `apikey add --file F --name N --role R [--agent-id A] [--owner O] [--days D]
  [--not-before-days 0]`, `apikey retire --file F --name N`. Current approval secrets are read from the environment
  (`GATEWAY_APPROVAL_SECRETS` or `GATEWAY_APPROVAL_SECRET`), never from argv; outputs are written with mode 0600.

- [ ] **Step 1: Write the failing tests** (`tests/unit/test_rotate_secret.py`)

```python
from __future__ import annotations

import json
import stat

import pytest

from app.api.auth import hash_key, parse_keys
from app.gateway.keyring import Keyring
from scripts.rotate_secret import main

OLD = "o" * 40


def test_add_prepends_a_new_current_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GATEWAY_APPROVAL_SECRET", OLD)
    monkeypatch.delenv("GATEWAY_APPROVAL_SECRETS", raising=False)
    out = tmp_path / "ring.env"
    main(["approval", "add", "--kid", "k1", "--out", str(out)])
    line = out.read_text().strip()
    assert line.startswith("GATEWAY_APPROVAL_SECRETS=k1:")
    ring = Keyring.parse(line.split("=", 1)[1])
    assert ring.kids == ("k1", "default") and ring.entries[1][1] == OLD
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    assert OLD not in capsys.readouterr().out


def test_retire_drops_a_key_but_never_the_current_one(tmp_path, monkeypatch):
    monkeypatch.setenv("GATEWAY_APPROVAL_SECRETS", f"k1:{'n' * 40},k0:{OLD}")
    out = tmp_path / "ring.env"
    main(["approval", "retire", "--kid", "k0", "--out", str(out)])
    assert Keyring.parse(out.read_text().strip().split("=", 1)[1]).kids == ("k1",)
    with pytest.raises(SystemExit):
        main(["approval", "retire", "--kid", "k1", "--out", str(out)])


def test_apikey_add_and_retire(tmp_path, capsys):
    f = tmp_path / "keys.json"
    f.write_text("[]")
    main(["apikey", "add", "--file", str(f), "--name", "bot2", "--role", "agent", "--agent-id", "research-agent",
          "--owner", "alice@example.com", "--days", "30"])
    token = capsys.readouterr().out.strip().splitlines()[-1]
    entries = parse_keys("", f)
    assert entries[0].name == "bot2" and entries[0].key_sha256 == hash_key(token) and entries[0].owner
    main(["apikey", "retire", "--file", str(f), "--name", "bot2"])
    assert json.loads(f.read_text()) == []
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/unit/test_rotate_secret.py -q`
Expected: FAIL - `ModuleNotFoundError: No module named 'scripts.rotate_secret'`.

- [ ] **Step 3: Implement `scripts/rotate_secret.py`**

```python
"""Rotate gateway secrets without downtime (docs/operations-rotation.md).

    rotate_secret.py approval add    [--kid KID] --out FILE       # new current key, old keys kept for verification
    rotate_secret.py approval retire --kid KID --out FILE [--check] [--force]
    rotate_secret.py apikey add      --file keys.json --name N --role R [--agent-id A] [--owner O] [--days D]
    rotate_secret.py apikey retire   --file keys.json --name N

Current approval secrets are read from GATEWAY_APPROVAL_SECRETS / GATEWAY_APPROVAL_SECRET, never from the command
line. New values are written to --out with mode 0600 and never printed. New API keys are printed once.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.auth import hash_key, parse_keys  # noqa: E402
from app.gateway.keyring import DEFAULT_KID, Keyring  # noqa: E402


def _current() -> Keyring:
    if os.environ.get("GATEWAY_APPROVAL_SECRETS"):
        return Keyring.parse(os.environ["GATEWAY_APPROVAL_SECRETS"])
    if os.environ.get("GATEWAY_APPROVAL_SECRET"):
        return Keyring.single(os.environ["GATEWAY_APPROVAL_SECRET"])
    raise SystemExit("set GATEWAY_APPROVAL_SECRETS or GATEWAY_APPROVAL_SECRET in the environment")


def _write(path: Path, ring: Keyring) -> None:
    value = ",".join(f"{k}:{s}" for k, s in ring.entries)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f"GATEWAY_APPROVAL_SECRETS={value}\n")
    os.chmod(path, 0o600)


def _pending_by_kid(kid: str) -> int:
    from app.config import get_settings
    from app.gateway.state import build_state_store
    from app.mcp.schemas import ApprovalStatus

    s = get_settings()
    store = build_state_store(s.state_backend, s.state_db_file, _current(), s.is_production,
                              redis_url=s.redis_url, redis_prefix=s.redis_prefix)
    return sum(1 for r in store.list_approvals()
               if r.status == ApprovalStatus.PENDING and (r.key_id or DEFAULT_KID) == kid)


def approval(args: argparse.Namespace) -> None:
    ring = _current()
    if args.action == "add":
        kid = args.kid or time.strftime("k%Y%m%d%H%M%S")
        if kid in ring.kids:
            raise SystemExit(f"kid {kid!r} already exists")
        new = Keyring(((kid, secrets.token_urlsafe(48)), *ring.entries))
        _write(Path(args.out), new)
        print(f"new current key {kid}; kept {', '.join(ring.kids)}. Deploy {args.out}, then retire old keys "
              f"after the approval TTL.")
        return
    if args.kid == ring.current_kid:
        raise SystemExit("refusing to retire the current key; add a new key first")
    if args.kid not in ring.kids:
        raise SystemExit(f"kid {args.kid!r} is not in the keyring")
    if args.check:
        n = _pending_by_kid(args.kid)
        if n and not args.force:
            raise SystemExit(f"{n} pending approval(s) still use {args.kid}; wait for them or pass --force")
    _write(Path(args.out), Keyring(tuple(e for e in ring.entries if e[0] != args.kid)))
    print(f"retired {args.kid}; deploy {args.out}")


def apikey(args: argparse.Namespace) -> None:
    path = Path(args.file)
    data = json.loads(path.read_text()) if path.exists() else []
    if args.action == "add":
        if any(d.get("name") == args.name for d in data):
            raise SystemExit(f"key {args.name!r} exists; add a new name and retire the old one after the overlap")
        token = secrets.token_urlsafe(32)
        now = time.time()
        entry = {"name": args.name, "role": args.role, "key_sha256": hash_key(token)}
        if args.agent_id:
            entry["agent_id"] = args.agent_id
        if args.owner:
            entry["owner"] = args.owner
        if args.days:
            entry["expires_at"] = int(now + args.days * 86400)
        if args.not_before_days:
            entry["not_before"] = int(now + args.not_before_days * 86400)
        data.append(entry)
    else:
        data = [d for d in data if d.get("name") != args.name]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    parse_keys("", tmp)                                   # validate before replacing the live file
    os.replace(tmp, path)
    if args.action == "add":
        print(f"added {args.name}; the key is shown once:")
        print(token)
    else:
        print(f"retired {args.name}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="secret", required=True)
    a = sub.add_parser("approval")
    a.add_argument("action", choices=["add", "retire"])
    a.add_argument("--kid")
    a.add_argument("--out", required=True)
    a.add_argument("--check", action="store_true")
    a.add_argument("--force", action="store_true")
    k = sub.add_parser("apikey")
    k.add_argument("action", choices=["add", "retire"])
    k.add_argument("--file", required=True)
    k.add_argument("--name", required=True)
    k.add_argument("--role", choices=["viewer", "operator", "admin", "agent"])
    k.add_argument("--agent-id")
    k.add_argument("--owner")
    k.add_argument("--days", type=int, default=0)
    k.add_argument("--not-before-days", type=int, default=0)
    args = p.parse_args(argv)
    if args.secret == "approval":
        if args.action == "retire" and not args.kid:
            p.error("approval retire needs --kid")
        approval(args)
    else:
        if args.action == "add" and not args.role:
            p.error("apikey add needs --role")
        apikey(args)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Redis ACL and keyring in the production stack**

`deploy/production/redis-users.acl.template`:

```
user default off
user gateway on #{GATEWAY_REDIS_PASSWORD_SHA256} ~mcpgw:* &* +@all -@dangerous +info
```
`docker-compose.prod.yml` `redis`: replace `--requirepass` with `--aclfile /usr/local/etc/redis/users.acl`, mount
`./deploy/production/secrets/users.acl` read-only there, healthcheck
`redis-cli --user gateway -a "$$REDIS_PASSWORD" --no-auth-warning ping`; gateway
`GATEWAY_REDIS_URL: redis://gateway:${REDIS_PASSWORD}@redis:6379/0` and
`GATEWAY_APPROVAL_SECRETS: ${GATEWAY_APPROVAL_SECRETS:?run make_secrets.py}` (replacing `GATEWAY_APPROVAL_SECRET`).
`make_secrets.py`: write `secrets/users.acl` from the template with the SHA-256 of the Redis password (Redis ACL
`#<sha256>` form), and `GATEWAY_APPROVAL_SECRETS=k1:<secret>` instead of `GATEWAY_APPROVAL_SECRET`. Keep the
existing `.env.production` working: if it already has `GATEWAY_APPROVAL_SECRET`, emit `default:<that value>` so
pending approvals survive.

- [ ] **Step 5: Runbook `docs/operations-rotation.md`**

Sections, each a numbered command list with expected outcome and how to roll back:
1. Approval keyring - `rotate_secret.py approval add --out new.env`; deploy (restart gateway); wait > `approvals.ttl_seconds`;
   `rotate_secret.py approval retire --kid <old> --check --out new.env`; deploy. Pending approvals keep working throughout.
2. API keys - add with a new name (`--not-before-days 0`), hand the key over, wait until the client switched, retire the old name; no restart (hot reload <= 5 s); `credential_expiring` warnings 14 days ahead.
3. Redis password - `ACL SETUSER gateway >NEW` (both passwords valid), update the secret and `docker compose up -d gateway`, then `ACL SETUSER gateway <OLD`; regenerate `users.acl` so a Redis restart keeps the new password.
4. OIDC client and cookie secrets - IdP side (two active client secrets if supported), replace the Docker secret, restart oauth2-proxy; rotating the cookie secret signs everyone out once.
5. Break-glass admin key - offline storage, `owner` set, audited on use, rotated after every use.

- [ ] **Step 6: Run tests and commit**

Run: `.venv/bin/python -m pytest tests/unit/test_rotate_secret.py -q` - Expected: PASS.

```bash
git add scripts/rotate_secret.py tests/unit/test_rotate_secret.py docs/operations-rotation.md deploy/production
git commit -m "Rotation: keyring/API-key CLI (secrets never on argv or stdout), Redis ACL dual-password user, runbook

"
```

---

### Task 7: OIDC deployment overlay, end-to-end check, docs, regression

**Files:**
- Create: `deploy/production/docker-compose.oidc.yml`, `deploy/production/Caddyfile.oidc`, `deploy/production/keycloak/realm-gateway.json`, `reports/identity_check.md`
- Modify: `deploy/production/verify.py`, `deploy/production/make_secrets.py` (oauth2-proxy secrets), `docs/security-model.md` (§2, §3, §10, new §3b), `docs/deployment.md`, `README.md`

- [ ] **Step 1: Overlay** `deploy/production/docker-compose.oidc.yml`

```yaml
# Opt-in OIDC console sign-in (replaces Basic Auth + the shared console key on :8443).
#   docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml \
#       -f deploy/production/docker-compose.oidc.yml --env-file deploy/production/.env.production up -d --build
#   add --profile keycloak for the local test identity provider
services:
  gateway:
    environment:
      GATEWAY_OIDC_ISSUER: ${OIDC_ISSUER:?set OIDC_ISSUER}
      GATEWAY_OIDC_AUDIENCE: ${OIDC_CLIENT_ID:?set OIDC_CLIENT_ID}

  oauth2-proxy:
    image: quay.io/oauth2-proxy/oauth2-proxy:v7.6.0
    restart: unless-stopped
    command:
      - --provider=oidc
      - --oidc-issuer-url=${OIDC_ISSUER}
      - --client-id=${OIDC_CLIENT_ID}
      - --client-secret-file=/run/secrets/oidc_client_secret
      - --cookie-secret-file=/run/secrets/oauth2_cookie_secret
      - --code-challenge-method=S256
      - --email-domain=*
      - --scope=openid email profile groups
      - --cookie-secure=true
      - --cookie-samesite=strict
      - --reverse-proxy=true
      - --set-authorization-header=true
      - --pass-authorization-header=true
      - --skip-provider-button=true
      - --http-address=0.0.0.0:4180
      - --redirect-url=https://${CONSOLE_HOST:-localhost:8443}/oauth2/callback
    secrets: [oidc_client_secret, oauth2_cookie_secret]

  proxy:
    environment:
      CONSOLE_USER: ""
      CONSOLE_PASSWORD_HASH: ""
      CONSOLE_OPERATOR_KEY: ""
    volumes:
      - ./deploy/production/Caddyfile.oidc:/etc/caddy/Caddyfile:ro
    depends_on: [oauth2-proxy]

  keycloak:
    profiles: ["keycloak"]
    image: quay.io/keycloak/keycloak:25.0
    command: ["start-dev", "--import-realm", "--http-port=8081"]
    environment:
      KEYCLOAK_ADMIN: admin
      KEYCLOAK_ADMIN_PASSWORD: ${KEYCLOAK_ADMIN_PASSWORD:?run make_secrets.py}
    volumes:
      - ./deploy/production/keycloak:/opt/keycloak/data/import:ro

secrets:
  oidc_client_secret:
    file: ./deploy/production/secrets/oidc_client_secret
  oauth2_cookie_secret:
    file: ./deploy/production/secrets/oauth2_cookie_secret
```
Check the oauth2-proxy flag names against the image's `--help` (`docker run --rm quay.io/oauth2-proxy/oauth2-proxy:v7.6.0 --help`)
before relying on them; `--client-secret-file` / `--cookie-secret-file` exist in v7.

`deploy/production/Caddyfile.oidc` = the existing `Caddyfile` with the console site changed to

```
{$CONSOLE_SITE:localhost:8443, 127.0.0.1:8443} {
	import common
	header Content-Security-Policy "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
	@admin path /admin/* /train/*
	respond @admin "administrative routes are not available on the console listener" 403
	handle /oauth2/* {
		reverse_proxy oauth2-proxy:4180
	}
	handle {
		request_header -Authorization                 # a client can never supply its own identity
		forward_auth oauth2-proxy:4180 {
			uri /oauth2/auth
			copy_headers Authorization
		}
		reverse_proxy gateway:8000 {
			header_up -Cookie
		}
	}
}
```
(The API site `:9443` is unchanged.)

`deploy/production/keycloak/realm-gateway.json`: realm `gateway` with client `gateway-console` (confidential,
standard flow, PKCE S256, redirect `https://localhost:8443/oauth2/callback`, a `groups` mapper with full path off),
groups `gateway-admins`, `gateway-operators`, `gateway-viewers`, and test users `alice` (operators), `bob`
(operators), `vic` (viewers) with passwords generated by `make_secrets.py --keycloak` (written to
`secrets/credentials.txt` and substituted into a git-ignored copy of the realm file). `make_secrets.py` also writes
`secrets/oidc_client_secret` and `secrets/oauth2_cookie_secret` (32 random bytes, base64) with mode 0600.

- [ ] **Step 2: `verify.py` OIDC checks**

Add `--oidc` mode: with the Keycloak profile up, obtain ID tokens for alice/bob/vic with the resource-owner password
grant against `http://localhost:8081/realms/gateway/protocol/openid-connect/token` (test realm only; enable
"direct access grants" on the test client in the realm file), then check through `:9443`:
alice token `GET /approvals` 200; vic token `POST /approvals/x/approve` 403; a forged token 401; an operator API key
approve 403 ("require a signed-in person"); a held call submitted with alice's token -> alice approve 403, bob approve
200 (or partial for a two-person tool); `:8443` without a session redirects to the IdP (302 to `/oauth2/start` or the
issuer); `/admin/reset` on `:8443` 403. Each check prints PASS/FAIL like the existing checks.

- [ ] **Step 3: Run the end-to-end check**

```bash
docker info >/dev/null 2>&1 || echo "Docker not running"
python deploy/production/make_secrets.py --keycloak
docker compose -f docker-compose.yml -f deploy/production/docker-compose.prod.yml -f deploy/production/docker-compose.oidc.yml \
  --profile keycloak --env-file deploy/production/.env.production up -d --build
python deploy/production/verify.py --oidc
```
Expected: every check PASS. If Docker is not running, do not mark the deployment as tested: write
"configured, not run (Docker unavailable)" in `reports/identity_check.md` and tell the user how to run it.

- [ ] **Step 4: Regression evaluation**

Run: `.venv/bin/python scripts/evaluate.py --core-only --skip-injection --skip-anomaly --out "$SCRATCH/core_D"`
then compare `gateway.rules.decisions`, `gateway.ml.decisions` and `per_category` with `reports/evaluation.json` on
`master`. Expected: identical (D does not touch scoring). Any difference is a bug to debug, not a number to report.

- [ ] **Step 5: Docs and evidence**

- `docs/security-model.md`: §2 add OIDC verification rules (algorithms, kid refresh, claims, outage behaviour);
  §3 add OIDC role mapping and identities; new §3b "Separation of duties - IMPLEMENTED" (modes, self-approval,
  two-person tools, atomicity, approver MAC); §10 replace the Basic-Auth LIMITATION with "OIDC overlay (TESTED or
  configured - per Step 3); the Basic-Auth stack remains for the existing deployment"; add "Secret rotation -
  IMPLEMENTED" pointing to `docs/operations-rotation.md`.
- `docs/deployment.md`: OIDC overlay section (Entra ID and Google setup: issuer URL, client id, groups claim /
  app roles, redirect URL), remove "SSO" and "secret rotation" from "Not covered".
- `README.md`: features list, configuration table (`GATEWAY_OIDC_*`, `GATEWAY_APPROVAL_SECRETS`,
  `GATEWAY_APPROVAL_ALLOW_ORPHANED`), test count.
- `reports/identity_check.md`: test counts before/after, the regression comparison, the `verify.py --oidc` output (or
  the not-run statement), and the list of rulings.

- [ ] **Step 6: Final verification and commit**

Run: `.venv/bin/python -m pytest -q 2>&1 | tail -1` - Expected: all pass, 3 xfailed.

```bash
git add deploy docs README.md reports/identity_check.md
git commit -m "OIDC console overlay (oauth2-proxy + Caddy forward_auth, Keycloak test realm), end-to-end check, docs

"
```
