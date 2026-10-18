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


@pytest.mark.parametrize("content", ['["oops"]', '[{"name": 123, "role": "viewer", "key_sha256": "%s"}]' % ("a" * 64),
                                     '[{"name": "x", "role": "viewer", "key_sha256": "%s", "expires_at": [1]}]' % ("a" * 64)])
def test_wrongly_typed_key_file_keeps_the_previous_keys(tmp_path, content):
    clock, events = Clock(), []
    f = tmp_path / "keys.json"
    write(f, [{"name": "a", "role": "operator", "key_sha256": hash_key(TOKEN)}])
    auth = auth_for(f, clock, events)
    f.write_text(content)
    os.utime(f, (time.time(), time.time() + 5))
    clock.t += 6
    assert auth.authenticate(Req(TOKEN)).name == "a"
    assert any(kind == "config_reload_failed" for kind, _ in events)
