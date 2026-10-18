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


def test_apikey_changes_rewrite_the_file_in_place(tmp_path, capsys):
    """Docker file secrets are bind mounts pinned to the inode: a replaced file is never seen by the container."""
    f = tmp_path / "keys.json"
    f.write_text("[]")
    inode = f.stat().st_ino
    main(["apikey", "add", "--file", str(f), "--name", "bot3", "--role", "viewer"])
    assert f.stat().st_ino == inode and parse_keys("", f)[0].name == "bot3"
    main(["apikey", "retire", "--file", str(f), "--name", "bot3"])
    assert f.stat().st_ino == inode and json.loads(f.read_text()) == []


def test_invalid_change_leaves_the_live_file_untouched(tmp_path):
    f = tmp_path / "keys.json"
    f.write_text("[]")
    with pytest.raises(ValueError):
        main(["apikey", "add", "--file", str(f), "--name", "bad name", "--role", "viewer"])
    assert f.read_text() == "[]"


def test_retire_check_refuses_a_non_shared_state_backend(tmp_path, monkeypatch):
    """On the host, without the gateway's backend settings, --check would count an empty in-memory store."""
    from app.config import get_settings

    monkeypatch.setenv("GATEWAY_APPROVAL_SECRETS", f"k1:{'n' * 40},k0:{OLD}")
    monkeypatch.setenv("GATEWAY_STATE_BACKEND", "memory")
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit, match="shared state backend"):
            main(["approval", "retire", "--kid", "k0", "--check", "--out", str(tmp_path / "ring.env")])
    finally:
        get_settings.cache_clear()
    assert not (tmp_path / "ring.env").exists()
