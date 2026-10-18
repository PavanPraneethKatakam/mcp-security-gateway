from __future__ import annotations

import importlib.util
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def ms():
    spec = importlib.util.spec_from_file_location("make_secrets", ROOT / "deploy/production/make_secrets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def deployment(tmp_path, ms):
    sdir = tmp_path / "secrets"
    sdir.mkdir()
    env = tmp_path / ".env.production"
    ms.write_env(env, {"GATEWAY_APPROVAL_SECRETS": "k1:" + "a" * 48, "REDIS_PASSWORD": "r" * 48,
                       "REDIS_ADMIN_PASSWORD": "o" * 48})
    return sdir, env


def test_ops_secrets_never_touch_argv_or_env_file(ms, deployment):
    sdir, env = deployment
    answers = iter(["owner@example.com", "sender@gmail.com"])
    ms.ops(sdir, env, ask=lambda prompt: next(answers), ask_secret=lambda prompt: "abcd efgh ijkl mnop")
    values = ms.read_env(env)
    assert values["OPS_ALERT_TO"] == "owner@example.com" and values["OPS_SMTP_USER"] == "sender@gmail.com"
    assert "abcd" not in env.read_text() and len(values["REDIS_BACKUP_PASSWORD"]) >= 32
    pw = sdir / "ops_smtp_password"
    assert pw.read_text() == "abcdefghijklmnop"                # spaces Google shows are removed
    assert stat.S_IMODE(pw.stat().st_mode) == 0o644            # readable by the container user (uid 10001)
    acl = (sdir / "users.acl").read_text()
    backup = acl.split("user backup")[1]
    assert "user backup on #" in acl and "+sync" in backup and "~" not in backup and "+@all" not in backup


def test_upgrade_adds_backup_password(ms, deployment):
    sdir, env = deployment
    ms.upgrade(sdir, env)
    assert "REDIS_BACKUP_PASSWORD" in ms.read_env(env)
    assert "user backup on #" in (sdir / "users.acl").read_text()


def test_ops_rejects_bad_address(ms, deployment):
    sdir, env = deployment
    answers = iter(["not-an-address", "sender@gmail.com"])
    with pytest.raises(SystemExit):
        ms.ops(sdir, env, ask=lambda prompt: next(answers), ask_secret=lambda prompt: "x" * 16)
