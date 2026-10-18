from __future__ import annotations

import hashlib
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

from app.gateway.store import EventStore
from app.ops.backup import restore, run_backup
from app.ops.objectstore import LocalObjectStore

ROOT = Path(__file__).resolve().parents[2]
BACKUP_PW = "b" * 32


@pytest.fixture
def redis_url(tmp_path):
    """redis-server with the production ACL template's `backup` user; its data directory is not readable by us."""
    redis = pytest.importorskip("redis")
    if shutil.which("redis-server") is None:
        pytest.skip("redis-server not installed")
    template = (ROOT / "deploy/production/redis-users.acl.template").read_text()
    backup_line = next(line for line in template.splitlines() if line.startswith("user backup"))
    acl = tmp_path / "users.acl"
    acl.write_text("user default on nopass ~* &* +@all\n" +
                   backup_line.replace("{BACKUP_REDIS_PASSWORD_SHA256}", hashlib.sha256(BACKUP_PW.encode()).hexdigest())
                   + "\n")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    data = tmp_path / "redisdata"
    data.mkdir()
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--bind", "127.0.0.1", "--save", "",
                             "--appendonly", "yes", "--dir", str(data), "--aclfile", str(acl)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = redis.Redis(host="127.0.0.1", port=port)
    deadline = time.time() + 10
    while True:
        try:
            client.ping()
            break
        except Exception:
            if time.time() > deadline:
                proc.kill()
                pytest.skip("redis-server did not start")
            time.sleep(0.05)
    client.set("mcpgw:approval:x", b"pending")
    try:
        yield f"redis://backup:{BACKUP_PW}@127.0.0.1:{port}/0"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_redis_snapshot_is_fetched_over_the_network(tmp_path, redis_url):
    """No access to Redis's files (in Docker they belong to another user): the snapshot comes over the wire."""
    db = EventStore(tmp_path / "audit_events.db")
    db.audit("auth_failure", principal="p")
    store = LocalObjectStore(tmp_path / "backups")
    m = run_backup(tmp_path / "audit_events.db", store, now=1_760_000_000.0, redis_url=redis_url)
    assert set(m.files) == {"audit_events.db", "redis-dump.rdb"} and m.files["redis-dump.rdb"]["size"] > 0
    report = restore(store, m.backup_id, tmp_path / "restored")
    rdb = (tmp_path / "restored" / "redis-dump.rdb").read_bytes()
    assert report["ok"] and rdb.startswith(b"REDIS") and b"mcpgw:approval:x" in rdb


def test_backup_user_cannot_read_keys(redis_url):
    import redis

    client = redis.Redis.from_url(redis_url)
    with pytest.raises(redis.exceptions.NoPermissionError):
        client.get("mcpgw:approval:x")
