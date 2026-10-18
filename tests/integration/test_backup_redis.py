from __future__ import annotations

import shutil
import socket
import subprocess
import time

import pytest

from app.gateway.store import EventStore
from app.ops.backup import restore, run_backup
from app.ops.objectstore import LocalObjectStore


@pytest.fixture
def redis_dir(tmp_path):
    redis = pytest.importorskip("redis")
    if shutil.which("redis-server") is None:
        pytest.skip("redis-server not installed")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    data = tmp_path / "redisdata"
    data.mkdir()
    proc = subprocess.Popen(["redis-server", "--port", str(port), "--bind", "127.0.0.1", "--save", "",
                             "--appendonly", "yes", "--dir", str(data)],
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
        yield f"redis://127.0.0.1:{port}/0", data
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_backup_includes_redis_dump(tmp_path, redis_dir):
    url, data = redis_dir
    db = EventStore(tmp_path / "audit_events.db")
    db.audit("auth_failure", principal="p")
    store = LocalObjectStore(tmp_path / "backups")
    m = run_backup(tmp_path / "audit_events.db", store, now=1_760_000_000.0, redis_url=url, redis_dump_dir=data)
    assert set(m.files) == {"audit_events.db", "redis-dump.rdb"} and m.files["redis-dump.rdb"]["size"] > 0
    report = restore(store, m.backup_id, tmp_path / "restored")
    assert report["ok"] and (tmp_path / "restored" / "redis-dump.rdb").read_bytes().startswith(b"REDIS")
