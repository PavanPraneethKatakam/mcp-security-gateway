"""Consistent backups of the audit store (and Redis) to a create-only object store, and verified restores.

A backup is ``backups/<id>.tar.gz`` followed by ``backups/<id>.manifest.json`` (written last: a backup without a
manifest is incomplete). The audit store is copied with SQLite's online backup API (consistent while the gateway
writes) and must verify before anything is uploaded; Redis is snapshotted over the network (SYNC, like ``redis-cli --rdb``). Secrets are never backed
up (they live in ``.env.production`` / ``secrets/``).
"""

from __future__ import annotations

import hashlib
import io
import json
import socket
import sqlite3
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from app import __version__
from app.gateway.store import GENESIS, TABLES, EventStore
from app.ops.objectstore import ObjectStore
from app.ops.verify import shipped_chains

DB_NAME, REDIS_NAME = "audit_events.db", "redis-dump.rdb"
SNAPSHOT_TIMEOUT = 120.0


class BackupError(Exception):
    pass


class RestoreError(Exception):
    pass


@dataclass
class Manifest:
    backup_id: str
    created_at: float
    files: dict[str, dict[str, Any]]
    heads: dict[str, Any]
    archive_sha256: str = ""
    gateway_version: str = field(default=__version__)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, data: bytes | str) -> "Manifest":
        return cls(**json.loads(data))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_sqlite(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise BackupError(f"audit store {src} not found")
    # mode=rw: never create an empty database where the audit store should be.
    source = sqlite3.connect(f"file:{src}?mode=rw", uri=True, timeout=30.0)
    try:
        target = sqlite3.connect(str(dst))
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()


def _resp(*args: str) -> bytes:
    out = [f"*{len(args)}\r\n".encode()]
    for arg in args:
        data = arg.encode()
        out.append(b"$%d\r\n%s\r\n" % (len(data), data))
    return b"".join(out)


def _snapshot_redis(url: str, dst: Path, timeout: float = SNAPSHOT_TIMEOUT) -> None:
    """Fetch an RDB snapshot over the network like ``redis-cli --rdb`` (SYNC): no access to Redis's files, which in
    Docker belong to another user. The ACL user needs only SYNC, REPLCONF and PING."""
    parts = urlsplit(url)
    deadline = time.time() + timeout
    with socket.create_connection((parts.hostname or "localhost", parts.port or 6379), timeout=30) as sock:
        reader = sock.makefile("rb")

        def line() -> bytes:
            return reader.readline().rstrip(b"\r\n")

        if parts.password:
            sock.sendall(_resp("AUTH", *([unquote(parts.username)] if parts.username else []), unquote(parts.password)))
            if not line().startswith(b"+OK"):
                raise BackupError("redis authentication failed")
        sock.sendall(_resp("REPLCONF", "rdb-only", "1"))
        line()                                            # +OK on Redis >= 7; an error on older servers is fine
        sock.sendall(_resp("SYNC"))
        header = b""
        while not header:                                  # the server sends bare newlines while it prepares
            if time.time() > deadline:
                raise BackupError("redis snapshot did not start in time")
            header = line()
        if header.startswith(b"-"):
            raise BackupError(f"redis refused the snapshot: {header[:60].decode(errors='replace')}")
        if not header.startswith(b"$"):
            raise BackupError("unexpected reply from redis")
        with dst.open("wb") as out:
            if header.startswith(b"$EOF:"):               # diskless replication: payload ends with a 40-byte marker
                mark, tail = header[5:], b""
                while True:
                    chunk = reader.read1(1 << 16)
                    if not chunk or time.time() > deadline:
                        raise BackupError("redis snapshot ended early")
                    data = tail + chunk
                    if data.endswith(mark):
                        out.write(data[:-len(mark)])
                        break
                    out.write(data[:-len(mark)])
                    tail = data[-len(mark):]
            else:
                remaining = int(header[1:])
                while remaining:
                    chunk = reader.read(min(remaining, 1 << 16))
                    if not chunk or time.time() > deadline:
                        raise BackupError("redis snapshot ended early")
                    out.write(chunk)
                    remaining -= len(chunk)


def run_backup(db_path: Path, store: ObjectStore, now: float, redis_url: str | None = None) -> Manifest:
    backup_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
    with tempfile.TemporaryDirectory(prefix="mcpgw-backup-") as tmp:
        work = Path(tmp)
        _snapshot_sqlite(Path(db_path), work / DB_NAME)
        copy = EventStore(work / DB_NAME)
        report = copy.verify_integrity()
        if not report["ok"]:
            bad = {t: r["first_bad"] for t, r in report["tables"].items() if not r["ok"]}
            raise BackupError(f"audit store failed its integrity check, not backed up: {bad}")
        heads = copy.heads()
        del copy
        if redis_url:
            _snapshot_redis(redis_url, work / REDIS_NAME)
        names = [n for n in (DB_NAME, REDIS_NAME) if (work / n).exists()]
        files = {n: {"size": (work / n).stat().st_size, "sha256": _sha256(work / n)} for n in names}
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for n in names:
                tar.add(work / n, arcname=n)
        data = archive.getvalue()
    manifest = Manifest(backup_id, now, files, heads, hashlib.sha256(data).hexdigest())
    store.put(f"backups/{backup_id}.tar.gz", data)
    store.put(f"backups/{backup_id}.manifest.json", manifest.to_json().encode())
    return manifest


def list_backups(store: ObjectStore) -> list[str]:
    return [n[len("backups/"):-len(".manifest.json")] for n in store.list("backups/") if n.endswith(".manifest.json")]


def last_success(store: ObjectStore) -> float | None:
    ids = list_backups(store)
    return Manifest.from_json(store.get(f"backups/{ids[-1]}.manifest.json")).created_at if ids else None


def restore(store: ObjectStore, backup_id: str, target: Path, offbox: ObjectStore | None = None) -> dict[str, Any]:
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        raise RestoreError(f"target {target} is not empty")
    manifest = Manifest.from_json(store.get(f"backups/{backup_id}.manifest.json"))
    data = store.get(f"backups/{backup_id}.tar.gz")
    if hashlib.sha256(data).hexdigest() != manifest.archive_sha256:
        raise RestoreError("archive checksum does not match the manifest")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = [m for m in tar.getmembers() if m.name in manifest.files and m.isfile()]
        if {m.name for m in members} != set(manifest.files):
            raise RestoreError("archive contents do not match the manifest")
        tar.extractall(target, members=members, filter="data")
    for name, meta in manifest.files.items():
        if _sha256(target / name) != meta["sha256"]:
            raise RestoreError(f"{name}: checksum does not match the manifest")
    restored = EventStore(target / DB_NAME)
    problems: list[str] = []
    report = restored.verify_integrity()
    if not report["ok"]:
        problems.append(f"restored audit store does not verify: {report['tables']}")
    heads = restored.heads()
    if heads != manifest.heads:
        problems.append("restored chain heads differ from the manifest")
    if offbox is not None:
        chains = shipped_chains(offbox, heads["epoch"])
        for t in TABLES:
            n = min(len(chains[t]), heads["tables"][t]["rows"])
            expected = chains[t][n - 1] if n else GENESIS
            if restored.chain_at(t, n) != expected:
                problems.append(f"off-box copy disagrees with the restored {t} at row {n}")
    return {"ok": not problems, "heads": heads, "problems": problems, "manifest": asdict(manifest)}
