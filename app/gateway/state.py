"""Gateway state behind one abstraction: sessions, approvals, duplicate detection, rate limits.

``StateStore`` has three implementations:

* ``InMemoryStateStore`` — one process only (development and tests). Atomicity comes from a lock.
* ``SQLiteStateStore``   — a shared SQLite file (WAL mode). Every read-modify-write runs inside a
  ``BEGIN IMMEDIATE`` transaction and approval transitions are compare-and-set UPDATEs, so several
  gateway processes/replicas that share the file cannot approve or execute the same approval twice,
  lose approval state, or interleave session updates.
* ``RedisStateStore``    — a Redis server shared by gateway replicas on different hosts. Every
  read-modify-write is an optimistic ``WATCH``/``MULTI`` transaction (retried on conflict), so approval
  transitions stay compare-and-set; duplicate-request claims use ``SET NX`` with an expiry.

The raw request held for an approval is the only raw (unredacted) data the gateway keeps. It is
encrypted at rest (Fernet, key derived from the approval secret), never logged, and deleted as soon
as the approval is resolved or expires.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cryptography.fernet import InvalidToken

from app.gateway.keyring import Keyring
from app.mcp.schemas import ApprovalRecord, ApprovalStatus, HistoryEntry
from app.security.base import SessionState

SessionUpdate = Callable[[SessionState], None]
ApprovalCheck = Callable[[ApprovalRecord], bool]          # guard / update_pending: True = proceed / persist
ApprovalMutation = Callable[[ApprovalRecord], Any]


def session_to_json(state: SessionState) -> str:
    return json.dumps({"history": [h.model_dump(mode="json") for h in state.history],
                       "injection_taint": state.injection_taint, "pii_guard": state.pii_guard})


def session_from_json(text: str | None) -> SessionState:
    if not text:
        return SessionState()
    data = json.loads(text)
    return SessionState(history=[HistoryEntry(**h) for h in data.get("history", [])],
                        injection_taint=float(data.get("injection_taint", 0.0)),
                        pii_guard=bool(data.get("pii_guard", False)))


class StateStore(ABC):
    """Everything the gateway must share between requests (and, for shared backends, replicas)."""

    backend: str = "abstract"
    shared: bool = False

    def __init__(self, secret: "Keyring | str") -> None:
        # MultiFernet encrypts with the current key and decrypts with any key in the ring.
        self._crypto = Keyring.coerce(secret).multifernet()

    # ---------------------------------------------------------------- sessions
    @abstractmethod
    def get_session(self, key: str) -> SessionState:
        """Return a snapshot (a copy) of the session state."""

    @abstractmethod
    def update_session(self, key: str, fn: SessionUpdate) -> SessionState:
        """Atomically apply ``fn`` to the stored session and return the new state."""

    # ---------------------------------------------------------------- approvals
    @abstractmethod
    def create_approval(self, record: ApprovalRecord, raw_request_json: str) -> None: ...

    @abstractmethod
    def get_approval(self, approval_id: str) -> ApprovalRecord | None: ...

    @abstractmethod
    def list_approvals(self) -> list[ApprovalRecord]: ...

    @abstractmethod
    def transition(self, approval_id: str, to_status: ApprovalStatus, *, now: float,
                   decided_by: str | None = None, note: str | None = None,
                   resolution: str | None = None, extra: dict[str, Any] | None = None,
                   guard: ApprovalCheck | None = None, mutate: ApprovalMutation | None = None) -> bool:
        """Atomic compare-and-set PENDING -> ``to_status``. Returns False if the approval was not
        PENDING (already resolved/expired), for APPROVED if it had already expired, or if ``guard``
        returns False for the stored record. ``mutate`` changes the record in the same atomic step."""

    @abstractmethod
    def update_pending(self, approval_id: str, fn: ApprovalCheck) -> bool:
        """Atomically load a PENDING approval, call ``fn(rec)`` and persist the record only if it
        returns True. Returns False when the record is missing, not PENDING, or ``fn`` declined."""

    @abstractmethod
    def update_approval_result(self, approval_id: str, **fields: Any) -> None:
        """Record execution results on a resolved approval (never changes status)."""

    @abstractmethod
    def _raw_get(self, approval_id: str) -> bytes | None: ...

    @abstractmethod
    def delete_raw_request(self, approval_id: str) -> None: ...

    def get_raw_request(self, approval_id: str) -> str | None:
        blob = self._raw_get(approval_id)
        if blob is None:
            return None
        try:
            return self._crypto.decrypt(blob).decode()
        except InvalidToken:
            return None   # wrong key or tampered ciphertext: treated as missing (fail closed)

    def _encrypt(self, raw_request_json: str) -> bytes:
        return self._crypto.encrypt(raw_request_json.encode())

    def expire_due(self, now: float) -> list[ApprovalRecord]:
        """Transition every overdue PENDING approval to EXPIRED; returns the ones this call expired."""
        expired: list[ApprovalRecord] = []
        for rec in self.list_approvals():
            if rec.status == ApprovalStatus.PENDING and now >= rec.expires_at:
                if self.transition(rec.approval_id, ApprovalStatus.EXPIRED, now=now,
                                   decided_by="gateway", resolution="expired"):
                    self.delete_raw_request(rec.approval_id)
                    expired.append(self.get_approval(rec.approval_id) or rec)
        return expired

    # ------------------------------------------------------- duplicate requests
    @abstractmethod
    def claim_request(self, request_id: str, now: float, window: float) -> tuple[bool, str | None]:
        """Atomically claim ``request_id``. Returns (claimed, previous_response_json). A request id
        already claimed within ``window`` seconds is a duplicate (response may still be None while
        the original is in flight)."""

    @abstractmethod
    def store_response(self, request_id: str, response_json: str) -> None: ...

    # ---------------------------------------------------------------- rate limits
    @abstractmethod
    def take_token(self, bucket: str, capacity: float, per_seconds: float, now: float) -> tuple[bool, float]:
        """Token bucket. Returns (allowed, retry_after_seconds)."""

    @abstractmethod
    def clear(self) -> None:
        """Demo reset: sessions, approvals, raw requests, duplicate ids. Rate-limit buckets are
        security state and are deliberately kept (a reset must not reset its own rate limit)."""


def _bucket_step(tokens: float, updated: float, capacity: float, per_seconds: float,
                 now: float) -> tuple[bool, float, float]:
    rate = capacity / per_seconds
    tokens = min(capacity, tokens + max(0.0, now - updated) * rate)
    if tokens >= 1.0:
        return True, tokens - 1.0, 0.0
    return False, tokens, (1.0 - tokens) / rate


class InMemoryStateStore(StateStore):
    """Single-process store. Not for production (refused by ``build_state_store``)."""

    backend = "memory"
    shared = False

    def __init__(self, secret: "Keyring | str") -> None:
        super().__init__(secret)
        self._lock = threading.RLock()
        self._sessions: dict[str, str] = {}
        self._approvals: dict[str, ApprovalRecord] = {}
        self._raw: dict[str, bytes] = {}
        self._requests: dict[str, tuple[float, str | None]] = {}
        self._buckets: dict[str, tuple[float, float]] = {}

    def get_session(self, key: str) -> SessionState:
        with self._lock:
            return session_from_json(self._sessions.get(key))

    def update_session(self, key: str, fn: SessionUpdate) -> SessionState:
        with self._lock:
            state = session_from_json(self._sessions.get(key))
            fn(state)
            self._sessions[key] = session_to_json(state)
            return state

    def create_approval(self, record: ApprovalRecord, raw_request_json: str) -> None:
        with self._lock:
            if record.approval_id in self._approvals:
                raise ValueError("approval id collision")
            self._approvals[record.approval_id] = record.model_copy(deep=True)
            self._raw[record.approval_id] = self._encrypt(raw_request_json)

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        with self._lock:
            rec = self._approvals.get(approval_id)
            return rec.model_copy(deep=True) if rec else None

    def list_approvals(self) -> list[ApprovalRecord]:
        with self._lock:
            return [r.model_copy(deep=True) for r in self._approvals.values()]

    def transition(self, approval_id: str, to_status: ApprovalStatus, *, now: float,
                   decided_by: str | None = None, note: str | None = None,
                   resolution: str | None = None, extra: dict[str, Any] | None = None,
                   guard: ApprovalCheck | None = None, mutate: ApprovalMutation | None = None) -> bool:
        with self._lock:
            rec = self._approvals.get(approval_id)
            if rec is None or rec.status != ApprovalStatus.PENDING:
                return False
            if to_status == ApprovalStatus.APPROVED and now >= rec.expires_at:
                return False
            if guard is not None and not guard(rec.model_copy(deep=True)):
                return False
            rec = rec.model_copy(deep=True)
            rec.status, rec.decided_at, rec.decided_by = to_status, now, decided_by
            rec.note, rec.resolution = note, resolution
            for k, v in (extra or {}).items():
                setattr(rec, k, v)
            if mutate is not None:
                mutate(rec)
            self._approvals[approval_id] = rec
            return True

    def update_pending(self, approval_id: str, fn: ApprovalCheck) -> bool:
        with self._lock:
            rec = self._approvals.get(approval_id)
            if rec is None or rec.status != ApprovalStatus.PENDING:
                return False
            work = rec.model_copy(deep=True)                # fn may decline after partial edits
            if not fn(work):
                return False
            self._approvals[approval_id] = work
            return True

    def update_approval_result(self, approval_id: str, **fields: Any) -> None:
        with self._lock:
            rec = self._approvals.get(approval_id)
            if rec is not None:
                for k, v in fields.items():
                    setattr(rec, k, v)

    def _raw_get(self, approval_id: str) -> bytes | None:
        with self._lock:
            return self._raw.get(approval_id)

    def delete_raw_request(self, approval_id: str) -> None:
        with self._lock:
            self._raw.pop(approval_id, None)

    def claim_request(self, request_id: str, now: float, window: float) -> tuple[bool, str | None]:
        with self._lock:
            for rid in [k for k, (t, _) in self._requests.items() if now - t > window]:
                del self._requests[rid]
            if request_id in self._requests:
                return False, self._requests[request_id][1]
            self._requests[request_id] = (now, None)
            return True, None

    def store_response(self, request_id: str, response_json: str) -> None:
        with self._lock:
            t = self._requests.get(request_id, (time.time(), None))[0]
            self._requests[request_id] = (t, response_json)

    def take_token(self, bucket: str, capacity: float, per_seconds: float, now: float) -> tuple[bool, float]:
        with self._lock:
            tokens, updated = self._buckets.get(bucket, (capacity, now))
            ok, tokens, retry = _bucket_step(tokens, updated, capacity, per_seconds, now)
            self._buckets[bucket] = (tokens, now)
            return ok, retry

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._approvals.clear()
            self._raw.clear()
            self._requests.clear()


class SQLiteStateStore(StateStore):
    """Shared store in one SQLite file (WAL). Safe for several processes on the same host/volume."""

    backend = "sqlite"
    shared = True

    _SCHEMA = (
        "CREATE TABLE IF NOT EXISTS sessions (key TEXT PRIMARY KEY, body TEXT NOT NULL, updated REAL)",
        "CREATE TABLE IF NOT EXISTS approvals (approval_id TEXT PRIMARY KEY, status TEXT NOT NULL,"
        " expires_at REAL NOT NULL, created_at REAL NOT NULL, body TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS approval_raw (approval_id TEXT PRIMARY KEY, blob BLOB NOT NULL)",
        "CREATE TABLE IF NOT EXISTS requests (request_id TEXT PRIMARY KEY, ts REAL NOT NULL, response TEXT)",
        "CREATE TABLE IF NOT EXISTS buckets (bucket TEXT PRIMARY KEY, tokens REAL NOT NULL, updated REAL NOT NULL)",
    )

    def __init__(self, path: Path, secret: "Keyring | str") -> None:
        super().__init__(secret)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._tx() as c:
            for stmt in self._SCHEMA:
                c.execute(stmt)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.path), timeout=10.0, isolation_level=None,
                                   check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    class _Tx:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def __enter__(self) -> sqlite3.Connection:
            self.conn.execute("BEGIN IMMEDIATE")
            return self.conn

        def __exit__(self, exc_type: Any, *_: Any) -> None:
            self.conn.execute("ROLLBACK" if exc_type else "COMMIT")

    def _tx(self) -> "SQLiteStateStore._Tx":
        return self._Tx(self._conn())

    def get_session(self, key: str) -> SessionState:
        row = self._conn().execute("SELECT body FROM sessions WHERE key=?", (key,)).fetchone()
        return session_from_json(row[0] if row else None)

    def update_session(self, key: str, fn: SessionUpdate) -> SessionState:
        with self._tx() as c:
            row = c.execute("SELECT body FROM sessions WHERE key=?", (key,)).fetchone()
            state = session_from_json(row[0] if row else None)
            fn(state)
            c.execute("INSERT INTO sessions(key, body, updated) VALUES (?,?,?) "
                      "ON CONFLICT(key) DO UPDATE SET body=excluded.body, updated=excluded.updated",
                      (key, session_to_json(state), time.time()))
            return state

    def create_approval(self, record: ApprovalRecord, raw_request_json: str) -> None:
        with self._tx() as c:
            c.execute("INSERT INTO approvals VALUES (?,?,?,?,?)",
                      (record.approval_id, record.status.value, record.expires_at, record.created_at,
                       record.model_dump_json()))
            c.execute("INSERT INTO approval_raw VALUES (?,?)",
                      (record.approval_id, self._encrypt(raw_request_json)))

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        row = self._conn().execute("SELECT body FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
        return ApprovalRecord.model_validate_json(row[0]) if row else None

    def list_approvals(self) -> list[ApprovalRecord]:
        rows = self._conn().execute("SELECT body FROM approvals").fetchall()
        return [ApprovalRecord.model_validate_json(r[0]) for r in rows]

    def transition(self, approval_id: str, to_status: ApprovalStatus, *, now: float,
                   decided_by: str | None = None, note: str | None = None,
                   resolution: str | None = None, extra: dict[str, Any] | None = None,
                   guard: ApprovalCheck | None = None, mutate: ApprovalMutation | None = None) -> bool:
        with self._tx() as c:
            row = c.execute("SELECT body FROM approvals WHERE approval_id=? AND status=?",
                            (approval_id, ApprovalStatus.PENDING.value)).fetchone()
            if row is None:
                return False
            rec = ApprovalRecord.model_validate_json(row[0])
            if to_status == ApprovalStatus.APPROVED and now >= rec.expires_at:
                return False
            if guard is not None and not guard(rec):
                return False
            rec.status, rec.decided_at, rec.decided_by = to_status, now, decided_by
            rec.note, rec.resolution = note, resolution
            for k, v in (extra or {}).items():
                setattr(rec, k, v)
            if mutate is not None:
                mutate(rec)
            cur = c.execute("UPDATE approvals SET status=?, body=? WHERE approval_id=? AND status=?",
                            (to_status.value, rec.model_dump_json(), approval_id, ApprovalStatus.PENDING.value))
            return cur.rowcount == 1

    def update_pending(self, approval_id: str, fn: ApprovalCheck) -> bool:
        with self._tx() as c:
            row = c.execute("SELECT body FROM approvals WHERE approval_id=? AND status=?",
                            (approval_id, ApprovalStatus.PENDING.value)).fetchone()
            if row is None:
                return False
            rec = ApprovalRecord.model_validate_json(row[0])
            if not fn(rec):
                return False
            cur = c.execute("UPDATE approvals SET body=? WHERE approval_id=? AND status=?",
                            (rec.model_dump_json(), approval_id, ApprovalStatus.PENDING.value))
            return cur.rowcount == 1

    def update_approval_result(self, approval_id: str, **fields: Any) -> None:
        with self._tx() as c:
            row = c.execute("SELECT body FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
            if row is None:
                return
            rec = ApprovalRecord.model_validate_json(row[0])
            for k, v in fields.items():
                setattr(rec, k, v)
            c.execute("UPDATE approvals SET body=? WHERE approval_id=?", (rec.model_dump_json(), approval_id))

    def _raw_get(self, approval_id: str) -> bytes | None:
        row = self._conn().execute("SELECT blob FROM approval_raw WHERE approval_id=?", (approval_id,)).fetchone()
        return bytes(row[0]) if row else None

    def delete_raw_request(self, approval_id: str) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM approval_raw WHERE approval_id=?", (approval_id,))

    def claim_request(self, request_id: str, now: float, window: float) -> tuple[bool, str | None]:
        with self._tx() as c:
            c.execute("DELETE FROM requests WHERE ts < ?", (now - window,))
            row = c.execute("SELECT response FROM requests WHERE request_id=?", (request_id,)).fetchone()
            if row is not None:
                return False, row[0]
            c.execute("INSERT INTO requests(request_id, ts, response) VALUES (?,?,NULL)", (request_id, now))
            return True, None

    def store_response(self, request_id: str, response_json: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE requests SET response=? WHERE request_id=?", (response_json, request_id))

    def take_token(self, bucket: str, capacity: float, per_seconds: float, now: float) -> tuple[bool, float]:
        with self._tx() as c:
            row = c.execute("SELECT tokens, updated FROM buckets WHERE bucket=?", (bucket,)).fetchone()
            tokens, updated = (row if row else (capacity, now))
            ok, tokens, retry = _bucket_step(tokens, updated, capacity, per_seconds, now)
            c.execute("INSERT INTO buckets(bucket, tokens, updated) VALUES (?,?,?) ON CONFLICT(bucket) "
                      "DO UPDATE SET tokens=excluded.tokens, updated=excluded.updated", (bucket, tokens, now))
            return ok, retry

    def clear(self) -> None:
        with self._tx() as c:
            for table in ("sessions", "approvals", "approval_raw", "requests"):
                c.execute(f"DELETE FROM {table}")  # noqa: S608 — fixed table names


class RedisStateStore(StateStore):
    """Shared store in Redis (multi-host). Keys live under ``prefix``; values are JSON (sessions,
    approval records) or Fernet ciphertext (held requests)."""

    backend = "redis"
    shared = True
    MAX_RETRIES = 64

    def __init__(self, url: str, secret: "Keyring | str", prefix: str = "mcpgw", client: Any = None) -> None:
        super().__init__(secret)
        import redis

        self._redis_mod = redis
        self.r = client if client is not None else redis.Redis.from_url(url, socket_timeout=5.0)
        self.r.ping()                                     # fail at startup, not on the first request
        self.p = prefix

    def _k(self, *parts: str) -> str:
        return ":".join((self.p, *parts))

    def _atomic(self, keys: list[str], fn: Callable[[Any], Any]) -> Any:
        """Run ``fn(pipe)`` as an optimistic transaction on ``keys``. ``fn`` reads in immediate mode,
        then calls ``pipe.multi()`` and queues writes; a concurrent write to a watched key retries."""
        for _ in range(self.MAX_RETRIES):
            with self.r.pipeline() as pipe:
                try:
                    pipe.watch(*keys)
                    result = fn(pipe)
                    if pipe.explicit_transaction:
                        pipe.execute()
                    return result
                except self._redis_mod.WatchError:
                    continue
        raise RuntimeError("state store: too much contention on " + ", ".join(keys))

    # ---------------------------------------------------------------- sessions
    def get_session(self, key: str) -> SessionState:
        raw = self.r.get(self._k("session", key))
        return session_from_json(raw.decode() if raw else None)

    def update_session(self, key: str, fn: SessionUpdate) -> SessionState:
        k = self._k("session", key)

        def tx(pipe: Any) -> SessionState:
            raw = pipe.get(k)
            state = session_from_json(raw.decode() if raw else None)
            fn(state)
            pipe.multi()
            pipe.set(k, session_to_json(state))
            return state

        return self._atomic([k], tx)

    # ---------------------------------------------------------------- approvals
    def create_approval(self, record: ApprovalRecord, raw_request_json: str) -> None:
        k = self._k("approval", record.approval_id)
        if not self.r.set(k, record.model_dump_json(), nx=True):
            raise ValueError("approval id collision")
        self.r.set(self._k("raw", record.approval_id), self._encrypt(raw_request_json))
        self.r.sadd(self._k("approvals"), record.approval_id)

    def get_approval(self, approval_id: str) -> ApprovalRecord | None:
        raw = self.r.get(self._k("approval", approval_id))
        return ApprovalRecord.model_validate_json(raw) if raw else None

    def list_approvals(self) -> list[ApprovalRecord]:
        ids = sorted(i.decode() for i in self.r.smembers(self._k("approvals")))
        raws = self.r.mget([self._k("approval", i) for i in ids]) if ids else []
        return [ApprovalRecord.model_validate_json(x) for x in raws if x]

    def transition(self, approval_id: str, to_status: ApprovalStatus, *, now: float,
                   decided_by: str | None = None, note: str | None = None,
                   resolution: str | None = None, extra: dict[str, Any] | None = None,
                   guard: ApprovalCheck | None = None, mutate: ApprovalMutation | None = None) -> bool:
        k = self._k("approval", approval_id)

        def tx(pipe: Any) -> bool:
            raw = pipe.get(k)
            if raw is None:
                return False
            rec = ApprovalRecord.model_validate_json(raw)
            if rec.status != ApprovalStatus.PENDING:
                return False
            if to_status == ApprovalStatus.APPROVED and now >= rec.expires_at:
                return False
            if guard is not None and not guard(rec):
                return False
            rec.status, rec.decided_at, rec.decided_by = to_status, now, decided_by
            rec.note, rec.resolution = note, resolution
            for key, v in (extra or {}).items():
                setattr(rec, key, v)
            if mutate is not None:
                mutate(rec)
            pipe.multi()
            pipe.set(k, rec.model_dump_json())
            return True

        return self._atomic([k], tx)

    def update_pending(self, approval_id: str, fn: ApprovalCheck) -> bool:
        k = self._k("approval", approval_id)

        def tx(pipe: Any) -> bool:
            raw = pipe.get(k)
            if raw is None:
                return False
            rec = ApprovalRecord.model_validate_json(raw)
            if rec.status != ApprovalStatus.PENDING or not fn(rec):
                return False
            pipe.multi()
            pipe.set(k, rec.model_dump_json())
            return True

        return self._atomic([k], tx)

    def update_approval_result(self, approval_id: str, **fields: Any) -> None:
        k = self._k("approval", approval_id)

        def tx(pipe: Any) -> None:
            raw = pipe.get(k)
            if raw is None:
                return
            rec = ApprovalRecord.model_validate_json(raw)
            for key, v in fields.items():
                setattr(rec, key, v)
            pipe.multi()
            pipe.set(k, rec.model_dump_json())

        self._atomic([k], tx)

    def _raw_get(self, approval_id: str) -> bytes | None:
        return self.r.get(self._k("raw", approval_id))

    def delete_raw_request(self, approval_id: str) -> None:
        self.r.delete(self._k("raw", approval_id))

    # ------------------------------------------------------- duplicate requests
    def claim_request(self, request_id: str, now: float, window: float) -> tuple[bool, str | None]:
        k = self._k("request", request_id)
        ttl_ms = max(1, int(window * 1000))
        if self.r.set(k, b"", nx=True, px=ttl_ms):
            return True, None
        raw = self.r.get(k)
        return False, (raw.decode() or None) if raw is not None else None

    def store_response(self, request_id: str, response_json: str) -> None:
        self.r.set(self._k("request", request_id), response_json, xx=True, keepttl=True)

    # ---------------------------------------------------------------- rate limits
    def take_token(self, bucket: str, capacity: float, per_seconds: float, now: float) -> tuple[bool, float]:
        k = self._k("bucket", bucket)

        def tx(pipe: Any) -> tuple[bool, float]:
            raw = pipe.get(k)
            tokens, updated = json.loads(raw) if raw else (capacity, now)
            ok, tokens, retry = _bucket_step(tokens, updated, capacity, per_seconds, now)
            pipe.multi()
            pipe.set(k, json.dumps([tokens, now]), ex=max(60, int(per_seconds * 4)))
            return ok, retry

        return self._atomic([k], tx)

    def clear(self) -> None:
        for kind in ("session", "approval", "raw", "request"):
            for key in self.r.scan_iter(match=self._k(kind, "*"), count=500):
                self.r.delete(key)
        self.r.delete(self._k("approvals"))


def build_state_store(backend: str, path: Path, secret: "Keyring | str", production: bool,
                      redis_url: str | None = None, redis_prefix: str = "mcpgw") -> StateStore:
    """Create the configured store. Production refuses the single-process in-memory backend."""
    if backend == "sqlite":
        return SQLiteStateStore(path, secret)
    if backend == "redis":
        if not redis_url:
            raise RuntimeError("GATEWAY_STATE_BACKEND=redis requires GATEWAY_REDIS_URL")
        return RedisStateStore(redis_url, secret, prefix=redis_prefix)
    if backend == "memory":
        if production:
            raise RuntimeError("GATEWAY_STATE_BACKEND=memory is not allowed in production "
                               "(approvals and sessions would not be shared or durable); use sqlite or redis")
        return InMemoryStateStore(secret)
    raise ValueError(f"unknown state backend {backend!r}")
