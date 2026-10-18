from __future__ import annotations

import re

from fastapi.testclient import TestClient

from app.gateway.store import GENESIS, TABLES, EventStore, chain_step
from app.mcp.schemas import Decision, RiskExplanation, SecurityEvent


def _event(i: int) -> SecurityEvent:
    return SecurityEvent(request_id=f"r{i}", agent_id="research-agent", session_id="s", tool="read_file",
                         parameters={}, scores={}, composite_score=0.1, decision=Decision.ALLOW,
                         explanation=RiskExplanation(final_score=0.1, decision=Decision.ALLOW, weighted_score=0.1,
                                                     peak_score=0.1))


def _fill(store: EventStore) -> None:
    events = [_event(i) for i in range(3)]
    for e in events:
        store.add(e)
    store.annotate(events[0].event_id, "approval_approved", {"executed": True})
    store.annotate(events[1].event_id, "output_taint", {"reason": "x"})
    store.audit("auth_failure", principal=None, reason="bad key")
    store.audit("approval_requested", principal="op", event_id=events[2].event_id, approval_id="a1")


def test_chain_step_matches_verify_integrity(tmp_path):
    store = EventStore(tmp_path / "a.db")
    _fill(store)
    heads = store.heads()
    assert store.verify_integrity()["ok"]
    for table in TABLES:
        prev = GENESIS
        rows = store.rows_after(table, 0, 100)
        assert rows and [r["rowid"] for r in rows] == sorted(r["rowid"] for r in rows)
        for row in rows:
            prev = chain_step(table, prev, row)
            assert prev == row["chain_hash"]
        assert heads["tables"][table] == {"rows": len(rows), "last_rowid": rows[-1]["rowid"], "chain_hash": prev}


def test_epoch_is_stable_and_changes_on_clear(tmp_path):
    a = EventStore(tmp_path / "a.db")
    epoch = a.epoch
    assert re.fullmatch(r"[0-9a-f]{32}", epoch)
    assert EventStore(tmp_path / "a.db").epoch == epoch
    _fill(a)
    a.clear()
    assert a.epoch != epoch
    assert EventStore(tmp_path / "a.db").epoch == a.epoch
    for table in TABLES:
        assert a.heads()["tables"][table] == {"rows": 0, "last_rowid": 0, "chain_hash": GENESIS}


def test_chain_at(tmp_path):
    store = EventStore(tmp_path / "a.db")
    _fill(store)
    store.audit("rate_limited", principal="p")
    rows = store.rows_after("audit_log", 0, 100)
    assert len(rows) == 3
    assert store.chain_at("audit_log", 0) == GENESIS
    assert store.chain_at("audit_log", 2) == rows[1]["chain_hash"]
    assert store.chain_at("audit_log", 3) == store.heads()["tables"]["audit_log"]["chain_hash"]
    assert store.chain_at("audit_log", 4) is None


def test_audit_heads_endpoint():
    from app.main import app

    with TestClient(app) as client:
        client.post("/admin/reset")
        client.post("/evaluate", json={"agent_id": "research-agent", "tool": "read_file",
                                       "parameters": {"path": "notes/meeting_notes.txt"}})
        r = client.get("/audit/heads", params={"at": "audit_log:1,events:0"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body["tables"]) == set(TABLES) and re.fullmatch(r"[0-9a-f]{32}", body["epoch"])
        assert re.fullmatch(r"[0-9a-f]{64}", body["at"]["audit_log"]) and body["at"]["events"] == GENESIS
        assert client.get("/audit/heads", params={"at": "bogus:1"}).status_code == 400
        assert client.get("/audit/heads", params={"at": "events:x"}).status_code == 400


def test_heads_is_a_snapshot_across_processes(tmp_path, monkeypatch):
    """A gateway append committed between heads()'s statements must not pair row N with the hash of row N+1."""
    reader = EventStore(tmp_path / "a.db")
    writer = EventStore(tmp_path / "a.db")                     # another process in production
    writer.audit("auth_failure", principal="p0", reason="x")
    original = EventStore._last_chain
    fired = []

    def interleave(self, table):
        if self is reader and table == "audit_log" and not fired:
            fired.append(1)
            writer.audit("auth_failure", principal="p1", reason="x")
        return original(self, table)

    monkeypatch.setattr(EventStore, "_last_chain", interleave)
    heads = reader.heads()
    monkeypatch.undo()
    assert fired
    n = heads["tables"]["audit_log"]["rows"]
    assert heads["tables"]["audit_log"]["chain_hash"] == reader.chain_at("audit_log", n)
