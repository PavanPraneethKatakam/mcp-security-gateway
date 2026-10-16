"""SessionState serialisation: the sticky pii_guard flag survives every state backend."""

from __future__ import annotations

import json

import pytest

from app.gateway.state import InMemoryStateStore, SQLiteStateStore, session_from_json, session_to_json
from app.security.base import SessionState


def test_pii_guard_round_trips_through_json():
    assert session_from_json(session_to_json(SessionState(pii_guard=True))).pii_guard is True


def test_missing_pii_guard_reads_as_false():
    old = json.dumps({"history": [], "injection_taint": 0.3})
    assert session_from_json(old).pii_guard is False


@pytest.mark.parametrize("make", [lambda p: InMemoryStateStore("s" * 32),
                                  lambda p: SQLiteStateStore(p / "state.db", "s" * 32)])
def test_store_persists_pii_guard(tmp_path, make):
    store = make(tmp_path)
    store.update_session("k", lambda s: setattr(s, "pii_guard", True))
    assert store.get_session("k").pii_guard is True
    store.clear()
    assert store.get_session("k").pii_guard is False
