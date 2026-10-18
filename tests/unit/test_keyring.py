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


def test_startup_ignores_expired_records_with_a_retired_kid(tmp_path):
    """Expiry is lazy: a long-expired PENDING record must not block startup after its key is retired."""
    db = tmp_path / "state.db"
    ring0 = Keyring.parse(f"k0:{OLD}")
    store0 = SQLiteStateStore(db, ring0)
    _, rec = _create(ApprovalManager(store0, 900, ring0))
    store0.update_pending(rec.approval_id, lambda r: setattr(r, "expires_at", 1.0) or True)
    ring1 = Keyring.parse(f"k1:{NEW}")
    assert check_keyring(SQLiteStateStore(db, ring1), ring1, allow_orphaned=False) == 0
