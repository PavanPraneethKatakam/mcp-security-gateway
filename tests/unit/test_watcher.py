from __future__ import annotations

import pytest

from app.ops.alerts import IncidentBook, Thresholds
from app.ops.verify import VerifyResult
from app.ops.watcher import parse_power, watch_once

T = Thresholds()
T0 = 1_800_000_000.0


class World:
    def __init__(self) -> None:
        self.status, self.since, self.healthy, self.verify_ok = "running", T0 - 3600, True, True

    def power(self):
        return self.status, self.since

    def health(self):
        return self.healthy

    def verify(self):
        return VerifyResult(ok=self.verify_ok, problems=[] if self.verify_ok else ["live chain diverges in audit_log"])


@pytest.fixture
def run(tmp_path):
    world, book, failures = World(), IncidentBook(tmp_path / "book.json"), {}

    def step(now, sent=True):
        notices = watch_once(now, world.power, world.health, world.verify, book, failures)
        if sent:
            for n in notices:
                book.mark_sent(n, now)
        return [(n.kind, n.key) for n in notices]

    return world, step


def test_stopped_vm_never_alerts(run):
    world, step = run
    world.status, world.healthy, world.verify_ok = "deallocated", False, False
    for k in range(50):
        assert step(T0 + 300 * k) == []


def test_running_under_10_min_no_verdict(run):
    world, step = run
    world.since, world.healthy = T0 - 120, False
    assert step(T0) == [] and step(T0 + 300) == []           # 2 failures, but within 10 min of start
    assert step(T0 + 600) == []                              # first failure after the grace period
    assert step(T0 + 900) == [("started", "gateway_down")]


def test_two_failures_open_down_once(run):
    world, step = run
    world.healthy = False
    assert step(T0) == []
    assert step(T0 + 300) == [("started", "gateway_down")]
    for k in range(2, 12):
        assert step(T0 + 300 * k) == []


def test_recovery_resolves(run):
    world, step = run
    world.healthy = False
    step(T0)
    step(T0 + 300)
    world.healthy = True
    assert step(T0 + 600) == []
    assert step(T0 + 600 + T.resolve_after + 1) == [("resolved", "gateway_down")]


def test_deliberate_stop_resolves_down_incident(run):
    world, step = run
    world.healthy = False
    step(T0)
    assert step(T0 + 300) == [("started", "gateway_down")]
    world.status = "deallocated"
    assert step(T0 + 600) == [("resolved", "gateway_down")]
    for k in range(3, 30):
        assert step(T0 + 300 * k) == []


def test_left_running_reminder_every_12h(run):
    world, step = run
    world.since = T0
    sent = []
    for k in range(0, 12 * 37):                              # 37 hours in 5-minute steps
        sent += [(T0 + 300 * k, kind) for kind, key in step(T0 + 300 * k) if key == "vm_left_running"]
    assert [kind for _, kind in sent] == ["started", "reminder", "reminder"]
    assert sent[0][0] > T0 + 12 * 3600 and sent[1][0] - sent[0][0] == pytest.approx(12 * 3600, abs=600)


def test_verify_problem_opens_audit_integrity(run):
    world, step = run
    world.verify_ok = False
    assert step(T0) == [("started", "audit_integrity")]


def test_power_check_failure_is_not_an_outage(run, tmp_path):
    world, step = run

    def broken():
        raise OSError("ARM unreachable")

    world.power = broken
    world.healthy = False
    assert step(T0) == [] and step(T0 + 300) == []


@pytest.mark.parametrize("statuses,expected", [
    ([{"code": "ProvisioningState/succeeded", "time": "2026-10-18T10:00:00.1234567+00:00"},
      {"code": "PowerState/running", "displayStatus": "VM running"}], ("running", 1792317600.1234567)),
    ([{"code": "PowerState/deallocated"}, {"code": "ProvisioningState/succeeded"}], ("deallocated", None)),
    ([{"code": "PowerState/starting"}], ("starting", None)),
    ([], ("unknown", None)),
])
def test_function_power_state_parsing(statuses, expected):
    status, since = parse_power({"statuses": statuses})
    assert status == expected[0]
    assert since == (pytest.approx(expected[1]) if expected[1] else None)


def test_verify_error_does_not_hide_an_outage(run):
    """The live chain check fails exactly when the gateway is down; that must not stop gateway_down."""
    world, step = run
    world.healthy = False

    def broken_verify():
        raise RuntimeError("GET /audit/heads: ConnectError")

    world.verify = broken_verify
    assert step(T0) == []
    assert step(T0 + 300) == [("started", "gateway_down")]


def test_verify_skipped_while_unhealthy(run):
    world, step = run
    calls = []
    world.healthy = False
    original = world.verify
    world.verify = lambda: calls.append(1) or original()
    step(T0)
    assert calls == []


def test_live_epoch_change_is_reported_from_outside(run):
    world, step = run
    world.verify = lambda: VerifyResult(ok=True, live_epoch="a" * 32)
    assert step(T0) == []
    world.verify = lambda: VerifyResult(ok=True, live_epoch="b" * 32)
    assert step(T0 + 300) == [("started", "audit_reset")]


def test_state_blob_round_trip_and_hidden_sas():
    import httpx

    from app.ops.watcher import StateBlob

    blobs: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if "fail" in request.url.path:
            return httpx.Response(403, request=request)
        key = request.url.path
        if request.method == "PUT":
            blobs[key] = request.content
            return httpx.Response(201, request=request)
        return httpx.Response(200, content=blobs[key], request=request) if key in blobs else httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    blob = StateBlob("https://acct.blob.core.windows.net/watcher?sv=1&sig=SECRET", client=client)
    assert blob.load() == {}
    blob.save({"failures": {"health": 1}})
    assert blob.load() == {"failures": {"health": 1}}
    bad = StateBlob("https://acct.blob.core.windows.net/fail?sv=1&sig=SECRET", client=client)
    with pytest.raises(RuntimeError) as err:
        bad.load()
    assert "SECRET" not in str(err.value) and "sig=" not in str(err.value)
