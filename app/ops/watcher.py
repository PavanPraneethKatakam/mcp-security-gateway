"""Outside watcher: decides, from outside the VM, whether the gateway is down or the audit copy is tampered with.

Run every 5 minutes by an Azure Function (``deploy/azure/watcher/``). The VM is usually stopped on purpose: a VM that
is not running is never an alert, and stopping it resolves an open ``gateway_down``. Health is judged only after the
VM has been running for 10 minutes, and two consecutive failed checks are needed.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.ops.alerts import IncidentBook, Notice, Observation, Thresholds
from app.ops.verify import VerifyResult

log = logging.getLogger("mcpgw.watcher")
STOP_RESOLVES = ("gateway_down", "audit_integrity", "vm_left_running")


class StateBlob:
    """The watcher's own state: one overwritable blob in the watcher container (the VM has no access to it).
    Errors never carry the SAS URL."""

    def __init__(self, container_url: str, name: str = "state.json", client: httpx.Client | None = None) -> None:
        parts = urlsplit(container_url)
        self._url = urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/") + "/" + name, parts.query, ""))
        self._client = client or httpx.Client(timeout=15)

    def _call(self, method: str, **kw: Any) -> httpx.Response:
        try:
            r = self._client.request(method, self._url, headers={"x-ms-version": "2023-11-03",
                                                                **kw.pop("headers", {})}, **kw)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"watcher state {method}: {type(exc).__name__}") from None
        if r.status_code not in (200, 201, 404):
            raise RuntimeError(f"watcher state {method}: HTTP {r.status_code}")
        return r

    def load(self) -> dict[str, Any]:
        r = self._call("GET")
        return {} if r.status_code == 404 else json.loads(r.content)

    def save(self, state: dict[str, Any]) -> None:
        self._call("PUT", content=json.dumps(state).encode(), headers={"x-ms-blob-type": "BlockBlob"})


def parse_power(instance_view: dict[str, Any]) -> tuple[str, float | None]:
    """(power state, time of the last provisioning change) from an ARM VM ``instanceView``."""
    status, since = "unknown", None
    for item in instance_view.get("statuses") or []:
        code = str(item.get("code", ""))
        if code.startswith("PowerState/"):
            status = code.split("/", 1)[1]
        elif code.startswith("ProvisioningState/") and item.get("time"):
            try:
                since = datetime.fromisoformat(str(item["time"]).replace("Z", "+00:00")).timestamp()
            except ValueError:
                since = None
    return status, since if status == "running" else None


def _track_live_epoch(result: VerifyResult, failures: dict[str, Any], observations: list[Observation]) -> None:
    """A change of the live epoch is a reset (or a rewrite disguised as one): reported from outside the VM."""
    live = getattr(result, "live_epoch", None)
    if not live:
        return
    seen = failures.get("live_epoch")
    if seen and seen != live:
        observations.append(Observation("audit_reset", True,
                                        f"the gateway's audit epoch changed ({seen[:8]}... -> {live[:8]}...): the "
                                        "audit store was reset; if nobody reset it, treat it as tampering"))
    failures["live_epoch"] = live


def watch_once(now: float, power: Callable[[], tuple[str, float | None]], health: Callable[[], bool],
               verify: Callable[[], VerifyResult] | None, book: IncidentBook, failures: dict[str, Any],
               thresholds: Thresholds | None = None) -> list[Notice]:
    t = thresholds or book.t or Thresholds()
    try:
        status, since = power()
    except Exception as exc:                       # noqa: BLE001 - an Azure API error is not a gateway outage
        log.warning("power state unavailable: %s", type(exc).__name__)
        return []
    if status != "running":
        failures.update(health=0, running_seen_at=None)
        for key in STOP_RESOLVES:
            book.clear(key)
        return book.update([], now)
    if failures.get("running_seen_at") is None:
        failures["running_seen_at"] = now
    started = since if since is not None else failures["running_seen_at"]
    running_for = now - started
    observations: list[Observation] = []
    if running_for >= t.down_grace:
        healthy = health()
        failures["health"] = 0 if healthy else int(failures.get("health", 0)) + 1
        if failures["health"] >= t.down_failures:
            observations.append(Observation("gateway_down", True,
                                            f"/healthz failed {failures['health']} times in a row while the VM is "
                                            f"running (for {int(running_for // 60)} min)"))
        result = None
        if verify is not None and healthy:
            # The live check needs the gateway; any failure here means "not verified this run", never an outage
            # verdict and never a lost health count.
            try:
                result = verify()
            except Exception as exc:              # noqa: BLE001
                log.warning("off-box verification unavailable: %s", type(exc).__name__)
        if result is not None:
            if not result.ok:
                observations.append(Observation("audit_integrity", True,
                                                "off-box verification failed:\n" + "\n".join(
                                                    f"- {p}" for p in result.problems[:10])))
            _track_live_epoch(result, failures, observations)
    if running_for > t.vm_left_running_after:
        observations.append(Observation("vm_left_running", True,
                                        f"the VM has been running for {running_for / 3600:.1f} h "
                                        "(cost reminder; deallocate it when you are done)"))
    return book.update(observations, now)
