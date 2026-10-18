"""Outside watcher: decides, from outside the VM, whether the gateway is down or the audit copy is tampered with.

Run every 5 minutes by an Azure Function (``deploy/azure/watcher/``). The VM is usually stopped on purpose: a VM that
is not running is never an alert, and stopping it resolves an open ``gateway_down``. Health is judged only after the
VM has been running for 10 minutes, and two consecutive failed checks are needed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any

from app.ops.alerts import IncidentBook, Notice, Observation, Thresholds
from app.ops.verify import VerifyResult

log = logging.getLogger("mcpgw.watcher")
STOP_RESOLVES = ("gateway_down", "audit_integrity", "vm_left_running")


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
        failures["health"] = 0 if health() else int(failures.get("health", 0)) + 1
        if failures["health"] >= t.down_failures:
            observations.append(Observation("gateway_down", True,
                                            f"/healthz failed {failures['health']} times in a row while the VM is "
                                            f"running (for {int(running_for // 60)} min)"))
        if verify is not None:
            result = verify()
            if not result.ok:
                observations.append(Observation("audit_integrity", True,
                                                "off-box verification failed:\n" + "\n".join(
                                                    f"- {p}" for p in result.problems[:10])))
    if running_for > t.vm_left_running_after:
        observations.append(Observation("vm_left_running", True,
                                        f"the VM has been running for {running_for / 3600:.1f} h "
                                        "(cost reminder; deallocate it when you are done)"))
    return book.update(observations, now)
