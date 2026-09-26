"""Executable demo scenarios. Each module exposes TITLE, EXPECTED and ``async run(gateway) -> dict``."""

from scenarios import (
    anomalous_behavior,
    cross_signal,
    external_communication,
    normal,
    pii_exfiltration,
    privilege_escalation,
    prompt_injection,
)

SCENARIOS = {
    "normal": normal,
    "prompt_injection": prompt_injection,
    "privilege_escalation": privilege_escalation,
    "pii_exfiltration": pii_exfiltration,
    "anomalous_behavior": anomalous_behavior,
    "cross_signal": cross_signal,
    "external_communication": external_communication,
}
