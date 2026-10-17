# Argument policy — evaluation impact

Branch `feature/argument-policy`, 2026-10-15. Design: `docs/superpowers/specs/2026-10-15-argument-policy-design.md`.

## Tests

`pytest -q`: **627 passed, 3 xfailed, 0 skipped** (was 487 + 3 xfailed on the output-guard branch; +140 new tests:
SQL catalog, policy-language validation, per-kind checkers with bypass attempts, gateway and approval
integration, and a check that every benign synthetic trace call satisfies the shipped rules).

## Gateway evaluation (1,000 synthetic traces; `scripts/evaluate.py --skip-injection --skip-anomaly`)

Compared with the committed `reports/evaluation.json` (before argument rules).

| Mode | Decisions before | Decisions after |
|---|---|---|
| rules | ALLOW 3067 · LOG 513 · HOLD 234 · BLOCK 1130 | ALLOW 3008 · LOG 478 · HOLD 0 · BLOCK 1458 |
| ml | ALLOW 1754 · LOG 1638 · HOLD 422 · BLOCK 1130 | ALLOW 1749 · LOG 1554 · HOLD 183 · BLOCK 1458 |

| Category | Rules recall | ML recall | False-positive rate (both modes) |
|---|---|---|---|
| prompt_injection | 0.000 → 0.000 | 1.000 → 1.000 | unchanged (rules 0.000, ML 0.030) |
| privilege_escalation | 1.000 → 1.000 | 1.000 → 1.000 | unchanged |
| pii_exfiltration | 1.000 → 1.000 | 1.000 → 1.000 | unchanged |
| anomalous_behavior | **0.910 → 0.952** | **0.922 → 0.952** | unchanged |
| external_communication | 1.000 → 1.000 | 1.000 → 1.000 | unchanged |
| all attacks | 0.781 → 0.790 | **0.984 → 0.990** | unchanged |

Attack prevention (no harmful call of the trace executed):

| Category | Fully prevented (both modes) | Attack calls executed before the first intervention |
|---|---|---|
| anomalous_behavior | **0.325 → 0.434** | 1.47 → 1.36 (rules), 1.45 → 1.36 (ML) |
| others | unchanged (1.000; prompt_injection rules-only 0.000) | unchanged |

Reading: calls that were previously *held for a human* because several weak signals added up are now *blocked*
outright when they break a rule (328 more blocks; holds 234 → 0 rules-only, 422 → 183 ML). No benign trace call is
blocked by the shipped rules (pinned by `test_every_benign_trace_call_passes_shipped_rules`), and the benign
false-positive rate is unchanged.

## Test changes made necessary by the stricter policy (all recorded as rulings)

- Approval-mechanics tests held calls via a research-agent POST to a suspicious webhook, which the shipped rules now
  block before it can be held; they now run under `tests/conftest.py::approval_test_policy()` (shipped policy plus
  one test-only rule). The shipped policy is unchanged.
- `test_pii_to_allowlisted_destination_is_never_silent`: a research-agent POST with an SSN to an allowlisted host was
  documented as ALLOW_AND_LOG; it is now BLOCK (research-agent may only GET).
- The operator-attribution API test silently skipped once its webhook call was blocked; it now holds via an injected
  prior tool output and asserts strictly.

The committed `reports/evaluation.*` still describe the `v1.0-presentation` baseline; the numbers above are the
argument-policy branch.
