# Output guard (sub-project A) — design

Date: 2026-10-15 · Branch: `feature/output-guard` · Status: approved in conversation, pending spec review

Part of the production-readiness track (A output guard → B argument-level policy → C detection
quality → D identity & secrets → E operations). Target: an open-source release others can deploy
safely.

## 1. Problem

The gateway scans every tool result for indirect prompt injection (`SecurityGateway._scan_tool_output`)
but returns `tool_result` to the agent unchanged. The scan only raises session taint, so it protects
the *next* call. The injected text itself always reaches the model (threat-model §T1, "retrospective
mitigation only"). Likewise, PII is redacted in events and logs but not in results returned to the
agent, so it reaches the agent and its LLM provider.

## 2. Goals and non-goals

Goals
- Remove instruction-like text from tool results before the agent sees them, keeping the rest.
- Mask PII in tool results once a session is risky.
- Apply both on every execution path (direct calls and approved calls).
- Fail closed; never return an unguarded result because the guard failed.
- Leave decisions, scores and evaluation numbers unchanged.

Non-goals
- Changing how calls are scored or decided.
- Improving the classifier's false-positive rate (sub-project C).
- Letting operators view or release withheld output (YAGNI for now).
- Redacting PII in sessions that are not risky (explicit product choice; see §4.3).

## 3. Decisions taken

| Question | Decision |
|---|---|
| What does the agent get when output scores as injection? | Sanitise: replace only offending segments with a marker; withhold the string when removal can't be localised or would remove most of it. |
| When is PII redacted in results? | Only when the session is risky (tainted, has executed an external call, or this output was sanitised). Once risky, a session stays risky. |

## 4. Behaviour

### 4.1 Injection sanitising

For every string value in the result (top-level string, or strings nested in dicts/lists; dict keys
untouched):

1. Strings shorter than `output_guard.min_chars` (default 12, matching the existing parameter
   filter) are passed through.
2. The string is split into **non-overlapping**, sentence/line-aligned segments of at most 400
   characters (`sanitise_segments`, a new function next to `model_segments`; unlike `model_segments`
   it never overlaps, so each character belongs to exactly one segment and replacement is exact).
3. All segments of the whole result are scored in **one batch** with the existing detector
   (`score_texts`: rules + ML, LRU cache) in the configured detection mode.
4. A segment with score ≥ `session.taint_threshold` (0.6) is replaced by
   `output_guard.removed_marker` (default `[gateway: removed instruction-like text]`).
5. **Withhold fallback** — the whole string becomes `output_guard.withheld_marker`
   (default `[gateway: output withheld — suspected prompt injection]`) when either:
   - removed segments make up more than `output_guard.withhold_fraction` (default 0.5) of the
     string's characters, or
   - the string as a whole scores ≥ threshold (existing `score_tool_output` view) but no single
     segment does (injection spread across segments).
6. **Size cap** — only the first `output_guard.max_scan_chars` (default 200 000) characters of the
   result's text are scanned. Strings beyond the cap are withheld, never passed through unscanned.

Benign results with nothing above threshold are returned **byte-for-byte unchanged** (same object).

### 4.2 Session taint is unchanged

Taint is still computed from the *original* output score and updated exactly as today, so the
scrutiny of later calls and every reported evaluation number stay the same.

### 4.3 Conditional PII redaction

A session is **risky** when any of these holds (configurable via `output_guard.pii_redact_when`):

- `tainted` — `session.injection_taint ≥ session.taint_threshold` (checked before this call's
  output updates the taint, and again after; either triggers)
- `external_call` — the session has executed a call to a tool with `external: true` in the
  registry (`http_request`, `send_email` in the shipped policy)
- `sanitised` — this result was sanitised or withheld by §4.1

When risky, the result is passed through the existing `PIIDetector.redact_value` (placeholders like
`[REDACTED:ssn]`). A new sticky flag `SessionState.pii_guard: bool` is set the first time a session
is risky and never cleared (taint decays; this flag does not), so a few quiet calls can't unlock
PII again. `/admin/reset` clears it with the rest of the session state.

Accepted trade-off: in a session that has never been risky, PII reaches the agent and its LLM
provider. Outbound leaks remain covered by `pii_exfiltration` and `external_risk`.

### 4.4 Order

Sanitise first, then redact PII (markers contain no PII; redaction then sees the sanitised text).

## 5. Components

### 5.1 `app/gateway/output_guard.py` (new)

Pure, no I/O, no shared state:

```python
@dataclass(frozen=True)
class GuardOutcome:
    result: Any                      # what the agent receives
    removed_segments: int
    withheld_strings: int
    pii_types: tuple[str, ...]       # sorted, e.g. ("email", "ssn")
    pii_guard: bool                  # session should be (or already is) marked risky
    original_sha256: str | None      # hash of the canonical JSON of the original result; None if unchanged
    actions: tuple[str, ...]         # e.g. ("sanitised:2", "withheld:1", "pii_redacted:email,ssn")

class OutputGuard:
    def __init__(self, policy: Policy, detector: PromptInjectionDetector, pii: PIIDetector) -> None: ...
    def apply(self, result: Any, session: SessionState, tool_spec: ToolSpec | None) -> GuardOutcome: ...
```

### 5.2 Gateway integration (`app/gateway/gateway.py`)

- Build one `OutputGuard` in `SecurityGateway.__init__`.
- In `_handle_session` and in `resolve_approval`, after a successful `_execute`, call
  `guard.apply(...)` with a 5 s timeout (`limits.analyzer_timeout_seconds`) in a worker thread;
  return `outcome.result` as `tool_result`.
- In the same atomic session update that already records history and taint, set
  `state.pii_guard = True` when `outcome.pii_guard`.
- When `outcome.actions` is non-empty, `store.annotate(event_id, "output_guard", {...})` with counts,
  PII types and `original_sha256` — never the removed text.
- Record metrics `output_sanitised`, `output_withheld`, `output_pii_redacted`.

### 5.3 Schema and state

- `GatewayResponse.output_actions: list[str] = []` (optional; existing clients unaffected).
- `SessionState.pii_guard: bool = False`, serialised by all three state backends (memory, SQLite,
  Redis); a missing field in stored state reads as `False`.

### 5.4 Policy (`config/policy.yaml`, `app/config.py`)

```yaml
output_guard:
  enabled: true
  min_chars: 12
  withhold_fraction: 0.5
  max_scan_chars: 200000
  removed_marker: "[gateway: removed instruction-like text]"
  withheld_marker: "[gateway: output withheld — suspected prompt injection]"
  pii_redact_when: [tainted, external_call, sanitised]
```

New strict `OutputGuardSpec` in `PolicySchema`: `0 < withhold_fraction ≤ 1`,
`1 ≤ min_chars ≤ 1000`, `1000 ≤ max_scan_chars ≤ 10 000 000`, markers 1–200 characters,
`pii_redact_when` a unique subset of `{tainted, external_call, sanitised}`. The section is optional
in the schema for backward compatibility; when absent the defaults above apply (guard **on**). It is
included in the policy hash like every other section. `enabled: false` is allowed but logged as a
warning at startup.

### 5.5 Console

Event drawer: one line when `output_guard` annotations exist, e.g.
"Output sanitised: 2 segments removed · PII redacted: email, ssn". Text is HTML-escaped like
everything else.

## 6. Error handling

| Failure | Behaviour |
|---|---|
| Guard raises, or exceeds the timeout | Every string in the result is replaced by the withheld marker; action `withheld:error`; metric `output_guard_error`; event annotated. |
| Detection mode `ml` but the model is unavailable | Detector already falls back to rules (method `fallback`); the guard uses those scores. |
| Result is not JSON-serialisable for hashing | `original_sha256` is computed over `repr()`; never blocks delivery. |
| Non-string scalars (numbers, bools, None) | Passed through; only PII redaction can affect them (it doesn't today). |

## 7. Testing

Unit (`tests/unit/test_output_guard.py`)
- `sanitise_segments`: no overlap, concatenation equals the input, ≤ 400 chars, sentence-aligned.
- Marker placement in the middle of a string; nested dict/list; dict keys untouched.
- Withhold: > 50 % removed; distributed injection (whole scores high, no segment does); size cap.
- Benign result returns the identical object (`is`) with no actions.
- PII: each `pii_redact_when` condition alone triggers; non-risky session passes PII through;
  `pii_guard` stays set after taint decays to 0.
- Guard error path withholds everything.

Policy (`tests/security/test_policy_validation.py`)
- Valid section accepted; each invalid value rejected; missing section uses defaults; hash changes
  when the section changes.

Integration (`tests/integration/`)
- Poisoned page: result contains the article but not the hidden instruction; `output_actions`
  reports `sanitised`; annotation stored without the removed text; `/audit/verify` still passes.
- Benign scenario: response identical to today.
- Approval path: an approved call's result is guarded.
- PII: `database_query` of users in a fresh session returns PII; the same query after an
  `http_request` in that session returns `[REDACTED:…]`.
- State backends: `pii_guard` round-trips through memory, SQLite and Redis.

Regression
- Full suite: 441 passed + 3 xfailed today, plus the new tests, 0 failures.
- `scripts/evaluate.py --core-only`: decision counts and recall/FPR identical to the current
  `reports/evaluation.json`.
- Latency: p95 overhead of the guard on benign results measured and reported
  (`scripts/benchmark_latency.py`); it is expected to be small because segment scores are cached
  from the existing output scan.
- Live demo re-run against the API; transcript added to `reports/live_demo/`.

## 8. Documentation

- `docs/threat-model.md` T1: residual risk updated (output is now sanitised before delivery).
- `docs/security-model.md`: new "Output guard" section with the status legend.
- `README.md`: one paragraph and the new policy section.
- `docs/architecture.md`: pipeline gains "guard output" between execute and respond.

## 9. Known risks

- Benign security text (existing known false positive) will now have segments **removed**, not only
  raise scrutiny. The marker keeps this visible; sub-project C reduces it.
- Sentence segmentation can split an injection across segments; the distributed-injection withhold
  rule covers the case where the whole is detected but no part is.
