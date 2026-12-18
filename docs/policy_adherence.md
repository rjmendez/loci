# Policy Adherence Confidence Tracking

## Why Adherence Tracking Matters

Loci can store policies and enforce tier routing — but without measurement, there is no way to know whether a policy actually *changed* model behavior. The question this module answers is: **"Did the policy work?"**

Adherence tracking closes the feedback loop:

```
Policy set → LiteLLM call → tier routing fires? → r_cor measured → adherence recorded
                                                                          ↓
                                                       compute_report → recommendation
                                                                          ↓
                                                       feed effectiveness into evolve_policy()
```

Without this, policies are aspirational. With it, they are measurable.

---

## `PolicyAdherenceRecord` Fields

| Field | Type | Description |
|---|---|---|
| `policy_id` | `str` | ID of the policy being tracked |
| `call_id` | `str` | Unique ID for this LiteLLM call |
| `tier_requested` | `str` | Tier from the policy (`light`/`medium`/`heavy`) |
| `model_requested` | `str` | Model the caller asked for |
| `model_used` | `str` | Model actually used after tier routing |
| `was_downgraded` | `bool` | Whether tier routing rewrote the model |
| `r_cor` | `float` | Correctness reward signal (0.0–1.0) |
| `r_step` | `float` | Step cost (typically negative, e.g. `-0.01`) |
| `timestamp` | `str` | UTC ISO-8601 timestamp (auto-filled) |
| `context` | `dict` | Optional extra metadata |

---

## How rows are recorded

**Automatically, by `litellm_call(..., policy_id="<id>")`** (optional parameter, off by default). The call runs
under the stored policy: an active policy sets the tier and refuses a context longer than its effective
`max_context_chars`; a demoted one is applied only on probation (a hash-selected share of calls, default 0.1). One
row is recorded per call with `context={"source": "litellm_call", "policy_applied": ..., "probation": ..., "outcome": ...}`,
`r_cor` 1.0 only for complete text (valid JSON when requested) and 0.0 for empty, truncated, invalid JSON or error;
`r_step` -0.01; `context.caller` the caller. A call the policy refused (context over the limit, tier allows no model)
is recorded but never graded; the report counts it as `refused_count`. A proxy error, or a failure with `max_tokens`
below 256 (`caller_max_tokens`), is recorded but never graded either; the report counts it as `ungraded_count`. An unknown policy_id is refused without a call
and without a row. These rows feed DRPG evolution directly (see docs/drpg_loop.md, "Adherence rows are steps").

**Manually, with `mcp__loci__policy_adherence_record`.** Rows go to `manual/{policy_id}.jsonl`; they appear in
the report below but never become evolution steps. Given the `call_id` of a governed call (`policy.call_id` in the
litellm_call result) **made by the same caller**, it writes an outcome label instead (`labels/{policy_id}.jsonl`,
result `{"recorded": true, "label": true}`): its r_cor replaces that call's grade in evolution. Another caller gets
`{"recorded": false, "error": "caller mismatch: ..."}`; a call recorded with caller `unknown` cannot be labelled
(`caller unknown: ...`), and a call that has rotated out of the live file gets `"status": "rotated_out"`.
Labels are not records in the report.
Policy ids must match `^[a-z0-9][a-z0-9_.-]{0,63}$`; any other id is not written.

```python
# After your LiteLLM call completes:
mcp__loci__policy_adherence_record(
    policy_id="my-cost-policy",
    call_id="req-abc123",
    tier_requested="light",
    model_requested="claude-opus-4.8",   # what the caller wanted
    model_used="claude-haiku-4.5",        # what tier routing selected
    was_downgraded=True,
    r_cor=0.91,                           # from your eval signal
    r_step=-0.01,
)
# Returns: {"recorded": true, "policy_id": "my-cost-policy", "call_id": "req-abc123"}
```

Governed rows are stored as JSONL at `$LOCI_ADHERENCE_DIR/{policy_id}.jsonl` (default: `~/.loci/adherence/`),
manual rows under `manual/`, labels under `labels/`. Each file rotates past 5000 rows or 1 MiB and keeps the newest
`LOCI_ADHERENCE_KEEP_ROTATED` (default 5) rotations.

---

## How to Report: `mcp__loci__policy_adherence_report`

```python
mcp__loci__policy_adherence_report(
    policy_id="my-cost-policy",
    min_records=5,   # default; wait for at least this many records
)
```

Returns:

```json
{
  "policy_id": "my-cost-policy",
  "record_count": 20,
  "adherence_rate": 0.6,
  "downgrade_effectiveness": 0.978,
  "confidence": 0.978,
  "recommendation": "effective",
  "avg_r_cor_downgraded": 0.91,
  "avg_r_cor_baseline": 0.93,
  "avg_r_step": -0.01
}
```

### Recommendation values

| Value | Meaning |
|---|---|
| `effective` | Downgraded calls maintain ≥85% of baseline correctness and routing fires >10% of the time |
| `ineffective` | Downgraded calls fall below 70% of baseline correctness and routing fired >3 times |
| `monitoring` | Neither threshold met — continue collecting data |
| `insufficient_data` | Fewer than `min_records` recorded — no recommendation possible |

---

## Integration with DRPG

Nothing to wire by hand: `evolve_policy` reads the `litellm_call` rows of the policy as reward steps, and
`scripts/policy_evolve_nightly.py` runs evolution for every policy with rows. Promotion and demotion are
persisted in the policy file (`metadata.status`), and `litellm_call` stops applying a demoted policy.

---

## Environment Variable

| Variable | Default | Description |
|---|---|---|
| `LOCI_ADHERENCE_DIR` | `~/.loci/adherence` | Directory for JSONL adherence files |

---

## Example: Policy Declared Effective

A policy has 20 recorded calls. 60% were downgraded (`adherence_rate=0.6`). The downgraded calls averaged `r_cor=0.91`; the baseline (non-downgraded) calls averaged `r_cor=0.93`.

```
effectiveness = 0.91 / 0.93 = 0.978
confidence    = min(1.0, (20/20) × 0.978) = 0.978
recommendation = "effective"   # 0.978 ≥ 0.85 and adherence_rate=0.6 > 0.1
```

The policy is working: tier routing fires reliably and downgraded calls preserve nearly all correctness.
