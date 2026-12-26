# DRPG Loop — Trajectory Persistence & Policy Evolution

## Overview

The **DRPG (Dynamic Retrieval-based Policy Generation) loop** persists reward signals to disk, scores them and
uses the score to evolve policy documents in Loci. It does not close a reward cycle today: **the nightly task
`Loci-PolicyEvolve` is disabled because the only automatic reward is that the call returned text.** Re-enable it only
with all three:

1. a policy with `metadata.owners`;
2. a caller bound through `LOCI_MCP_AGENT_TOKENS` (needs issue #578 fixed);
3. label rows from a source other than the call's own completion.

---

## Loop status (2026-12-26)

**Policy evolution: the nightly task is off; the code and tools stay.** `policy_evolve`, `policy_evolve_all` and
`scripts/policy_evolve_nightly.py` still work when run by hand. The automatic grade is `r_cor` 1.0 for complete,
non-empty text (valid JSON when JSON was asked for); it does not say the answer was right. Nothing in production
calls `record_trajectory_step` or `eval_hook_stub`, and a label exists only when someone calls
`policy_adherence_record`. The nightly runs of 2026-12-23 to 2026-12-25 read no rows, and on 2026-12-26 none of the
stored policies had owners.

On the three conditions: a label must still be written by the bound owner that made the call
([Owner-only grading](#owner-only-grading)); what has to be independent is where its `r_cor` comes from, such as a
judge, a test or a merge result. Issue #578 is that several consumers of `bound_agent_id` treat `"unknown"` as a real
identity. Policy grading already excludes it, but binding callers to tokens puts those identity checks to use.

**Procedure learning: retired as a loop.** `procedure_search` remains, for retrieval. A confirmed verification can
still promote a finding to a procedure and `procedure_attempt` still records an attempt when called, but nothing
records outcomes automatically (nothing in production calls `record_execution_outcome`). On 2026-12-26 there were 262 procedure
rows with 4 attempts on 2 of them.

**Model pool grading: currently produces nothing.** `llm_local` offers calls to `pool_grader`, which samples the
`classify` and `compress` ones when `LOCI_MODEL_POOL_GRADE` is above 0. On 2026-12-26, with sampling configured,
`model_pool_grades.jsonl` held one row (a `same_model` skip from 2026-10-06) and no verdict. Why is not determined.

**The `query_expand` guidance candidate of 2026-11-06 stays unpromoted.** The hillclimb gold set is synthetic (43
rows: 29 train, 14 test). Run `1468b3c5a3` reverted one candidate as overfit (train +0.063, test -0.036). The next
run, `fd23daba65`, accepted another (train +0.020, test +0.024), which is what `candidate_overlay.json` holds. That
gain is inside the noise: the same empty overlay scored 0.095 on the test split in the two earlier runs and 0.060 in
that one, and the candidate scored 0.083. Do not run `hillclimb.py promote --suite query_expand` on it, and do not
re-score it on the same held-out set (the split is fixed by case id).

---

## Architecture

```
  litellm_call(policy_id=...)                 recorder (record_trajectory_step,
         │ one adherence row per call          investigation_policy); not an MCP tool
         ▼                                           │
  ┌──────────────────────┐                    ┌──────▼──────────┐
  │ AdherenceStore       │                    │ TrajectoryStore │
  │ ~/.loci/adherence/   │                    │ ~/.loci/        │
  │ {policy_id}.jsonl    │                    │ trajectories/   │
  └────────┬─────────────┘                    └──────┬──────────┘
           │ adherence_steps(): source=litellm_call, │ read(policy_id)
           │ policy_applied=true rows only           │
           └───────────────────┬─────────────────────┘
                               ▼
  ┌──────────────────┐
  │ TrajectoryScorer │   score = Σ(r_ret - |r_ovp| - |r_bkp| + r_ref - |r_step| + r_cor) / N
  └────────┬─────────┘
           │ score: float
           ▼
  ┌─────────────────────┐
  │   PolicyPromoter    │   score > 0.7  → promote
  │                     │   score < 0.2  → demote
  │                     │   else         → keep
  └────────┬────────────┘
           │ action
           ▼
  ┌──────────────────────────┐
  │ DrpgSuggestionGenerator  │   inspects step patterns → suggestions
  └────────┬─────────────────┘
           │
           ▼
  ┌────────────────────┐
  │   PolicyBackend    │   promote: version+1, source="drpg-evolved", status="active"
  │  ~/.loci/policies/ │   demote (>= 5 steps): version+1, source="drpg-demoted", status="demoted"
  └─────────┬──────────┘
            │ effective_constraints_for(policy): None when demoted
            ▼
  litellm_call(policy_id=...) applies the policy's tier and max_context_chars (active only)
```

---

## Trajectory Storage

Each step is appended as a JSONL line to `$LOCI_TRAJECTORY_DIR/{policy_id}.jsonl` (default: `~/.loci/trajectories/`).

**Step record format:**
```json
{
  "step": 3,
  "action": "SEARCH",
  "reward": {
    "r_ret": 1.0,
    "r_ovp": -0.1,
    "r_bkp": 0.0,
    "r_ref": 0.0,
    "r_step": -0.05,
    "r_cor": 0.5
  },
  "policy_id": "abc-123",
  "timestamp": "2026-10-17T18:00:00Z",
  "_ts": "2026-10-17T18:00:00Z"
}
```

`eval_hook_stub` (`loci/hooks.py`) can push such a step when it is called with `policy_id`, `step`, `action`
and `reward_vector`, but nothing in production calls it (it is not registered as a LiteLLM proxy callback).
The production signal is the adherence row below.

### Adherence rows are steps (the bridge)

`litellm_call(..., policy_id="<id>")` (`mcp/tools/litellm_tools.py`; the parameter is optional and off by
default) records one adherence row per call in `~/.loci/adherence/{policy_id}.jsonl` with
`context={"source": "litellm_call", "policy_applied": <bool>, "probation": <bool>, "outcome": ...,
"caller": <id>, "caller_bound": <bool>}` and
`r_step` -0.01. `r_cor` is a deterministic grade of the call:

| outcome | r_cor | when |
|---|---|---|
| `ok` | 1.0 | complete, non-empty text (valid JSON when `response_format` asked for `json_object`/`json_schema`) |
| `empty` | 0.0 | no text |
| `truncated` | 0.0 | `finish_reason == "length"` |
| `invalid_json` | 0.0 | JSON requested, text does not parse |
| `error` | (0.0, not graded) | the proxy call raised (bad caller parameter, or proxy/provider down) |
| `context_window_exceeded` | (0.0, not graded) | the provider's structured context-window rejection (a 400/413 whose JSON `error` has `code` or `type` `context_length_exceeded`, or a 400 whose message starts `litellm.ContextWindowExceededError`) |
| `caller_max_tokens` | (0.0, not graded) | not `ok`, and the caller set `max_tokens` below 256 (`GRADED_MAX_TOKENS_FLOOR`) |
| `context_over_limit` | (0.0, not graded) | refusal: context longer than the effective `max_context_chars`; not sent |
| `tier_forbids_model` | (0.0, not graded) | refusal: the policy's tier allows no model; not sent |

**Refusals are not graded.** The two refusal outcomes (`loci.adherence.REFUSAL_OUTCOMES`) are recorded (in
`adherence/unowned/`, see Owner-only grading), counted as
`refused_calls` in the evolve result and `refused_count` in the adherence report, and never become steps: the model
never ran, and a caller that keeps breaking a policy must not be able to demote it (and switch it off) for everyone.
Likewise `error`, `context_window_exceeded` and `caller_max_tokens` (`UNGRADED_OUTCOMES`) are counted as
`ungraded_calls` / `ungraded_count` and never become steps: each is either outside the policy's control (a proxy
outage would otherwise demote every policy at once) or a direct result of a caller parameter. At or above the floor,
truncated, empty and invalid-JSON answers stay graded 0.0, **but they are caller-caused too**: a prompt such as
"reply with nothing", "write 10,000 words" under `max_tokens=256`, or "answer in prose" with `response_format`
JSON produces them on demand. That is why a graded outcome counts only when the policy's owner made the call (next
section), never because the outcome itself is the policy's fault.

**Context-window rejections are never graded.** Whether a context fits the model's window is up to the caller, not
the policy: the caller picks the model within the tier (a smaller window), the number of messages, keys other than
`content` (`name`, `tool_call_id`), and how densely the text tokenizes (emoji run several tokens per character);
`max_context_chars` bounds none of these, and `litellm_call` does not check who owns a `policy_id`. Grading the
rejection let any caller demote any policy, so it is recorded with its own outcome label (visible in reports) and
left ungraded.

**Known gap: no model-window data.** A caller-free check, "can this policy's `max_context_chars` fit its tier's
model window?", would need each model's context window. Loci has none: `TIER_MODEL_MAP` / `LOCI_TIER_MODEL_MAP` /
`LOCI_LITELLM_TIER_MAP` hold model names only, `backends.toml` has no window field, and the proxy (not Loci) decides
which provider model a tier alias such as `medium-tier` reaches, so LiteLLM's own `model_cost` table cannot be keyed
from here. Until a window per tier alias is configured, neither `policy_store` nor `evolve_policy` checks it.

### Owner-only grading

Each governed row records `context.caller` and `context.caller_bound` (`caller_identity.caller_binding`): the
transport-bound agent id with `caller_bound: true`, else `HERMES_AGENT_ID` (or `"unknown"`) with
`caller_bound: false`. Only the transport binding is authenticated: a per-agent bearer token
(`LOCI_MCP_AGENT_TOKENS[_FILE]`, streamable-http/SSE) or an A2A session token. `HERMES_AGENT_ID` is whatever the
server process was started with, so on stdio, with the shared `LOCI_MCP_TOKEN`, or on loopback with no token every
caller is unbound.

A policy's owners are `metadata.owners`. `policy_store` sets them to the transport-bound caller plus any
`owners=[...]` it lists; only a bound caller may list owners (an unbound caller that tries is refused and nothing is
stored), and an unbound caller's policy has no owners.

`evolve_policy` grades an applied row (probation rows included) only when `caller_bound` is true and `caller` is one
of the owners. Every other applied row (unbound, `"unknown"`, or a bound caller that does not own the policy) keeps
its outcome but is counted as `unowned_caller_calls` (`unowned_caller_count` in `policy_adherence_report`) and
never becomes a step, so it can neither demote nor re-promote the policy. Counting distinct callers instead was
rejected: identities are free to mint.

**Policies without owners grade nothing.** A policy stored before owners existed (or by an unbound caller) is never
graded from adherence; evolution reports `no_owner: true`, and when it read governed calls,
`reason: "no_owner: ..."`. No owner is invented for it. To give one an owner: re-create it with `policy_store` from
a token-bound caller (a new `policy_id`), or, as the operator, add `"owners": ["<agent id>"]` under `metadata` in
`~/.loci/policies/<policy_id>.json` (the agent id is the name its token maps to in `LOCI_MCP_AGENT_TOKENS`); there
is no MCP tool that changes the owners of an existing policy.

**Only owner rows sit in the graded file.** `litellm_call` writes a bound owner's calls that ran to
`adherence/{policy_id}.jsonl`, the file evolution reads. Refusals (no model ran, so they cost nothing to repeat) and
calls by any caller that is not a bound owner go to `adherence/unowned/{policy_id}.jsonl`, which has its own
rotation. A flood of refused or stranger calls therefore cannot rotate the owner's rows out of the read window.
Evolution and `policy_adherence_report` read both files: the side file is counted, never graded.

A caller bound as `"unknown"` (A2A binds it for a session token it cannot name) is treated as unbound: it owns
nothing, and `policy_store` from it stores no owners.

**Changing the owner list is not symmetric.** Owner status is applied at two different times:

- **Added owner:** a row is routed when the call is recorded. Calls a caller made *before* it became an owner were
  written to `unowned/` and are never graded, even after it is added; only its later calls count.
- **Removed owner:** owner membership is checked again at evolve time. Rows of a *removed* owner sit in the graded
  file but are dropped from grading (counted as `unowned_caller_calls`), and so are its labels.

Labels are refused for a refused or ungraded call, and for a call in `unowned/` (one made before its caller
became an owner), with `status: "not_graded"`: such a call is never a step, so a label could not apply. The
caller check comes first, so labelling another caller's call returns `caller mismatch` and reveals nothing about
that call's outcome. A label for a call that has rotated out of either the graded file or `unowned/` returns
`status: "rotated_out"`.

**Promote does not rewrite an active policy.** When the score would promote a policy that is already active,
evolution writes nothing and reports `action: "keep"`, `already_active: true`,
`reason: "already_active: the score would promote, but the policy is already active"`. `policy_evolve_all` and the
nightly summary therefore count only real re-promotions as promoted. Only re-promotion of a demoted policy bumps the
version.

**Outcome labels.** The result's `policy.call_id` names the row. `policy_adherence_record(policy_id, call_id=<that id>, r_cor=...)`
from the **same caller**, when that caller is transport-bound and an owner of the policy, writes a label to `adherence/labels/{policy_id}.jsonl`: its r_cor (0..1; the latest wins)
replaces that governed row's r_cor in evolution, so a later judge or merge signal can correct the grade. An unbound
caller is refused with `status: "unbound_caller"`, a bound caller that is not an owner with `status: "not_owner"`,
another caller's call with `caller mismatch`; a label line whose caller is not the row's (or no longer an owner) is
ignored on read.
A label for a governed call that has rotated out of the live file returns `status: "rotated_out"` and writes nothing.
Any other `policy_adherence_record` row goes to `adherence/manual/{policy_id}.jsonl`. Labels and manual rows have
their own files and bounds, so they cannot rotate governed rows out of the read window.
`evolve_policy` reads those rows as steps (`loci.drpg.adherence_steps`): reward `{r_cor, r_step}`, every other
dimension 0.0, scored with fixed weights `r_cor` 1.0, `r_step` -0.1 (`ADHERENCE_WEIGHTS`) whatever the policy's
phase; trajectory steps keep the policy's tier/phase weights and the score is the step-weighted mean of the two.
The phase weights trade retrieval against refusal (`r_ret`, `r_ref`), which a call grade does not carry; with them
a discovery-phase policy (`r_cor` weight 0.5) could never reach the 0.7 promote threshold and the loop could not
learn for it. Only rows after the policy's last status change (`metadata.status_since`) count. Only rows with
`source == "litellm_call"`, `policy_applied == true` and a non-refusal outcome count; manual rows never do (like
the removed `policy_trajectory_push`, the tool has no say over promotion beyond labelling its own calls). Rows
recorded while a policy is demoted and off probation are not applied rows and do not count.

Evolution reads adherence instead of `AdherenceStore.record` also writing a trajectory row: one write per
call (no second file to fall out of step), existing adherence history counts, and the recorder-only rule for
`TrajectoryStore` is unchanged.

There is no MCP tool for pushing steps. `mcp__loci__policy_trajectory_push` was removed: it had no
caller identity, so any agent could write the reward vector that decides promotion. Only the recorder
writes trajectories: `eval_hook_stub`, or `record_trajectory_step()` in `mcp/tools/drpg_tools.py`, which
requires all seven keys. `TrajectoryStore.push` itself refuses any reward value outside [-1, 1] (and,
with `strict=True`, a vector missing a key) with `ValueError("invalid reward: ...")`.

Each policy's trajectory file is bounded to 5000 rows or 1 MiB. The next push past either limit renames
the file to `{policy_id}.jsonl.1` (then `.2`, ...; plain JSONL, still readable) and starts a fresh one;
reads take only the tail of the current file. Policy ids must match `^[a-z0-9][a-z0-9_.-]{0,63}$`.

---

## Triggering Evolution

Call the MCP tool:
```
mcp__loci__policy_evolve(policy_id="abc-123")
```

Returns:
```json
{
  "policy_id": "abc-123",
  "action": "promote",
  "score": 0.82,
  "steps_analyzed": 47,
  "suggestions": [
    {
      "suggestion": "Enable semantic dedup filter: high subquery overlap detected",
      "confidence": 0.72,
      "affects": "dedup_filter"
    }
  ]
}
```

---

## Reward Vector Weights

The 7D reward vector (from EVO-RAG research) has different weights per phase:

| Component | Key     | Discovery weight | Refinement weight | Description                        |
|-----------|---------|-----------------|-------------------|------------------------------------|
| Retrieval Bonus      | `r_ret`  | +1.0  | +0.5  | Reward for retrieving relevant docs   |
| Retrieval Penalty    | `r_rem`  | −0.05 | −0.2  | Penalty for excess search calls       |
| Overlap Penalty      | `r_ovp`  | −0.1  | −0.15 | Penalty for duplicate subqueries      |
| Backtrack Penalty    | `r_bkp`  | −0.2  | −0.3  | Penalty for backtracking              |
| Refusal Reward       | `r_ref`  | −0.5  | +1.0  | Reward/penalty for refusal decisions  |
| Step Penalty         | `r_step` | −0.02 | −0.1  | Per-step cost                         |
| Answer Correctness   | `r_cor`  | +0.5  | +1.0  | Reward for correct answer             |

The **scoring formula** used by `TrajectoryScorer` is a weighted mean over all steps. `evolve_policy`
builds the scorer from the policy itself (`TrajectoryScorer.from_policy`), so the weights are the ones in
the table above for the policy's tier and phase (`Policy.get_reward_vector_weights()`):
```
per_step = w_ret*r_ret + w_mem*r_mem + w_ovp*|r_ovp| + w_bkp*|r_bkp| + w_ref*r_ref + w_step*|r_step| + w_cor*r_cor
score    = Σ(per_step) / N
```
The table's `r_rem` column is the `r_mem` term: a weight mapping that still says `r_rem` is mapped to
`r_mem` with one logged warning. `TrajectoryScorer()` with no argument keeps the fixed default weights.

`mcp__loci__policy_evolve_all` evolves its policies one after another in this process (no process
pool), at most 64 per call, and returns `status` 1 with `error: "rows_read=0"` when no trajectory rows
were read.

---

## Connection to EVO-RAG Curriculum Scheduling

The DRPG loop is the feedback mechanism for EVO-RAG curriculum learning:

1. **Discovery phase** (`discovery_mode: true`): broad exploration, high `r_ret` weight, low `r_ref` penalty — encourages the agent to retrieve widely.
2. **Refinement phase** (`discovery_mode: false`): efficiency focus, high `r_ref` and `r_cor` weights — encourages the agent to refuse when evidence is insufficient and to be precise.

`DrpgSuggestionGenerator` detects when to transition:
- High backtrack rate (>30%) → reduce `max_retrieval_hops`
- High overlap (avg `|r_ovp|` > 0.15) → enable dedup filter
- High refusal rate (>40%) → transition from discovery to refinement phase

Promoted policies (score > 0.7) have their `metadata.source` set to `"drpg-evolved"`, `metadata.status` set to
`"active"` and `metadata.version` incremented. Demoted policies (score < 0.2, with at least 5 steps; fewer are
kept with `reason: "insufficient_data: ..."`) get `metadata.status = "demoted"`, `metadata.source = "drpg-demoted"`
and a version bump, once: demoting an already-demoted policy writes nothing (`already_demoted: true`). Each status
change stamps `metadata.status_since` with the read time: the timestamp of the newest governed row that decision
read (the evolution time when it read none). Evolution then scores only rows recorded after it, so the rows that
demoted a policy cannot keep it down, after a re-promotion cannot demote it again, and rows recorded while
evolution ran are read next time.

Policy files are written atomically (temp file + rename), so `litellm_call` never loads a half-written policy while
the nightly stores one. Evolution stores with `expected_version` (the version it loaded): if another writer
(e.g. `policy_store`) changed the policy meanwhile, nothing is written and the result is
`keep` with `reason: "conflict: ..."`.

**Probation (the way back).** A demoted policy is still applied to a share of its governed calls:
`LOCI_POLICY_PROBATION_SHARE` (a number in [0, 1]; default 0.1), selected deterministically by
`sha256(call_id)` (`loci.policy.probation_selected`). Those rows are recorded with `policy_applied: true`,
`probation: true` and count as steps. With at least 5 such steps scoring above 0.7, the nightly re-promotes the
policy (`status` back to `active`); fewer are kept with `reason: "insufficient_data: ... needed to re-promote"`.

---

## Nightly run (local, this machine)

**The task is disabled** (see [Loop status](#loop-status-2026-12-26)). Do not register or enable it until the three
conditions at the top of this file hold. To undo the disable then: `Enable-ScheduledTask -TaskName Loci-PolicyEvolve`.

The GitHub workflow `policy-evolve.yml` was removed: it ran on a fresh runner against empty `/tmp` dirs and
exited 0 on any import error. `scripts/policy_evolve_nightly.py` runs here, against `~/.loci` (or
`--loci-home`), evolves every stored policy and every policy with trajectory or governed adherence rows, appends
one JSON summary line to `~/.loci/logs/policy_evolve_nightly.jsonl` (`status` ok / no_data / error, counts
including `skipped`, per-policy results) and exits 1 on any per-policy error or crash. An id whose files hold no
steps and that has no stored policy (a stray manual row) is `skipped`, not an error; steps for a policy that is
not stored are an error.

Adherence files rotate past 5000 rows or 1 MiB; only the newest `LOCI_ADHERENCE_KEEP_ROTATED` (default 5) rotated
files per file are kept.

Register it as a Windows scheduled task (owner's step; not registered by the code):

```
schtasks /Create /TN "Loci-PolicyEvolve" /SC DAILY /ST 03:17 ^
  /TR "conhost.exe --headless cmd.exe /c <python.exe> <loci checkout>\scripts\policy_evolve_nightly.py >> %USERPROFILE%\.loci\logs\policy_evolve_nightly.run.log 2>&1"
```

---

## Environment Variables

| Variable                   | Default                        | Description                            |
|----------------------------|--------------------------------|----------------------------------------|
| `LOCI_TRAJECTORY_DIR`      | `~/.loci/trajectories`         | Directory for JSONL trajectory files   |
| `LOCI_POLICY_ALLOWED_TOOLS`| _(unrestricted)_               | Comma-separated allowed MCP tool names |
| `LOCI_POLICY_ENABLE`       | `0`                            | Enable policy enforcement hooks        |
