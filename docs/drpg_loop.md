# DRPG Loop — Trajectory Persistence & Policy Evolution

## Overview

The **DRPG (Dynamic Retrieval-based Policy Generation) loop** closes the reward feedback cycle in Loci: reward signals computed during retrieval episodes are persisted to disk, scored, and used to evolve policy documents back into Loci memory for curriculum learning.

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
`context={"source": "litellm_call", "policy_applied": <bool>, "outcome": ok|empty|error|context_over_limit|tier_forbids_model}`,
`r_cor` 1.0 when the model returned non-empty content and 0.0 otherwise, and `r_step` -0.01.
`evolve_policy` reads those rows as steps (`loci.drpg.adherence_steps`): reward `{r_cor, r_step}`, every other
dimension 0.0. Only rows with `source == "litellm_call"` and `policy_applied == true` count: the manual
`policy_adherence_record` MCP tool cannot set a context, so (like the removed `policy_trajectory_push`) it
cannot decide promotion. Rows recorded while a policy is demoted are not applied rows and do not count.

Evolution reads adherence instead of `AdherenceStore.record` also writing a trajectory row: one write per
call (no second file to fall out of step), existing adherence history counts, and the recorder-only rule for
`TrajectoryStore` is unchanged.

With only adherence steps, a discovery-phase policy (`discovery_mode: true`, weight `r_cor` 0.5) scores at most
0.5 and so can never be promoted; a refinement-phase policy (`r_cor` 1.0) can.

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
and a version bump, once: demoting an already-demoted policy writes nothing (`already_demoted: true`). A demoted
policy is not applied by `litellm_call`, so it collects no new applied rows; it comes back by a promotion or when
the owner re-stores it with `policy_store`.

---

## Nightly run (local, this machine)

The GitHub workflow `policy-evolve.yml` was removed: it ran on a fresh runner against empty `/tmp` dirs and
exited 0 on any import error. `scripts/policy_evolve_nightly.py` runs here, against `~/.loci` (or
`--loci-home`), evolves every policy with trajectory or adherence rows, appends one JSON summary line to
`~/.loci/logs/policy_evolve_nightly.jsonl` (`status` ok / no_data / error, counts, per-policy results) and
exits 1 on any per-policy error or crash.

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
