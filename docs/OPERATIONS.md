# Operations Guide

## Environment variables

Settings resolve through a chain (`mcp/backends.py`):

1. the environment variable
2. a local probe — `http://localhost:11434` for Ollama
3. `~/.loci/backends.toml`, or `$LOCI_CONFIG` — gitignored, machine-specific
4. the code default

`scripts/loci_groom.py:load_env()` inserts the repo `.env` and `mcp/.env` between
steps 1 and 3 because cron does not inherit the MCP launcher's environment. Copy
`backends.toml.example` to `~/.loci/backends.toml` for endpoints and keys that must
not live in the repo.

### Core infrastructure

| Variable | Default | Used by |
|---|---|---|
| `QDRANT_URL` | _(none — required; unset means Qdrant steps are skipped or the script errors out, never a localhost fallback)_ | all Qdrant-touching scripts |
| `QDRANT_API_KEY` | _(none)_ | all Qdrant-touching scripts |
| `OLLAMA_URL` | _(none, required)_ | most embedding + generation scripts (memgas_hierarchy.py, ebbinghaus_consolidation.py, amem_consolidation.py, agentHER_relabeler.py, skillops_maintenance.py, exif_skill_discovery.py, score_trace_collector.py, eval/harness.py) |
| `OLLAMA_BASE_URL` | _(none in code; `backends.ollama_url()` probes `http://localhost:11434`)_ | the **embedding** endpoint for 16 non-test files: `mcp/{qdrant_ops,embed_ops,backends,memcheck/llm}.py`, `scripts/hooks/{pre_llm_grounding,session_end_sync}.py`, `scripts/{loci_groom,glymphatic_sweep,gpu_warm}.py`, all of `mlops/`, `deep_think_loci/grounding/` |
| `LOCI_LITELLM_PROXY_URL` | _(none; Ollama's `/v1`)_ | LiteLLM proxy for Loci's own generation and embedding calls (`[llm].url`). Key: `LOCI_LITELLM_API_KEY`. Only `[llm].local_models` names are sent to it (`backends.toml.example`) |
| `LOCI_OLLAMA_GEN_URL` / `OLLAMA_GEN_URL` | _(none; falls back to `backends.ollama_gen_url()` → `ollama_url()`)_ | the **generation** endpoint, resolved separately from embeddings (`mcp/llm_local.py`). `OLLAMA_BASE_URL` deliberately does **not** feed it |
| `LOCI_OLLAMA_GEN_MODEL` | auto (`qwen2.5:3b` if present, else first local non-embedding tag, else `qwen2.5:3b`) | the generation model tag on `gen_url` (`mcp/backends.py:ollama_gen_model`). Explicit env/config still wins. This auto-fallback prevents hardcoded defaults from silently pointing at missing local tags. |
| `LOCI_OLLAMA_AUTO_MAX_GB` | `10` | size cap (decimal GB, as `ollama list` reports) for models the `mcp/backends.py` resolvers pick *automatically* from the local inventory. Larger installed tags are skipped: Ollama splits a model bigger than one GPU across cards, and on 11-12 GB cards those loads time out and stall its scheduler for every other model, embeddings included. Explicit env/config model names are never filtered. |
| `LOCI_OLLAMA_REDTEAM_MODEL` | auto (preferred: `heretic-llama31-8b-instruct:latest`, then a local heretic/abliterated tag that fits one GPU, else that default string) | explicit adversarial model for `scripts/local_deep_think.py --red-team`. This intentionally biases toward heretic/abliterated models because aligned models often refuse or soften adversarial critique prompts; only the opt-in red-team tier uses it. The same script now also auto-promotes confirmed high-confidence action-shaped findings into procedure memory unless you pass `--no-learn-procedures`. |
| `LOCI_TMUX_COMPANION_REQUIRED` | `0` (off) | if set truthy (`1/true/yes/on`), `loci_health` fails loud when required tmux companion sessions are missing. Use this when Copilot/Claude tmux loops are part of required runtime posture |
| `LOCI_TMUX_COMPANION_SESSIONS` | `claude,copilot` | comma-separated tmux session names checked by `loci_health` when companion monitoring is enabled |
| `LOCI_TMUX_ROLE_SESSION_MAP` | _(empty)_ | optional `role=session` mappings for offload telemetry attribution (example: `triage=copilot,code=claude`) |
| `LOCI_TMUX_STALE_SECONDS` | `300` | deterministic stale threshold for tmux workers. A mapped session with latest live-pane activity older than this is marked `stale_worker` |
| `LOCI_CLOUD_TIER_ENABLED` | `0` (off) | enables third-tier cloud fallback orchestration in `mcp/llm_local.py` after local tiers fail. When enabled, unspecified-model calls can be role-routed to OpenRouter or Abliteration |
| `LOCI_CLOUD_TIER_SUPERVISOR_MODEL` | `backends.ollama_verify_model()` (the verify-tier model) | local supervisor model used to triage/dispatch unspecified-model calls by role (`triage`, `coding`, `reasoning`, `synthesis`, `redteam`) before cloud escalation |
| `LOCI_CLOUD_TIER_ALLOW_PROMPT_EXPORT` | `0` (off) | hard gate for third-party prompt egress. Cloud fallback will not send prompts to OpenRouter/Abliteration unless this is explicitly set to `1/true/on` |
| `LOCI_CLOUD_TIER_MAX_TOKENS_PER_CALL` | `0` (disabled) | hard cloud-fallback per-call cap. When set, cloud routing refuses requests with larger `max_tokens` and returns `tier=cloud-refused` with reason |
| `LOCI_CLOUD_TIER_DAILY_CALL_BUDGET` | `0` (disabled) | max cloud fallback calls per UTC day. Exceeding it causes explicit refusal (no silent fallback) |
| `LOCI_CLOUD_TIER_DAILY_TOKEN_BUDGET` | `0` (disabled) | max requested cloud fallback tokens per UTC day. Exceeding it causes explicit refusal |
| `LOCI_CLOUD_TIER_DENY_PROVIDERS` | _(none)_ | comma-list deny gate (`openrouter`, `abliteration`) applied before provider attempts |
| `LOCI_CLOUD_TIER_DENY_ROLES` | _(none)_ | comma-list deny gate for routed roles (`triage`, `coding`, `reasoning`, `synthesis`, `redteam`) |
| `LOCI_CLOUD_TIER_ALLOWED_ROLES` | _(none)_ | optional allow-list for routed roles. If set, non-listed roles are explicitly refused |
| `LOCI_CLOUD_TIER_BUDGET_STATE_PATH` | `~/.loci/cloud_tier_budget.json` | JSON ledger path for daily cloud call/token accounting |
| `LOCI_TMUX_OFFLOAD_ENABLED` | `0` (off) | enables tmux-based offload lane policy reads from `mcp/backends.py`; off by default to preserve current behavior |
| `LOCI_TMUX_OFFLOAD_ROLE_SESSIONS` | _(none)_ | role→session map for tmux lanes. Accepts comma pairs (`triage=loci-fast,reasoning=loci-deep`) or JSON object |
| `LOCI_TMUX_OFFLOAD_EXPENSIVE_ROLES` | _(none)_ | comma-list roles treated as expensive lanes (for priority/routing policy), e.g. `reasoning,synthesis,redteam` |
| `LOCI_TMUX_OFFLOAD_REQUIRE_MAPPED_SESSION` | `0` (off) | strict mode: if `1/true/on`, callers should fail closed when a mapped tmux session is unavailable |
| `OPENROUTER_BASE_URL` / `OPENROUTER_API_KEY` | `https://openrouter.ai/api/v1` / _(none)_ | OpenRouter cloud offload tier (`mcp/openrouter.py`) |
| `OPENROUTER_MODEL` / `OPENROUTER_MODEL_<ROLE>` | `qwen/qwen3.8-27b:free` / _(none)_ | shared and per-role OpenRouter model mapping used by cloud-tier fallback; role keys include `TRIAGE`, `CODING`, `REASONING`, `SYNTHESIS`, `REDTEAM` |
| `LOCI_OPENROUTER_MAX_TOKENS_PER_CALL` | `0` (disabled) | provider-level hard cap in `mcp/openrouter.py`; requests above this max are explicitly rejected before HTTP calls |
| `ABLITERATION_BASE_URL` / `ABLITERATION_API_KEY` | `https://api.abliteration.ai/v1` / _(none)_ | Abliteration cloud escalation tier (`mcp/abliteration.py`) |
| `ABLITERATION_MODEL` / `ABLITERATION_MODEL_<ROLE>` | `abliterated-model` / _(none)_ | shared and per-role Abliteration model mapping; red-team/offensive escalation should usually set `ABLITERATION_MODEL_REDTEAM` explicitly |
| `LOCI_ABLITERATION_MAX_TOKENS_PER_CALL` | `0` (disabled) | provider-level hard cap in `mcp/abliteration.py`; requests above this max are explicitly rejected before HTTP calls |

**Diagnosed 2026-09-15, corrected in `~/.loci/backends.toml` (machine-specific,
gitignored — not shown here):** this box's `[ollama].gen_url` had been pointed at a
tailnet host that only ever carried the embedding model, and `gen_model` named a tag
that was never actually pulled anywhere — so every single-shot generation call
(`compress_text`, `classify_text`, `query_expand`, `verify_finding`) had been silently
degraded, invisibly, for some time. Nothing raised or logged loudly because every layer
here is deliberately fail-open. **If any of these tools report `degraded: true` more
than occasionally, first re-verify `gen_url`/`gen_model` directly** — pick a real
`ollama list` tag on a host you can `curl .../api/generate` successfully — before
assuming the model itself is the problem. On Windows+WSL2 hosts specifically, see the
NAT-networking gotcha in `backends.toml.example`.
| `LOCI_QDRANT_RETENTION_DAYS` | `0` — purge **disabled** | `mcp/qdrant_ops.py:_retention_days`. Any value > 0 makes the first Qdrant call of every process delete findings older than that window. Also readable as `[qdrant].retention_days` in `~/.loci/backends.toml` |
| `MNEMOSYNE_EMBEDDING_MODEL` | `nomic-embed-text` | all embedding operations |

Note: `OLLAMA_URL` and `OLLAMA_BASE_URL` are distinct variables read by different
files; the split is not hooks-vs-standalone. The MCP server, the grooming tier, and
both Claude Code hooks read `OLLAMA_BASE_URL` (a bare host) and append `/v1`
themselves. Older standalone scripts read `OLLAMA_URL`: `memgas_hierarchy.py`,
`ebbinghaus_consolidation.py`, `amem_consolidation.py`, `agentHER_relabeler.py`,
`skillops_maintenance.py`, `exif_skill_discovery.py`, `score_trace_collector.py`,
`swr_replay.py`, `ua-ingest.py`, `gpu_warm.py`, and `eval/harness.py`.
`mcp/embed_ops.py` and `mcp/backends.py` read both.

### tmux offload observability + remediation

`loci_health` now reports deterministic tmux companion health in:

- `tmux_companion_health` rows (`status`: `healthy|missing_session|no_live_worker|stale_worker`)
- rollups: `tmux_companion_missing`, `tmux_companion_no_live_worker`, `tmux_companion_stale`
- threshold: `tmux_stale_threshold_s`

If `LOCI_TMUX_COMPANION_REQUIRED=1`, any missing/no-live/stale required session
marks health `unhealthy` (no silent fallback).

Remediation flow:

1. Run `loci_health` and inspect the tmux fields above.
2. For `missing_session`, recreate/start the named session.
3. For `no_live_worker`, restart the worker pane/process in that session.
4. For `stale_worker`, inspect pane activity and restart the stalled worker.
5. Re-run `loci_health` and verify all required sessions are `healthy`.

### Cloud tier routing policy (OpenRouter + Abliteration)

The cloud tier is intentionally **opt-in** and only activates when local generation
fails and `LOCI_CLOUD_TIER_ENABLED=1`.

- **OpenRouter role**: low-cost/free offload and burst absorption.
- **Abliteration role**: heavy uncensored red-team escalation.
- **Supervisor role**: a stronger local model (default: the verify-tier model, `backends.ollama_verify_model()`) triages
  unspecified-model calls into role buckets so provider choice is explicit and auditable.
- **Egress guard**: set `LOCI_CLOUD_TIER_ALLOW_PROMPT_EXPORT=1` or cloud fallback will refuse external prompt export by default.
- **Budget guardrails**: optional per-call and daily budgets now fail closed with explicit
  refusal reasons (`tier=cloud-refused`) instead of silently trying more expensive routes.

Recommended starting assignments (cost-aware defaults from 2026-09 research):

| Role | OpenRouter default | Abliteration default |
|---|---|---|
| `triage` | `qwen/qwen3.8-27b:free` | `abliterated-model` |
| `coding` | `prism-ml/ternary-bonsai-2-27b` | `abliterated-model` |
| `reasoning` | `z-ai/glm-5.3-flash` | `abliterated-model` |
| `synthesis` | `deepseek/deepseek-pro-latest` | `abliterated-model-large-v2` |
| `redteam` | `qwen/qwen3.8-flash` | `abliterated-model-large-v2` |

Benchmark gate before promoting defaults:
1. Run role benchmarks across local/openrouter/abliteration lanes.
2. Promote only after threshold pass and zero critical misroutes.
3. Record the decision + model map in ops notes so assignment is reproducible.

### tmux offload lane policy

`mcp/backends.py` now exposes tmux lane policy readers under `[tmux_offload]` in
`~/.loci/backends.toml` (or matching env vars). Safe defaults keep the feature disabled:

- `enabled=false`
- `role_sessions={...}` optional role→session map
- `expensive_roles=[]` optional expensive-role set
- `require_mapped_session=false` (strict fail-closed toggle)

#### Command offload lanes

A session name in `role_sessions` may name a command lane instead of a tmux session
(`mcp/offload_lane.py`, readers in `backends.offload_lane`). With no `[offload_lane.<name>]`
table nothing changes. Example, serving the `triage` role with the bma-offload tool:

```toml
[tmux_offload]
enabled = true
role_sessions = { triage = "copilot" }

[offload_lane.copilot]
command = ["python", "<path to>/offload.py"]
allow_cloud = false
ask_args = ["--no-loci"]
```

- Available when `<command> health` exits 0 within `health_timeout_s` (default 30). Success and failure are both cached for `cache_ttl_s` (60), and concurrent callers share one probe.
- The command runs in its own process group and sees only an allow-listed environment (PATH, system/temp/home dirs, `OFFLOAD_*`) plus any names in `env_passthrough`. On timeout the whole process tree is killed.
- `ask_args` (default empty) are appended after `ask --prompt -`; use `["--no-loci"]` with offload.py so the lane prompt does not call back into Loci.
- A zero-exit JSON object without an `answer` key (for example `{"error": ...}`) is a failure and falls back.
- Dispatch runs `<command> ask --prompt -` with the prompt on stdin, `--local-only` appended unless `allow_cloud = true`, hard `timeout_s` (180), output capped at `max_chars` (20000). A JSON `{"answer": ...}` stdout is unwrapped.
- Fail open: timeout, non-zero exit, empty output or (for `fmt=json`) a non-JSON reply returns to the normal Ollama/cloud tiers. A served call reports `tier: "command-lane"`.
- `require_mapped_session = true` still refuses with the same text when the lane's health fails.
- `loci_health` no longer lists an expected companion (`LOCI_TMUX_COMPANION_SESSIONS`, default `claude,copilot`) as missing when a healthy command lane has that name; it reports `tmux_companion_command_lanes` instead. It reads the lane's cached health only (up to 5 TTLs old) and never runs the command, so the lane shows as missing until a dispatch has probed it.
- The command must read the prompt from stdin when given `--prompt -`.

### Opt-in heavier Ollama generation tags

The checked-in default stays `qwen2.5:3b`. If you want a local abliterated tier,
deploy one explicitly:

```bash
scripts/deploy_abliterated_model.py 14b-coder
scripts/deploy_abliterated_model.py 24b-mistral
scripts/deploy_abliterated_model.py 27b-qwen38
scripts/deploy_abliterated_model.py 26b-gemma4
```

The script downloads one researched GGUF quant into `~/.loci/models/ollama/`,
rewrites the matching `ollama/Modelfile.*` to that local path, runs `ollama create`,
then does a tiny `/api/generate` smoke test and prints `/api/ps` / GPU state.
It now also verifies each downloaded GGUF against a pinned SHA256 manifest before
`ollama create`; if you change repos/quants, update the manifest in
`scripts/deploy_abliterated_model.py` first or the deploy will fail closed.

The new Qwen3.8-27B option is still opt-in and keeps the code default unchanged, but
it rides llama.cpp's `qwen3_5` hybrid linear-attention path, where
`ggml-org/llama.cpp#28879` tracks unresolved non-monotonic quant-precision behavior,
and the still-open draft `ggml-org/llama.cpp#27132` covers a distinct qwen3_5
tensor-layout conversion-correctness bug. Treat Q5_K_M or higher as the safe
starting point when you can, expect roughly 16-20GB VRAM at Q4/Q5, and verify
outputs empirically before precision-sensitive use.
The Gemma4 A4B option is an MoE with only ~4B active params; Google also publishes
official QAT GGUFs of the non-abliterated base as a more-trusted comparison baseline.

For the abliterated deployments above:

- The GGUF artifacts come from third-party/community Hugging Face repos, not
  first-party model publishers or other verified upstream release channels.
- Abliteration removes built-in safety training, so outputs may be more permissive
  or less filtered than the original instruct models; restrict access accordingly.
- Local hosting does not make prompt contents private by default: treat the Ollama
  endpoint like any other inference service and apply appropriate host, network,
  and access controls for sensitive data.
- The deploy smoke test and current `scripts/ab_eval_local_model.py` checks only
  cover endpoint reachability plus JSON/schema-format conformance, not adversarial
  robustness, policy compliance, or broader security properties.

After that, switch Loci yourself with `LOCI_OLLAMA_GEN_MODEL=<the-created-tag>`.
See the resolution chain in `mcp/backends.py` (`LOCI_OLLAMA_GEN_MODEL` →
`~/.loci/backends.toml` `[ollama].gen_model` → code default) rather than changing code.

### Benchmark-driven role assignment (required)

Do **not** hand-pick role defaults from memory or one-off host state. Assignments must
come from a benchmark artifact plus local tag availability.

1. Run the quality benchmark against the target generation endpoint:

```bash
python3 scripts/bench_model_catalog_quality.py \
  --base-url http://<ollama-host>:11434 \
  --timeout-s 45 \
  --max-tokens 96 \
  --output artifacts/model_catalog/quality_<date>.json
```

2. Do not copy winners into `backends.toml`. Models are never named in config: put the winners in `[[models.pool]]` with the `rank` they earned, and read `python mcp/model_pool.py report` (per-arm `correct_rate` once answers are graded, see `model_pool.record_grade`) to confirm them on live traffic.

3. Check that every pooled tag resolves: `ollama show <tag>`.

4. If you update additive catalog recommendations in `scripts/model_catalog.py`, keep
the benchmark and catalog tests green:

```bash
python3 -m pytest scripts/tests/test_bench_model_catalog_quality.py scripts/tests/test_model_catalog.py -q
```


### Implementation verification and phased rollout

See [docs/IMPLEMENTATION_VERIFICATION_AND_ROLLOUT.md](./IMPLEMENTATION_VERIFICATION_AND_ROLLOUT.md) for the end-to-end verification path that ties the benchmark harness, queue guardrails, acceptance gates, and audit-trace design together. The operational summary is:

1. Run the benchmark harness and persist the JSON summary from `scripts/bench_model_catalog_quality.py`.
2. Put the winners into the pool ranking (`[[models.pool]]`), never into named `[ollama].*_model` config keys, and fail closed if a pooled tag is not installed.
3. Gate rollout with the phases below: dry-run -> shadow -> canary -> default-on -> rollback-ready.
4. Verify each phase with the relevant pytest targets plus `ollama show` checks for the selected tags.
5. Keep an immutable decision record in the audit lane: router inputs, model choice, verification outcome, memory writes, and any rollback reason.

This is the implementation-ready path for the `benchmark-harness-spec`, `rollout-plan-spec`, `loci-implementation-verification-pass`, and `loci-audit-trace-architecture` work items.

### Memory store paths

| Variable | Default | Used by |
|---|---|---|
| `MNEMOSYNE_DB` | `~/.hermes/mnemosyne/data/mnemosyne.db` | ebbinghaus, amem, agentHER, memgas, score_trace |
| `STATE_DIR` | `~/.claude/hook-state` | all hooks, skill_annotation_updater, score_trace, exif |
| `SKILLS_DIR` | `~/.claude/skills` | skill_annotation_updater, skillops_maintenance, exif |
| `LOCI_STATE_DB` | `~/.hermes/state.db` | state_db_qdrant_sync |
| `LOCI_DOCS_ROOTS` | `LOCI_CODE_ROOT`, else the service's cwd | docs_ingest_indexer: `os.pathsep`-separated roots it may read under (symlink targets must stay inside). Set it to ingest docs from any other repo; relative paths resolve against the code root. A directory ingest reads at most 500 files and reports `truncated: true` with `files_found` when it hits that cap. |

### FlyBrain

FlyBrain (harness storage, brain-cluster training, promotion and rollback) moved to
the private repo `rjmendez/flybrain`; its operator runbooks live there. Loci no
longer reads `LOCI_FLYBRAIN_STORAGE_ROOT`, `HARNESS_*` or
`FLYBRAIN_CLUSTER_STATE_PATH`. See [FLYBRAIN.md](./FLYBRAIN.md) for what Loci still
owns (claim-scope and provenance validation for FlyBrain-derived findings).

### Tuning parameters

| Variable | Default | Effect |
|---|---|---|
| `HOOK_RECALL_TOP_K` | `3` (code default; `.env.example` sets `5`) | Max grounding results injected per turn |
| `HOOK_RECALL_MIN_SCORE` | `0.55` | Qdrant cosine threshold; lower = more noise |
| `FORGET_THRESH` | `0.3` | Entries with retention probability below this are re-embedded (0 = never, 1 = always); used by ebbinghaus_consolidation.py |
| `EBBINGHAUS_MAX_PER_RUN` / `AGENTHER_MAX_PER_RUN` / `AMEM_MAX_PER_RUN` | `50` / `20` / `100` | Max entries per tick, one name per script. `MAX_PER_RUN` is still honoured as a fallback for all three |
| `AMEM_LINK_THRESHOLD` | `0.88` | Cosine threshold for cross-link creation |
| `AMEM_CONFLICT_THRESHOLD` | `0.96` | Cosine threshold for conflict flagging |
| `SHADOW_THRESHOLD` | `0.92` | Cosine threshold for SHADOW_RISK pairs; used by skillops_maintenance.py |
| `AGENTHER_GEN_MODEL` | `llama3.2:latest` | Ollama model for failure relabeling |
| `EXIF_GEN_MODEL` | `llama3.2:latest` | Ollama model for skill gap analysis |
| `TOP_K_PER_LEVEL` | `3` | Results per level in MemGAS search; used by memgas_hierarchy.py |
| `LOCI_TOOL_WORKERS` | `1` | Worker threads that run sync MCP tools off the event loop (`mcp/tool_offload.py`). `1` keeps tools serial on one thread, as they were on the loop; raise only after checking the tools you call are thread-safe. The loop itself always stays free for `/health` and handshakes |
| `LOCI_LLM_DEADLINE_S` | `150` | Total budget for one `llm_local.generate()` call across the configured model, the discovered-model retry, the supervisor route and cloud. Each attempt gets `min(OLLAMA_GEN_TIMEOUT, remaining)`; a tier starts only with >=5 s left. Exhausted calls return `ok: false, deadline_exceeded: true` |
| `LOCI_TRANSPORT_DEADLINE_S` | `30` | Total budget for one retried Qdrant/embed call. A retry starts only if another attempt of the same cost still fits, so a hung backend (20 s `LOCI_QDRANT_TIMEOUT` per attempt) fails after one attempt instead of three; fast failures such as connection refused keep every retry. Exhausted calls raise `<op>_deadline` |
| `LOCI_MODEL_POOL_SHADOW` | unset | `1` logs each model-pool decision to `<data home>/instrumentation/model_pool_shadow.jsonl` and each `llm_local.generate` outcome to `model_pool_outcomes.jsonl` (model, ok, latency, enums; no text). Never changes the pick or the result |
| `LOCI_MODEL_POOL_SELECTOR` | unset | `module:callable` called as `f(role, features) -> name or [names]` in shadow mode only; its answer is logged beside the rule's. Errors are ignored |
| `LOCI_DOCS_INGEST_BUDGET_S` | `120` | Wall-clock budget for one `docs_ingest_indexer` call. Past it the call stops, returns `partial: true` with `files_remaining`, and a re-run resumes (indexed files are skipped as unchanged); at least one changed file is stored per call. Stops a big tree from holding a tool worker for tens of minutes (#418) |
| `LOCI_LOG_FILE` | unset | When set, the server also writes a size-rotated log to this path (stderr logging is unchanged). `LOCI_LOG_MAX_BYTES` (default 10485760) and `LOCI_LOG_BACKUPS` (default 5) tune rotation. An unwritable path logs a warning and falls back to stderr only |

---

### Coordination queue / cross-session handoff

Loci now supports a durable investigation-scoped coordination queue so parallel sessions can reserve and complete non-overlapping work without direct runtime interaction.

**Why this queue exists**
- Prevents silent overlap across active Copilot/Claude sessions.
- Captures ownership and lease expiry in machine-readable state.
- Keeps work pickup deterministic: discover, claim, complete, then verify queue state.

**Workflow**
1. Discover: `investigation_queue_status(investigation_id=...)` for current queue state.
2. Enqueue: `investigation_queue_enqueue(...)` with a stable item id, scope, and targets.
3. Claim lease: `investigation_queue_claim(...)` with `owner_session` and bounded `lease_seconds`.
4. Heartbeat/renew: re-run `investigation_queue_claim(...)` with the same owner before expiry.
5. Complete: `investigation_queue_complete(...)` with `state=done|blocked|cancelled`. To hand work back instead, `investigation_queue_release(...)` returns the item to `queued` for any session to claim.

**Conflict-avoidance rules**
- One owner per item while lease is active.
- Claims from other sessions fail unless the lease is expired.
- Completion by non-owners is rejected while another owner’s lease is still valid.
- Use explicit `dependencies` to serialize truly dependent work only: a claim is refused until every dependency exists and is `done`.
- A claim always carries a lease. A lease-less claim (legacy or imported) counts as expired; `investigation_queue_status` flags expired leases with `lease_expired: true` and claimable items with `available: true`.

**Example MCP calls**

```json
// enqueue a work item
{
  "investigation_id": "flock-re-hardening",
  "item_id": "wiki-correction-pass",
  "scope_kind": "file",
  "scope_targets": ["docs/wiki/backend-protocol.md"],
  "dependencies": [],
  "notes": "Add sendHello #8 and remove stale overclaims"
}
```

```json
// claim lease
{
  "investigation_id": "flock-re-hardening",
  "item_id": "wiki-correction-pass",
  "owner_session": "800cdfd9-0fd7-46e0-b292-71b6f556b025",
  "lease_seconds": 300
}
```

```json
// complete
{
  "investigation_id": "flock-re-hardening",
  "item_id": "wiki-correction-pass",
  "owner_session": "800cdfd9-0fd7-46e0-b292-71b6f556b025",
  "state": "done",
  "notes": "Updated docs + verified wording against findings"
}
```

Queue state is persisted on the investigation manifest under `coordination.items`; treat that manifest as the source of truth for item state, ownership, and lease expiry.

---
## Model pool and ranked role resolution

`mcp/model_pool.py` lets one declared list decide which model serves each role, instead of a
hardcoded preference per resolver. Off unless `[[models.pool]]` exists in `~/.loci/backends.toml`;
with no pool every resolver behaves as before.

```toml
[models]
resident_bonus = 0.5     # rank credit for a model Ollama already holds in memory
# max_vram_gb = 10       # prefer entries that fit one GPU (declared vram_gb, else the size /api/tags reports)
# over_cap_fallback = true  # when NO installed candidate fits, relax the cap and use the best-ranked one

[[models.pool]]
name = "gemma4-e4b-hermes:64k"
roles = ["gen", "verify", "compress"]
rank = 1                 # lower is preferred
# vram_gb = 5.0
# pinned = true          # never evicted by a model lease (use it for the embedder); evictable = false does the same
# role_rank = { verify = 3 }  # rank differently for one role
```

For a role the pool keeps the entries that list it and are installed at the generation endpoint,
then orders them by `rank - resident_bonus` (`role_rank` overrides `rank` for one role). With
`max_vram_gb`, a model that fits always beats one that does not. With `over_cap_fallback = true`
the cap only binds while some installed candidate fits: when none does, the over-cap candidates
become eligible and the best-ranked (the strongest, by your ranking) is used. `model_pool.py show`
and the `model_pool` health block mark such a pick `OVER-CAP` / `over_cap`. Models are never named in config: `[ollama].gen_model`, `verify_model`, `guardian_model`, `redteam_model`, `compress_model`, `classify_model` and the swarm keys are ignored, with a warning in the log, and the pool decides. Env overrides (`LOCI_OLLAMA_*_MODEL`) are per-process escape hatches and beat the pool. A role the pool
does not list falls back to an installed model that fits one GPU, never to a named one.

- `python mcp/model_pool.py init` prints a draft pool from what the generation endpoint has
  installed (specialists recognised by name: code, math, guardian/safety, tool, vision, embed,
  redteam; `-cpu` variants and models over 10 GB are kept out). Rank is size-descending: a
  starting point to edit.
- `python mcp/model_pool.py show` prints the chosen model per role and flags `DEGRADED` when the top
  rank is unavailable. `loci_health` carries the same as `model_pool` and checks the pool's gen
  pick, not just the configured tag.
- Shadow mode follows the D10 shape in `docs/flybrain_brains_eval.md`: the rule always decides;
  `LOCI_MODEL_POOL_SHADOW=1` logs the decision, and `LOCI_MODEL_POOL_SELECTOR` can name a learned
  selector whose choice is logged beside it. Unset both to roll back.
- The same flag logs how each `llm_local.generate` call went (`model_pool_outcomes.jsonl`: model tag,
  `ok`, end-to-end `latency_ms`, `deadline_exceeded`, `route_role`, `tier`, `fmt`; never prompt, output
  or error text). That is the label a decision needs: join a decision row's `chosen_rule` to the next
  outcome row for that model. `python mcp/model_pool.py outcomes` prints per-model calls, success rate
  and p50/p95 latency. The latency is the whole call, so it includes any fallback tier it fell through to.

## Model leases (borrowing GPU headroom)

`mcp/model_lease.py` lets a special job (a FlyBrain run, a batch on a bigger model) take a card for
itself by evicting resident Ollama models, then give it back. It builds on the model pool.

- **Ask:** `model_lease_acquire(job, need_gb, priority="normal", ttl_s=1800)` (MCP tool; also
  `python mcp/model_lease.py acquire JOB NEED_GB [priority]` and `with model_lease.lease(...)`). It makes
  `need_gb` free on **one** GPU, unloading models worst-first, and returns a lease id.
- **Who can be evicted:** never a pool entry with `pinned = true` or `evictable = false`, never a model a
  Loci call is using right now, and with `priority = "normal"` never the current primary for a pooled
  role. `priority = "critical"` lets primaries go too. Order: models outside the pool, then the worst pool
  rank, larger first on ties. A CPU-resident model (no VRAM) is skipped: unloading it frees nothing.
- **Verified, not assumed:** after each eviction it waits for the model to leave `/api/ps` and for
  `nvidia-smi` to show the memory back (`LOCI_LEASE_GPU_CMD` overrides the command), stopping as soon as
  one GPU has the room. If everything allowed is gone and it still does not fit, it **puts the models
  back** and returns `granted: false` with the shortfall. Without `nvidia-smi` it evicts every eligible
  model and reports `verified: false`.
- **While held:** the pool treats evicted models as unavailable, so a Loci call does not reload one into
  the headroom the job reserved.
- **Giving back:** `model_lease_release(lease_id)` loads the evicted models back (`[models].restore_keep_alive`,
  default `30m`; `restore=false` skips it). Leases expire after `ttl_s` and are reaped on the next lease
  call, so a crashed job cannot hold the GPU forever. `model_lease_status` lists leases, resident models
  with their VRAM, and free VRAM per GPU.
- **State:** `<data home>/leases/model_leases.json` (ids, model names, sizes, times; no text).
- **Limits:** it governs the Ollama this server talks to and needs `nvidia-smi` on the same host to verify.
  Other clients using the same Ollama are not tracked as in-flight, so keep their models `pinned`.

## Cron jobs

`cron/jobs.json` defines seven jobs; the six enabled ones are below.
`deep-think-loci-harvest` (`dtl_harvest.sh`, every 7d, `no_agent`) ships disabled
and is omitted from the table.

For orchestration policy (triggered consolidation + grooming + maintenance),
see [sleep-consolidation-scheduler-spec.md](./sleep-consolidation-scheduler-spec.md).

These jobs are driven by `scripts/hermes_cron_runner.py`, intended for a 1-minute
user timer or crontab entry. Issue #205 was a stale `next_run_at` loop in the live
gateway scheduler: it fast-forwarded overdue runs in memory, never persisted the new
time, and never executed the job. The runner here collapses backlog to one catch-up
run, then writes the next run back to `jobs.json` on the same tick. The grooming
tier below still runs from the user crontab separately.

Reference crontab line for the live profile copy:

```cron
* * * * * /home/rjmendez/development/loci/scripts/hermes_cron_runner.py --jobs-file ~/.hermes/profiles/edge/cron/jobs.json
```

| ID | Name | Interval | Script |
|---|---|---|---|
| `5872853d8b28` | mnemosyne-consolidation | 20m | `mnemosyne_gate_consolidation.py` |
| `65355f0c518f` | mnemosyne-session-summarizer | 20m | `mnemosyne_gate_session_summarizer.py` |
| `b40ae8101c2a` | mnemosyne-sleep-cli | 30m | `mnemosyne_sleep_all.sh` |
| `c857cd706f67` | mnemosyne-qdrant-sync | 30m | `mnemosyne_qdrant_sync.py` |
| `a9fc1ea0886a` | state-db-qdrant-sync | 5m | `state_db_qdrant_sync.py` |
| `f3a4d7c9b8e1` | proactive-self-model-loop | 5m | `self_model_trigger_eval.py` |

`scripts/hermes_cron_runner.py` now rejects absolute script paths, parent-traversal
segments, and any resolved script outside `<root>/scripts`; invalid job entries are
persisted as `last_status=error` with reason instead of being executed.

**mnemosyne-consolidation** and **mnemosyne-session-summarizer** each run their own
wrapper around `mnemosyne_activity_check.py --job <name>` as the pre-flight gate, so
each job keeps its own last-seen count per bank (`~/.hermes/mnemosyne/gate/<job>/<bank>.count`,
override `MNEMOSYNE_GATE_STATE_DIR`). The consolidation gate counts the rows a sleep pass
would consolidate (unconsolidated, unpinned, unsuperseded, older than the sleep cutoff, not
source `session-summary`); sleep stamps `consolidated_at` rather than deleting, so that
count drops after a sleep. It fires on a rise, and again while the count stays at or
above `MNEMOSYNE_GATE_REFIRE_MIN` (default 1) with no rise for
`MNEMOSYNE_GATE_REFIRE_HOURS` (default 6) since its last fire (`<bank>.fired`), so a
skipped or failed sleep is asked for again. The summarizer gate keeps a `MAX(rowid)`
watermark (`<bank>.rowid`) and fires on rows above it not written by itself, any age, so
it fires on the rows written since its last look instead of waiting ~84 h for them to
pass the sleep cutoff, and trims or source rewrites cannot mask new rows (the first run
after upgrading from `<bank>.count` starts the watermark silently). A state file that
cannot be written gets its own line, "WARNING: gate state could not be written for
<bank> (...)", and that bank's growth is reported again once it is writable; the
summarizer also keeps `<bank>.topid` (the id at the watermark) so a reused top rowid
is still counted (only a single one: when several top rows are deleted and rewritten,
rows landing below the watermark are missed; none is kept when the top id is NULL); bad `MNEMOSYNE_GATE_REFIRE_*` values
fall back to the defaults with a note on stderr. Every observed
count is stored, so a drop resets the baseline. Bank names and
paths come from `scripts/mnemosyne_banks.py`, the same list `mnemosyne_sleep_all.sh`
iterates; the prompts sleep exactly the banks the gate names. They differ in the
agent prompt: consolidation runs a lightweight `mnemosyne_sleep` pass, while the
session-summarizer archives structured session facts, triples, and scratchpad state.

**mnemosyne-sleep-cli** (`no_agent: true`) invokes the Mnemosyne CLI directly via
shell and runs consolidation across all configured banks without spawning an LLM
agent.

**proactive-self-model-loop** refreshes the durable self-model, writes the
introspection snapshot, and emits T1/T2/T3 alerts for queue floods, stale
investigations, blocked work, and overdue daily summaries. It is intentionally
fail-open and silent when idle.

---

## Memory use fold and revocation list (scheduled tasks)

These Windows scheduled tasks are separate from `cron/jobs.json`. They run from a detached
checkout of this repo (`$env:LOCI_OPS` below). Registering one is the operator's step;
nothing in the repo does it.

| Task | When | Runs |
|---|---|---|
| `Loci-RevocationList` | every 15 min | `scripts/build_revocation_list.py --memory-dir <store> --check-fold` |
| `Loci-MemoryUseFold` | nightly, 03:40 | `scripts/memory_use_fold.py --memory-dir <store> ...` |
| `Loci-PolicyEvolve` | **disabled** | nightly policy evolution. Its only automatic reward was "the call returned text". The fold writes `policy_evolve: "disabled"` as a constant and does not ask the scheduler. Re-enable with `Enable-ScheduledTask -TaskName Loci-PolicyEvolve`. |

`<store>` is the server's `memory-sessions` directory. Both scripts write beside the
server's other logs, in `<store>\..\instrumentation`. The fold needs an interpreter that has
the `mcp` SDK, and reaches Loci through `mcpServers.loci` in `~/.claude.json`.

```powershell
$py   = (Get-Command python).Source
$mem  = "$env:USERPROFILE\.loci\memory-sessions"
$fold = "$env:LOCI_OPS\scripts\memory_use_fold.py --memory-dir $mem" +
  " --hook-path <installed pre_llm_grounding.py>" +
  " --deploy-repo $env:LOCI_OPS --deploy-server <server checkout>" +
  " --deploy-settings $env:USERPROFILE\.claude\settings.json" +
  " --deploy-hooks-dir <installed hooks dir> --deploy-wrapper <installed run_hook.py>" +
  " --deploy-ingest <ARTEX ingest worktree> --deploy-cli-bridge <cli-bridge checkout>"
$act = New-ScheduledTaskAction -Execute $py -Argument $fold
$trg = New-ScheduledTaskTrigger -Daily -At 03:40
Register-ScheduledTask -TaskName "Loci-MemoryUseFold" -Action $act -Trigger $trg
```

Run the fold once by hand before adding `--check-fold` to `Loci-RevocationList`: a store
with no fold row counts as stale. The `deploy` numbers compare against `origin/main` as
`--deploy-repo` last fetched it, and are `null` unless every `--deploy-*` path is given.
Without `--hook-path` the revocation probe does not run and `revocation_probe` is `null`.

Undo: `Unregister-ScheduledTask -TaskName Loci-MemoryUseFold`, and remove `--check-fold`.

### What the fold reports

One row per run is appended to `memory_use_weekly.jsonl`, covering the 7 days up to the
run and labelled with the run's ISO week. Read the last row of each week.

- **Use** is a `cited` parent or an `investigation_pre_answer_check` support ref naming an
  injected id, later than the injection and within 7 days. It credits the latest earlier
  injection of that id. Contradiction refs are counted as `contradicted_items`, never as
  use. Citations from automated investigations, revoked ids and subagent injections (no
  use can be observed there) are left out.
- **`referenced_items`** (only with `HOOK_BLOCK_TAGS=1`) counts injected items whose
  tag the assistant named. It is reported on its own and is never part of `use_rate`;
  `null` while no turn in the window showed a tag.
- **`use_rate` is a lower bound.** A finding can only be cited from its own investigation,
  so an injected item from another investigation can hardly be cited. Read every rate with
  the counts beside it (`used_items` / `use_eligible_items`, and `eligible` / `used` per
  tier). `use_rate` is `null`, never 0, when there is no usable log.
- **Leaks** are injected items that were retracted or superseded at the time of injection,
  according to `retractions.jsonl`, `findings.jsonl` and `finding_updates.jsonl`.
- **`revocation_probe`** searches for up to 20 retracted and 20 superseded findings by
  their own text, with the installed hook's search and drop functions.
- `would_suppress.jsonl` lists ids injected 20 times or more in 28 days and never used.
  Nothing acts on it. `HOOK_NEVER_SUPPRESS_INVESTIGATIONS` (default `bma360-coordination`)
  exempts investigations.
- `memory_use_state.json` holds the rows already read, so log rotation loses nothing.

The script prints `{"log_path", "rows_read", "state"}`. Exit 0 is ok; 1 means a gap could
not be stored or the probe could not search; 2 means no usable log (`log_missing`, or
`no_injection_rows` when there is no `turn_end` in 48 h) or an unreadable store.

### Thresholds and gaps

The thresholds are constants in `scripts/memory_use_fold.py`. A breach stores one `gap`
in `loci-loop-gaps`, counts only, tagged `metric-<name>`: one open per tag, at most 5 new
per run.

| Gap | Opens when |
|---|---|
| `metric-leaks` | any leak |
| `metric-revocation_probe` | the probe got a revoked finding back |
| `metric-state` | `log_missing` or `no_injection_rows` |
| `metric-revocation_list` | the hook's list was stale or missing on more than 5% of `turn_end` rows |
| `metric-hook_no_end` | `hook_no_end` + `hook_unreachable` over 10% of turns. `hook_no_end` is a `turn_start` with no `turn_end` within 120 s; why is not known |
| `metric-use_rate` | below half the median of the previous 4 weeks, with 300 or more injected items |
| `metric-search_probe` | fewer than 90% of search rows identified (`null` until the server returns `provenance_summary`) |
| `metric-deploy` | the server more than 20 commits behind, or a hook or the wrapper not matching |
| `metric-pool` | a model pool arm under 90% ok over 200 or more calls |
| `metric-fold-stale` | no fold row for 48 h (stored by `--check-fold`, since the fold cannot report its own absence) |

The ARTEX scorecard holds its own gap (`metric-artex-unanswered-worse`), and the
reflection loop's gaps are tagged `recurring-signature`.

**Survey query** — every open loop gap:

```
investigation_load("loci-loop-gaps", resolution="open")
```

The `resolution` argument of `investigation_load` ships with the server-side revocation
change; on a server without it, load without the argument and skip resolved entries. Close
a gap with `finding_resolve` once the cause is fixed; no code closes one of these.

---

## Passive grooming tier

`scripts/loci_groom.py` holds eight passes: `index`, `tags`, `recall`, `knn_tags`,
`codelink`, `verify`, `reflect`, `summaries`. Only `index` is `applyable` — every
other pass writes proposals under `$LOCI_MEMORY_DIR/_groom/` and never touches
`findings.jsonl`.

Four are scheduled, from the user crontab, through `scripts/loci_groom_cron.sh`:

| When | Pass | What it does | Last measured |
|---|---|---|---|
| `17 */6 * * *` | `index --apply` | upserts findings present on disk but missing from Qdrant; upsert-only, never deletes | on_disk 2922, indexed 2769, coverage 0.9476 |
| `20 3 * * *` | `knn_tags` | proposes tags from k-NN neighbours | vocabulary 60, generated 18, proposed 0 |
| `40 3 * * *` | `codelink` | proposes finding→symbol links | 11,273 symbols, 718 links generated |
| `50 4 * * *` | `summaries` | fills the investigation summary ladder | already_had 137, nothing_to_say 5, errors 0 |

`tags` is deliberately unscheduled: `knn_tags` measured better at a fraction of
the cost. `verify` is **not scheduled and is not fit to schedule** — the fixed
benchmark in `eval/verify_skeptic_eval.py` measured 22% false refutation on main,
and five prompt/guard variants were all neutral or worse (#231). A false
"refuted" on a true finding is what later readers act on.

The wrapper's exit codes:

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | a pass raised |
| 3 | a pass **refused** or **degraded** |

Every read-only pass — `index` without `--apply`, `recall`, `knn_tags` — connects
through `qdrant_ops._qdrant_client_readonly()` (`connect(write=False)`), which
never reconfigures the collection, builds payload indexes or purges; `recall` and
`knn_tags` search through that same connection. Only `index --apply` takes the
mutating connection, `_get_qdrant()`, which on first use in a process runs
`update_collection`, 17 `create_payload_index` calls and `_purge_old_records`.

The refusal that matters: for `--apply`, `connect(write=True)` reads
`_retention_days()` before touching Qdrant and refuses when it is not 0, because
`_get_qdrant()` runs the startup purge on its first call in a process. Grooming re-indexes findings; with a non-zero
retention window that becomes an index-then-delete loop that reports success. The
wrapper prints the pass's own reason on stderr and appends one line per run to
`$LOCI_GROOM_STATE/runs.jsonl` (default `~/.loci/groom/runs.jsonl`), so "did this
ever actually run" has an answer.

Per-run ceilings: `LOCI_GROOM_VERIFY_INVESTIGATIONS` (5),
`LOCI_GROOM_VERIFY_FINDINGS` (10), `LOCI_GROOM_SUMMARY_INVESTIGATIONS` (12),
`LOCI_GROOM_REFLECT_ITEMS` (3), `LOCI_GROOM_BATCH` (16), `LOCI_GROOM_INDEX_MAX`
(2000: findings `index --apply` embeds per run unless `--limit` is given). `LOCI_GROOM_MODEL` is
unset on purpose — each backend names the same model differently, so
each tier resolves its own.

---

## MLOps loop

`mlops/loop.py` rebuilds the grounding dataset, retrains the classifier
ensemble, canary-evaluates the candidate, and promotes it if it beats the
baseline. It ran for the first time on 2026-08-29; before that it had queued
against a self-hosted runner that did not exist for 67 consecutive nights, and
every child process was unbounded (#238).

Scheduled from the user crontab through `scripts/mlops_loop_cron.sh`:

| When | What |
|---|---|
| `0 2 * * *` | full loop, into an isolated worktree |

**The loop promotes by writing into the repo.** `grounding_bleed_clf.joblib`,
`grounding_dataset.jsonl`, and `metrics.json` under `deep_think_loci/grounding/`
are all tracked, so running the loop in a working checkout leaves that checkout
dirty — how a 12,684-row rebuilt dataset ends up in an unrelated commit. The
wrapper runs it in `~/.loci/mlops/worktree`, reset to `origin/main` each night,
and prints what changed. **Nothing is applied automatically**; adopting a
promoted model is a deliberate commit.

Roughly twenty minutes end to end, the bulk of it GradientBoosting under 10-fold
CV. Each step is bounded at `LOCI_MLOPS_STEP_TIMEOUT` (3600s), and a step that
times out comes back as returncode 124 rather than hanging the run. Child output
is streamed as it arrives, prefixed with the script that produced it.

| Code | Meaning |
|---|---|
| 0 | ok — including steps deliberately skipped (Ollama unreachable, nothing new) |
| 1 | one or more steps **failed**, named in the summary line |

A skip is not a failure, and the log says which it was: a cadence-gated step that
could not run because the backend was unreachable says so rather than reciting
the cadence.

See [grounding-corpus-limits.md](grounding-corpus-limits.md) before reading much
into the scores — the CV figure it prints is a pair-level split and optimistic by
about two thirds of its margin over cosine.

---

## Manual operations

The commands below assume this repo is `loci` (github.com/rjmendez/loci):

```bash
LOCI=~/development/loci                              # your checkout
LOCI_PY=~/.hermes/hermes-agent/venv/bin/python3    # interpreter with the deps
```

`scripts/loci_groom_cron.sh` uses `$LOCI/mcp/.venv/bin/python` instead, and
`eval/run_eval.sh` reads `$LOCI_PY` with the same default as above.

### Rebuild MemGAS 3-level index

```bash
$LOCI_PY $LOCI/scripts/memgas_hierarchy.py --index
```

Run after major Mnemosyne consolidation, or when memgas_l1/l2/l3 collections get stale.

### Run MemGAS search

```bash
$LOCI_PY $LOCI/scripts/memgas_hierarchy.py --search "your query here"
```

### Detect skill shadows

```bash
OLLAMA_URL=http://localhost:11434 \
$LOCI_PY $LOCI/scripts/skillops_maintenance.py
```

Review SHADOW_RISK pairs. For sim=1.000 pairs: one is usually a duplicate install or
has an empty description — populate a distinctive description.

### Discover skill gaps (EXIF)

```bash
STATE_DIR=~/.claude/hook-state \
$LOCI_PY $LOCI/scripts/exif_skill_discovery.py
```

Review `~/.claude/hook-state/exif_discoveries.jsonl` for candidates. Promote manually:
```bash
cp -r ~/.claude/hook-state/candidate_skills/SKILLNAME ~/.claude/skills/SKILLNAME/
```

### Build SCoRe fine-tuning dataset

```bash
$LOCI_PY $LOCI/scripts/score_trace_collector.py
cat ~/.hermes/mnemosyne/data/score_traces/manifest.json
```

When `ready_for_sft: true` (≥ 10 correction pairs), the dataset is usable for SFT.

### Run eval harness

```bash
$LOCI/eval/run_eval.sh
```

Runs three scorers in sequence — `harness.py`, `grounding_gate_eval.py`, and
`grounding_gate_qf_eval.py` — and passes its arguments through to each.

> The CV figure `mlops/grounding/train.py` prints is a pair-level split and is
> optimistic by roughly 2/3 of its margin over cosine. See
> [grounding-corpus-limits.md](grounding-corpus-limits.md) for the leak-free
> numbers and what more findings are actually worth.

### Run executable chaos/adversarial hardening gates (pre-merge / pre-deploy)

Generate fresh artifacts first (for example a chaos run log plus the red-team report),
then gate them with one machine-readable check:

```bash
$LOCI_PY $LOCI/scripts/chaos_hardening_gate.py \
  --chaos-events artifacts/chaos/latest-events.jsonl \
  --adversarial-report scripts/redteam/reports/latest-sandbox-report.json \
  --max-timeout-rate 0.05 \
  --min-retry-recovery-rate 0.80 \
  --max-duplicate-effect-rate 0.0 \
  --min-provenance-completeness 0.99 \
  --max-candidate-bypass 0
```

The script prints JSON with explicit per-gate `pass`/`fail`/`skipped` states and
returns:

- `0` when all evaluated gates pass
- `1` when any gate fails (or when `--fail-on-skipped` is set and a gate is skipped)
- `2` on invocation/config errors

This makes it suitable for CI or release pipelines:

```bash
$LOCI_PY $LOCI/scripts/chaos_hardening_gate.py ... > hardening-gate.json
```

### Benchmark local Ollama generation honestly

`scripts/bench_local_models.py` is the latency/throughput harness for the local
generation tier. It does explicit discarded warmups, reports mean/stddev plus
`p50`/`p90`/`p99`, writes stable JSON, and only reports TTFT when it is actually
measuring streamed chunks instead of guessing.

```bash
$LOCI_PY $LOCI/scripts/bench_local_models.py \
  --model qwen2.5:3b \
  --concurrency 1 4 8 \
  --warmup 3 \
  --trials 20 \
  --output bench-local-models-qwen25.json
```

Use this when you need to check whether swarm fan-out is really parallel on the
current Ollama host or only appears parallel at the caller.

### Prefilter bulky agent output before cloud synthesis

`scripts/agent_output_prefilter.py` is an **opt-in** helper for workflows that
fan out to local/background agents, collect long result blobs, then hand those
results to an expensive cloud model for the final synthesis.

It composes the existing local-model tier:

- `semantic_relevance` keeps the chunks that best match the task context
- `semantic_dedup` collapses repeated chunks when embeddings are available
- `compress_text` condenses the kept span under a character budget

It always preserves the original text in the returned JSON. If the local tier
degrades, errors, times out, or produces a confidence score below the threshold,
the script fails open and returns the original text unchanged with
`fallback_used: true`.

```bash
cat agent-output.txt | \
$LOCI_PY $LOCI/scripts/agent_output_prefilter.py \
  --context "summarize the build blockers for PR review" \
  --threshold 0.6
```

### Swarm reasoning tool

`scripts/swarm_escalate.py` is now also exposed directly as the MCP tool
`swarm_reason`, so downstream MCP clients can invoke the 4-stage fan-out →
triage → selective escalation → synthesis chain without shelling out. The tool
returns one structured JSON object with `schema_version`, `topic`, `findings`,
`summary`, `stats`, plus diagnostic fields (`decomposition`, `triage`, `tiers`,
`lineage`). Like the script, it is fail-open: import/runtime errors degrade into
well-formed JSON instead of raising across the MCP boundary.

#### Production setup (swarm-first)

1. Ensure local generation lane is reachable (`LOCI_OLLAMA_GEN_URL`/`OLLAMA_GEN_URL`)
   and all configured tags resolve (`ollama show <tag>` for cheap/escalate/synthesize).
2. Set explicit swarm defaults in env/backends config as needed:
   - `LOCI_SWARM_CHEAP_MODEL`
   - `LOCI_SWARM_ESCALATE_MODEL`
   - `LOCI_SWARM_SYNTHESIZE_MODEL`
   - `LOCI_SWARM_DECOMPOSE_MODEL`
4. For MCP capacity guardrails, tune:
   - `LOCI_SWARM_MAX_INFLIGHT`
   - `LOCI_SWARM_MAX_FANOUT`
   - `LOCI_SWARM_MAX_SEEDS`
   - `LOCI_SWARM_MAX_SELF_CONSISTENCY_SAMPLES`
   - `LOCI_SWARM_MAX_REDUCE_GROUP_SIZE`

#### Reproducible run flow

```json
{
  "schema_version": 1,
  "topic": "Explain auth cache miss spikes after deploys",
  "findings": [
    {
      "subtask": "Check invalidation timing",
      "answer": "...",
      "confidence": "medium",
      "tier_reached": "escalated",
      "model": "...",
      "ok": true
    }
  ],
  "summary": "...",
  "stats": {
    "fanout_count": 12,
    "escalated_count": 3,
    "escalation_rate": 0.25
  }
}
```

CLI baseline (single seed, deterministic rollout baseline):

```bash
python3 scripts/swarm_escalate.py \
  "Explain auth cache miss spikes after deploys" \
  --fanout-count 12 \
  --pretty > artifacts/swarm-auth-cache-baseline.json
```

Canary expansion (explicitly opt in to stronger gates):

```bash
python3 scripts/swarm_escalate.py \
  "Explain auth cache miss spikes after deploys" \
  --fanout-count 12 \
  --seeds 3 \
  --self-consistency-samples 3 \
  --escalate-with-prior-context \
  --pretty > artifacts/swarm-auth-cache-canary.json
```

The script exits non-zero when `validate_swarm_result(...)` fails. Persist the JSON
artifact from each run and compare `stats`, `triage`, and `lineage` before promoting.

#### Validation gates before promotion

```bash
python3 -m pytest scripts/tests/test_swarm_escalate.py -q
python3 -m pytest mcp/tests/test_swarm_reason_tool.py -q
python3 -m pytest mcp/tests/test_backends.py -q
```

If you changed tier routing/defaults, also run:

```bash
python3 -m pytest scripts/tests/test_model_catalog.py -q
```

#### Failure handling and rollback

| Symptom | Likely cause | Operator action |
|---|---|---|
| `degraded: true` with summary "Swarm reasoning degraded..." | wrapper/import/runtime failure in `swarm_reason` | Keep artifact, treat as non-authoritative, rerun CLI `swarm_escalate.py` directly to isolate |
| `swarm_reason busy: global inflight limit ... reached` | `LOCI_SWARM_MAX_INFLIGHT` saturated | Retry after queue drains, or temporarily raise `LOCI_SWARM_MAX_INFLIGHT` |
| Many escalations with low confidence | cheap tier underpowered for workload | raise `self_consistency_samples`, enable `--escalate-with-prior-context`, or temporarily pin stronger `--cheap-model` |
| Empty/unparseable synthesis in think mode | reasoning consumed synthesis budget | keep `--synthesize-think` optional; built-in fallback already retries with normal synthesis |

#### Operational procedures

1. **Daily production mode:** run single-seed baseline for routine jobs.
2. **Canary mode:** enable one tier knob at a time (`seeds`, `self-consistency`, then `synthesize-think`).
3. **Incident containment:** force deterministic low-risk mode (`--seeds 1`, no `--synthesize-think`, no consensus), archive failing JSON, open follow-up.
4. **Rollback defaults:** pin known-good models with `LOCI_SWARM_ESCALATE_MODEL` / `LOCI_SWARM_SYNTHESIZE_MODEL` (or `[ollama].swarm_escalate_model` / `swarm_synthesize_model`), then re-run validation gates. Unset, both follow `[ollama].verify_model` -> `gen_model` -> `qwen2.5:3b`. Pick tags that fit one GPU.

Query longitudinal scores:

```bash
curl -s -X POST $QDRANT_URL/collections/eval_scores/points/scroll \
  -H "api-key: $QDRANT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"limit": 50, "with_payload": true, "with_vector": false}' \
  | python3 -c "import json,sys; pts=json.load(sys.stdin)['result']['points']; [print(p['payload']['run_date'], p['payload']['task_name'], p['payload']['score']) for p in sorted(pts, key=lambda x: x['payload']['run_date'])]"
```

### Force Mnemosyne → Qdrant sync

```bash
QDRANT_API_KEY=$QDRANT_API_KEY \
$LOCI_PY $LOCI/scripts/mnemosyne_qdrant_sync.py
```

This only adds and re-embeds. To also delete points whose memory is gone from SQLite, pass
`--prune`; it requires `HERMES_AGENT_ID` and `HERMES_PROFILE` to be set and refuses to delete
more than half of this host's points in one run unless `--force-prune` is also given.

### Run a groom pass by hand

```bash
$LOCI/scripts/loci_groom_cron.sh index          # dry run: reports coverage, writes nothing
$LOCI/scripts/loci_groom_cron.sh index --apply  # upsert missing hot/warm findings
```

Index coverage and missing counts exclude intentional cold-tier findings; legacy
findings without a tier remain eligible. The report retains total `on_disk` and
collection-wide `indexed` counts, adds `eligible` and `cold` counts, and reports
failed writes (including missing text) as `failed` with status `degraded`.
`indexed` counts every point in the shared collection; `indexed_eligible` is the
part that covers this corpus and `foreign_points` the points no local finding
owns (other hosts' investigations).
A finding whose id Qdrant cannot take as a point id (not a UUID or unsigned
int) can never be indexed: it is counted as `unindexable`, listed in
`unindexable_ids` (first 20) and skipped, and does not make the run degraded.
Only UUID strings (any form Qdrant parses; compared in canonical lower-case
form) and ints in [0, 2**64) are point ids; a digit string such as `"123"` is
not. `--limit` must be a positive integer. A dry run's `sample_missing` is in
the order `--apply` takes them, newest first.

Lock spans: a finding whose investigation logs were written within the racy
window (2 s) goes to the back of the batch (up to 3 times) so settled
investigations proceed; otherwise the pass waits the window out, unlocked,
before its locked check. The locked lookup is then two stats, and only a write
landing between that refresh and the lock costs a parse under it.

`--apply` embeds at most `cap` findings per run (`LOCI_GROOM_INDEX_MAX`, default
2000, or `--limit`), newest `created_at_ts` first, reports `backlog` (missing
findings left for later runs) and logs a warning when the cap held some back. A
dry run reports `cap` and `would_apply`, what the next `--apply` would embed.

Backfill plan for the 2026-12-17 backlog (43,712 eligible findings missing, none
purged — retention is 0): 40,965 are the `icepick-dataset` bulk ingest of
2026-10-29, written straight to JSONL and never embedded; 2,747 are scattered
store-time index failures (1,874 in `flybrain-queue-health`). The scheduled
`index --apply` drains it at the default cap in 22 runs, newest first, so the
scattered recent losses go first and the bulk dataset last. To keep a dataset out
of the index, demote it to cold (`memory_demote`) before those runs reach it.

Retracted findings (folded from the investigation's `retractions.jsonl`) are not
eligible either and are counted as `retracted`: `memory_retract` keeps the Qdrant
point and flags its payload, and a re-upsert from the JSONL row would write the
point back without that flag.

`memory_demote` and `memory_retract` can land while `--apply` runs, after the pass
took its snapshot. Each write therefore re-reads the finding's current state (last
row for the id, plus the retraction log) under the investigation `.lock` first,
skips it if it is now cold, retracted or gone (`skipped_now_cold`,
`skipped_now_retracted`, `skipped_now_gone`), and upserts the row it just read.
After a successful upsert it checks again under the same lock: a finding demoted
during the embedding has the point just written deleted (`rolled_back_now_cold`,
`rolled_back_now_gone`); one retracted meanwhile has it flagged `retracted` as
`memory_retract` would (`flagged_now_retracted`). A failed upsert is counted as
`failed` and not rolled back. The logs are parsed outside the lock and re-parsed
only when their (inode, mtime_ns, size) changed, so a locked span is two `stat`
calls; store calls give up on that lock after 1.5 s. A log modified within 2 s of
its parse is not trusted from the cache (a same-size rewrite in one timestamp tick
keeps that key) and is re-parsed on each check, under the lock too, until it
settles. A finding whose check failed
(busy lock, unreadable log) is counted as `failed`; one whose re-check failed is
also listed in `unverified`. An investigation whose `retractions.jsonl` cannot be
read is listed in `retractions_unreadable`.

Exit 3 means the pass refused or degraded; the reason is on stderr. See
[Passive grooming tier](#passive-grooming-tier).

### Merge re-verification poller

`scripts/merge_reverify.py` polls `gh` for PRs merged since a per-repo high-water
mark (`$LOCI_MEMORY_DIR/_reverify/state.json`). For each finding that cites a
changed file (exact path in the text or in `code_refs`, including the old path of
a rename) it records the merge on the finding's one open re-verify item in its own
investigation's coordination queue (`scope_kind` `finding_reverify`). `notes.merges`
lists each merge with its PR, merge SHA, changed files, changed line ranges and
the cited lines that fall inside changed hunks. It never demotes or retracts.

- One open item per finding: while an item is `queued` or `claimed`, later merges
  are appended to it. Once it is `done`, `blocked` or `cancelled`, the next merge
  opens a new item, `reverify:<finding id>:<sha[:12] of that merge>`.
- Idempotent per (finding, merge SHA): a rerun or a reset mark changes nothing.
- Cold and retracted findings are skipped (re-checked under the investigation
  `.lock` at enqueue time). Each repo only reaches the investigations in its scope
  (`DEFAULT_SCOPES`, or `--config`).
- A file changed by more than `--churn-threshold` (3) of the repo's merges in the
  last `--churn-days` (14) is churned. The window is time-based, so a repo merging
  150 PRs a week is weighed over the same span as one merging three. A merge whose
  every cited file is churned is marked `low_priority`, and an item whose merges
  are all low priority has `priority: low`. It is still queued.
- Churn is counted over the window ending at the run time, not at each merge's
  time: every merge recorded in one run sees the same counts.
- `--config` takes `{repo: [investigation globs]}`, or per repo
  `{"investigations": [...], "churn_days": N, "churn_threshold": K}` to override
  the churn settings for that repo. `investigations` is required, `churn_days` is a
  number in (0, 3650], `churn_threshold` an integer >= 0, and other keys are
  rejected. A bad entry degrades that repo (`error: config: ...`); the other
  repos still run. Bad command-line values are refused before anything runs.
- Searches start one day before the mark (the search is date-only, and its day
  need not be UTC); results at or before the mark are dropped. Only merges at
  least 5 minutes old are recorded, and the mark only moves over those. A merge
  the search index shows within those 5 minutes is picked up next run; one that
  shows up later than that, behind a mark that has already moved past it, is
  missed.
- A search that returns `--limit` PRs may be cut off: the repo is degraded and its
  mark stays. `--limit` is at most 1000, because GitHub search returns no more
  than 1000 results. A repo with 1000 or more merges since the day before its
  mark therefore stays degraded on every run until the mark is moved by hand. To
  do that, stop any scheduled run, edit `$LOCI_MEMORY_DIR/_reverify/state.json`
  and set `repos["<owner/name>"]` to a later merge, for example
  `{"merged_at": "2026-12-10T00:00:00Z", "pr": 0, "merge_sha": ""}`. Merges at or
  before that time are then never queued for that repo.
- A retraction or findings log that cannot be read (for example a directory or
  a permission error) leaves that investigation out of the run
  (`retractions_unreadable`). Repos whose scope covers it are degraded and keep
  their mark until it is readable; other repos run normally. If the log becomes
  unreadable during the run, the write fails for that PR and the mark stays.
- First run per repo: only merges from the last `--initial-days` (7) count, and the
  mark is always set (`--initial-days 0` queues nothing and starts the mark at now
  minus the 5-minute settle time).
- A PR whose items could not all be written keeps the mark before it, so the next
  run retries. Exit 3 means degraded (a `gh` error or a failed write).

There is no webhook: nothing on this host accepts inbound connections. It needs
`gh` logged in.

```bash
python $LOCI/scripts/merge_reverify.py --dry-run          # what would be queued; writes nothing
python $LOCI/scripts/merge_reverify.py                    # enqueue + advance the marks
python $LOCI/scripts/merge_reverify.py --repo rjmendez/loci --json
```

Scheduling it (not done by default; the owner approves it) -- Windows, hourly:

```powershell
$py = (Get-Command python).Source
$act = New-ScheduledTaskAction -Execute $py -Argument "$env:LOCI\scripts\merge_reverify.py"
$trg = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "Loci-MergeReverify" -Action $act -Trigger $trg
```

or cron: `23 * * * * python $LOCI/scripts/merge_reverify.py >> ~/.loci/reverify.log 2>&1`.

### Check the adversarial skeptic

```bash
$LOCI/mcp/.venv/bin/python $LOCI/eval/verify_skeptic_eval.py [trials] [votes]
```

A fixed, self-contained case set — every case carries its own context, so no
commit to this repo can falsify a label. The headline number is FALSE REFUTATION,
not accuracy: "uncertain" leaves a finding unverified and is harmless, "refuted"
on a true claim is the damage.

### Offload tool loop

`offload_tool_loop` lets the local Ollama model work a multi-step, read-only tool
workflow so the calling cloud model does not pay for the intermediate steps
(issue #376, MVP). The local model emits one JSON intent per turn; every intent is
validated against a closed registry in `mcp/offload_loop.py` (`TOOL_SPECS`), executed
under budgets, and fed back as untrusted data. The registry is code: env vars and
arguments can only remove tools, never add them. No cloud model is called inside the
loop; a run that cannot finish returns `status="fallback"` plus a compact `handoff`
and the caller continues from that.

Read-only tools: `investigation_search`, `investigation_entity_lookup`,
`investigation_list`, `investigation_load`, `memory_health`, `code_graph_query`
(stricter Cypher guard: MATCH/WITH/UNWIND/RETURN only, no `;`, no CALL/LOAD/etc.).
Model-supplied `investigation_id`s must already exist. `investigation_id=` on the tool
pins the run to one investigation: it overwrites the `investigation_id` argument of every
tool that has one, and removes the tools that cannot be scoped (`investigation_list`,
`code_graph_query`) from the allowlist for that run (they are also denied as
`pinned_unscoped`).

| Env var | Effect |
|---|---|
| `LOCI_OFFLOAD_DISABLE=1` | tool returns fallback `disabled` |
| `LOCI_OFFLOAD_TOOLS=a,b` | narrows the allowlist (never widens) |
| `LOCI_OFFLOAD_AUDIT_DIR` | audit directory (default `<memory dir>/../audit/offload`) |
| `LOCI_OFFLOAD_AUDIT_FULL_PROMPTS=1` | also store every full prompt (default: sha256 + length) |

Budgets default to 8 steps / 8 tool calls / 120 s / 32 KiB fed back, and are clamped
to hard ceilings of 20 / 20 / 300 s / 256 KiB. Per-tool output is capped (4 KiB) and
marked `[truncated N bytes]`; a prompt over 16 KB stops the run rather than being
silently truncated by Ollama.

Stop reasons (`reason`; only `finished` is `status="done"`): `finished`, `gave_up`,
`max_steps`, `max_tool_calls`, `timeout`, `output_budget`, `prompt_budget`, `bad_turns`
(3 consecutive unparseable replies), `denied_streak` (3), `repeat_call`, `no_progress`
(3 identical results), `tool_error_streak` (2), `tool_timeout` (2 abandoned calls),
`model_unavailable` (transport failure or empty reply; a reply cut off mid-JSON counts as a bad turn instead), `approval_required` (a non-read-only
spec was requested; never executed), `audit_unavailable`, `no_tools_allowed`,
`disabled`, `tools_unbound`, `unknown_investigation`, `bad_task`, `wrapper_exception`.

Audit: one file per run, `offload-<YYYY-MM-DD>-<run_id>.jsonl`, one JSON record per
event (`run_start`, `model_call`, `model_call_result`, `intent`, `decision`,
`tool_result`, `run_end`) with `v`, `run_id`, `seq`, `ts`. The `decision` record is
written before the tool executes; if it cannot be written the tool is not run. Purge
by deleting old files. `offload_loop.aggregate_metrics(dir, days=7)` summarises
`run_end` records (no MCP tool for it yet).

Warm the model first (`scripts/gpu_warm.py`): a ~70 s cold load otherwise consumes the
elapsed budget. `python scripts/offload_demo.py` runs the loop offline with a scripted model (mechanics only).

Token figures in `metrics` are ESTIMATES, not billed tokens: `est_tokens_local =
(prompt + completion bytes) // 4` is the local model's traffic and `est_tokens_returned =
returned_bytes // 4` is what the caller pays to read the result. No cloud saving or
baseline is reported: a number derived from the local model's own traffic says nothing
about what a cloud loop would have cost, and a fallback run may cost the cloud more.
Measuring that needs a real cloud-driven run of the same task.

Status of the acceptance criteria: the loop mechanics are tested offline with a scripted
model and fake tools (`mcp/tests/test_offload_loop.py`, `scripts/offload_demo.py`).
Criterion 1 (a real local lane completing a multi-step workflow) and criterion 5 (a
demonstrated reduction in cloud token spend) are NOT demonstrated: no warmed-lane run
against a real investigation is recorded yet.

Residual risks: the `answer` is the local model's unverified claim
(`answer_provenance: local_model_unverified`); Mnemosyne recall inside
`investigation_search` is an external package and may bump access counters; a tool that
times out leaves an abandoned worker thread (capped at 2 per run); the audit has no
secret redaction or hash chain; small local models may fall back often (safe, but less
saving). Out of scope for this MVP: planner/executor split, swarm intent voting, write
tools, approval tokens, cloud-vs-offload dashboards. Issue #376 is only partly done.

### Brain-cluster operations (moved)

The brain-cluster runbooks that used to be here (trainlog privacy scrub, feedback
retraining gate, preflight/deploy/rollback/incident checklists, and the
queue/drift/threshold/promotion alert playbooks) moved to `rjmendez/flybrain` with
the code they operate. The in-server `flybrain_cluster_*` / `flybrain_expert_inspect`
MCP tools were removed from Loci; see [FLYBRAIN.md](./FLYBRAIN.md).

---

## Claude Code hooks

This repo ships three hooks in `scripts/hooks/`. Each reads a JSON payload on
stdin and exits 0 on any event name it does not recognise.

| Script | Events accepted | Purpose |
|---|---|---|
| `pre_llm_grounding.py` | `UserPromptSubmit`, `SubagentStart` (and legacy `pre_llm_call` / `PreLlmCall`) | per-turn Qdrant grounding injected into the prompt |
| `pre_tool_grounding.py` | `PreToolUse` (and legacy `pre_tool_call`) | tool-call audit |
| `session_end_sync.py` | `Stop` — reads `transcript_path` from the payload | session → `loci_sessions` |

Install and drift-check them with `scripts/hooks/install.sh`:

```bash
scripts/hooks/install.sh          # copy repo -> ~/.claude/hooks, backing up what is there
scripts/hooks/install.sh --check  # report drift, exit 1 if any, change nothing
```

Run `--check` before trusting a hook. The deployed and repo copies have diverged
silently before — a hand-edited `pre_tool_grounding.py` accepted `PreToolUse`
while the repo copy accepted only the Hermes name, so a fresh install would have
disabled the hook.

`--check` also reads `~/.claude/settings.json` (`$CLAUDE_SETTINGS`) and prints
`UNMANAGED` for any hook an event invokes out of the hooks dir that this repo does
not ship — on the reference host, the `Stop` wrapper `session_end_sync.sh`, which
supplies `QDRANT_URL` and the embedding endpoint and exists in no commit. Those
lines do not affect the exit status; only file drift does. Grading only the
shipped files meant `--check` said "hooks in sync" without looking at the file the
`Stop` hook actually runs.

### Finding tags (off by default)

`HOOK_BLOCK_TAGS=1` turns block lines into `[loci-memory|0.82|f:<first 8 of id>] text`,
adds a footer sentence asking for the tag of an item that changed the answer, and logs
`block_format: 2`. `session_end_sync.py` then scans the assistant text and tool inputs
added since its last run (offsets in `instrumentation/stop_offsets/`) and appends a
`referenced` row to `memory_use_hook.jsonl`. Both hooks need the variable and
`LOCI_MEMORY_DIR`, so check the environment of the `Stop` command as well as the prompt
hook's. The footer can change behaviour by itself, so collect a baseline at format 1
first, and label a sample of `referenced` rows by hand before reading them as use.
Undo: `HOOK_BLOCK_TAGS=0`.

### Ranker A/B (off by default)

`HOOK_AB_VARIANT` is empty, `v3+phero` or `v3+use_prior`. With a variant, half the sessions
(`sha256(session_id)`, first 8 hex, mod 2) run it as arm B; the rest are arm A. A turn that
is not logged or has no session id stays on the current ranker. Run one variant at a time,
after four weekly baseline rows exist, and record the start in Loci.

- `v3+phero`: arm B has pheromone boost 0.08 and deposit 1.0; arm A has both at 0.
- `v3+use_prior`: arm B multiplies relevance by `0.85 + 0.6p`, held within 0.85-1.15, with
  `p = (uses+1)/(injections+5)` from `instrumentation/use_prior.json`. The fold fits that
  file from events before the current day; a file older than 14 days is ignored, and those
  turns are left out of the experiment in both arms.

The fold takes one verdict, when each arm has 1,100 selected items: `use_rate_B -
use_rate_A`, tested by permuting the arm labels over sessions (10,000 shuffles, fixed
seed). `pass` needs a positive difference with one-sided p < 0.05, a contradicted rate in B
not above A and no leaks; `fail` a negative difference with p < 0.05; anything else is
`no_difference`. The verdict is appended to `ab_verdicts.jsonl` and never recomputed. Each
run prints the four counts and the test name. A use is matched to an injection by finding
id and time, not by session, so a finding injected in both arms can be credited across them.

Nothing changes the default: after `pass`, a person does. Undo: `HOOK_AB_VARIANT=""`.

Two payload shapes to get right when writing a new hook; both were wrong until
#228, and all three hooks ran, exited 0, and did nothing:

- Claude Code puts the prompt text at the **top level** as `prompt`.
  `extra.user_message` is the Hermes shape and is empty under Claude Code.
- A named-vector Qdrant **search** takes `{"name": "dense", "vector": [...]}`.
  `{"dense": [...]}` is the **upsert** shape and returns HTTP 400.

`scripts/install_hooks.sh` is unrelated — it symlinks the git `post-commit` hook
into `.git/hooks`.

---

## Portability (new machine setup)

No infra address or path is hardcoded. To stand up on a new machine:

1. `cp backends.toml.example ~/.loci/backends.toml` and fill in the endpoints and
   keys for this machine — Ollama, Qdrant, embed/rerank models, memory dir.
   This is the durable channel: it needs no third-party import and no launcher
   that remembers to export anything. Leave a section blank on a laptop that
   runs its own Ollama; the local probe finds it.
   For cloud/offload setup, use `scripts/loci_setup_verify.py`:

   ```bash
   # Apply values from local key files into ~/.loci/backends.toml then verify.
   python scripts/loci_setup_verify.py \
     --apply \
     --cloud-tier on \
     --openrouter-key-file ~/.openrouter \
     --abliteration-key-file ~/.abliteration \
     --openrouter-url https://openrouter.ai/api/v1 \
     --abliteration-url https://api.abliteration.ai/v1

   # Verify only (no writes).
   python scripts/loci_setup_verify.py --config ~/.loci/backends.toml --check-tmux-sessions
   ```

   Safety notes:
   - API keys are read from local key files and written to local user config only
     (`~/.loci/backends.toml` by default).
   - The tool refuses `--apply` to repo-tracked paths.
   - The tool reports key presence/missing status only; it does not print key values.
2. `scripts/hooks/install.sh` to place the three hooks in `~/.claude/hooks`.
3. Register them in `~/.claude/settings.json`. Hook paths there are absolute —
   JSON does no `$HOME` expansion.
4. `mkdir -p ~/.claude/hook-state`
5. Qdrant credentials go in `~/.loci/backends.toml` under `[qdrant]`, or in
   `~/.claude/settings.json` at `mcpServers.loci.env.QDRANT_API_KEY`.

The one setting worth checking by hand on a new machine is
`LOCI_QDRANT_RETENTION_DAYS`. The code default is 0, and 0 is safe, so a fresh
install needs nothing — but a stray non-zero value anywhere in the chain makes
the first Qdrant call of every process delete findings.

---

## #383 deploy runbook

Deploys the honesty-audit fixes (#383) and their follow-ups together. Run it
top to bottom on the host that runs `loci-mcp`. Paths below are the defaults:
`LOCI_MEMORY_DIR=~/.loci/memory-sessions`, the user unit
`~/.config/systemd/user/loci-mcp.service`. Substitute yours.

What changes behaviour on deploy (read before starting):

- **ACL identity.** `requesting_agent_id` (and `memory_route`'s `agent_id`) can
  only *narrow* access now. The identity the ACL checks is the transport-bound
  one: a per-agent bearer token from `LOCI_MCP_AGENT_TOKENS` on the HTTP
  transports, or a `/bootstrap` session token on A2A. With stdio, a shared
  `LOCI_MCP_TOKEN`, or unauthenticated loopback, there is nothing to bind, and
  the caller is the process identity `HERMES_AGENT_ID`. **Limitation:** on
  those transports every client is the same agent, so ACLs separate
  investigations between *deployments* (processes), not between clients of one
  process. To separate clients, give each one its own token (see step 6).
  `grounding`, `memory_route`, `investigation_as_of`, `rag_context_search` and
  `memory_surface` are gated now, and each reports `excluded_acl`.
- **Retraction propagation.** `memory_retract` (applied) sets `retracted: true`
  on the finding's own Qdrant point payload and stamps `valid_until` on
  matching Mnemosyne `working_memory` / `episodic_memory` rows. `memory_restore`
  clears exactly what retract wrote. Nothing is deleted. The legacy Mnemosyne
  `memories` table has no lifecycle column: its rows are counted in the reply
  (`legacy_unflagged`) and left alone, so `mnemosyne_qdrant_sync.py` can still
  copy those texts into the `mnemosyne` collection. `LOCI_RETRACT_PROPAGATE=0`
  turns propagation off. The reply's `propagation` block reports per-store
  status. `failed` means the tombstone applied but that store was not updated.
- **memory_promote** returns `ok:false, retryable:true` when the Qdrant upsert
  did not land. Re-running it with the same tier retries the index write.
- **docs_recall / docs_search** return the real lexical score (1.0 for a phrase
  match, else the fraction of query tokens matched) with `score_kind:
  "lexical"`. The fixed 0.95 is gone, and hits are ranked by that score.
- **Coordination queue** writes hold `<investigation>/.lock`. A contended call
  returns `{"error": "busy", "retryable": true}` instead of silently losing the
  write.

### 1. Stop the service

```bash
systemctl --user stop loci-mcp
systemctl --user is-active loci-mcp   # expect: inactive
```

Stop anything else that writes the store too: the A2A server, cron grooming
(`loci_groom_cron.sh`), `mnemosyne_qdrant_sync.py` and reflection-loop ticks.

### 2. Back up `~/.loci`

```bash
TS=$(date -u +%Y%m%dT%H%M%SZ)
tar -C ~ -czf ~/loci-backup-$TS.tgz .loci
tar -tzf ~/loci-backup-$TS.tgz | head      # sanity check it is readable
```

If the Mnemosyne database will take retraction stamps (it will, whenever
`MNEMOSYNE_DATA_DIR` holds a `mnemosyne.db`), back it up as well:
`cp "$MNEMOSYNE_DATA_DIR/mnemosyne.db" ~/mnemosyne-backup-$TS.db`.

### 3. Migrate legacy access rows (dry run, then apply)

```bash
PY=~/development/loci/mcp/.venv/bin/python
$PY scripts/migrate_access_rows.py --memory-dir ~/.loci/memory-sessions          # dry run
$PY scripts/migrate_access_rows.py --memory-dir ~/.loci/memory-sessions --apply  # writes findings.jsonl.bak-<ts> first
```

Check that the dry-run counts match what `--apply` reports.

### 4. Inspect, then move aside, the legacy `undefined` investigation dir

Older builds wrote findings for callers that passed the literal string
`undefined` as an investigation id. That directory fails id validation, is
listed as `malformed` by the recall filter, and keeps `memory_health`'s
`retraction_integrity` at `warn`.

```bash
D=~/.loci/memory-sessions/undefined
ls -la "$D"; wc -l "$D"/*.jsonl
head -c 2000 "$D/findings.jsonl"      # decide whether anything in it is worth re-filing
mkdir -p ~/.loci/quarantine
mv "$D" ~/.loci/quarantine/undefined-$TS
```

Move it outside `memory-sessions`: global scans walk every directory under
that root. Do not delete it. Re-file anything worth keeping through
`investigation_store` under a real id once the service is back.

### 5. Set `LOCI_DOCS_ROOTS` if docs ingest reads outside the code root

`docs_ingest_indexer` only reads under `LOCI_DOCS_ROOTS` (`:`-separated), or under
the code root when that is unset. If you ingest docs from anywhere else, add
the variable to the unit:

```bash
systemctl --user edit loci-mcp
# [Service]
# Environment=LOCI_DOCS_ROOTS=/home/<you>/development/loci/docs:/home/<you>/notes
```

### 6. (Optional) Bind MCP client identity

If more than one agent talks to this server and ACLs should tell them apart,
give each agent its own bearer token. Keep the tokens out of the unit file:

```bash
install -m 600 /dev/null ~/.loci/agent-tokens.json
# {"agent-a": "<python3 -c 'import secrets;print(secrets.token_hex(32))'>", "agent-b": "..."}
systemctl --user edit loci-mcp
# [Service]
# Environment=LOCI_MCP_AGENT_TOKENS_FILE=%h/.loci/agent-tokens.json
```

Each client then sends `Authorization: Bearer <its token>`. The server refuses
to start if the file does not parse, or if `LOCI_MCP_TOKEN` is also used as an
agent token.

### 7. Backfill provenance tiers (dry run, then apply)

```bash
$PY scripts/backfill_provenance_tiers.py --memory-dir ~/.loci/memory-sessions          # per-rule counts, writes nothing
$PY scripts/backfill_provenance_tiers.py --memory-dir ~/.loci/memory-sessions --apply  # backs up, then appends
```

The dry run prints how many findings each rule would tag and how many stay
untagged (`no_unambiguous_rule`, `conflict`, `explicit_tier`). `--apply` writes
only `<inv>/provenance_updates.jsonl` (append-only). It first copies every log
it will append to, plus the planned records and a `ROLLBACK.txt`, into
`~/.loci/backups/provenance-backfill-<ts>/`. A second run tags nothing
(`already_backfilled`).

### 8. Restart

```bash
systemctl --user daemon-reload     # only if you edited the unit
systemctl --user start loci-mcp
systemctl --user is-active loci-mcp
journalctl --user -u loci-mcp -n 50 --no-pager   # no tracebacks; note the token log line if step 6 ran
```

Restart the A2A server and re-enable any cron jobs you stopped in step 1.

### 9. Post-deploy checks

Run these through an MCP client connected to the service:

1. `loci_health` returns `status: ok` (or `degraded` only for a backend you
   know is down). `code_version` matches the deployed commit.
2. `memory_health` returns `retraction_integrity: ok`. `warn` here usually means
   the `undefined` dir is still under `memory-sessions` (step 4).
3. A `pre_answer_check` sanity probe. Use `record=false` so the probe leaves no
   trace. Pick an investigation with a known tool-verified finding:
   `investigation_pre_answer_check(investigation_id=<id>, claims=[<that finding's text>], record=false)`
   should support the claim. A made-up claim should come back in
   `unsupported_claims`, and a claim that only a `[reasoned]` finding supports
   should come back `provenance_blocked`.
4. `docs_recall("<a phrase you know is indexed>")` returns `score: 1.0` and
   `score_kind: "lexical"`.
5. If step 6 ran: from agent-a's token, `investigation_load` on an investigation
   whose ACL excludes agent-a returns `permission_denied`, even with
   `requesting_agent_id` set to a member.

### 10. Rollback

1. `systemctl --user stop loci-mcp`
2. Check out the previous release in the service's checkout, or `git revert`
   the merge.
3. Restore the store: `rm -rf ~/.loci && tar -C ~ -xzf ~/loci-backup-$TS.tgz`.
   This undoes steps 3, 4 and 7 together. To undo only the backfill, follow
   `ROLLBACK.txt` in the backfill backup dir. The appended log is the only file
   it touched.
4. Qdrant points flagged by retractions made *after* the deploy keep
   `retracted: true` in their payload. The previous release ignores that key,
   so no action is needed. To clear it anyway, `memory_restore` each finding
   before rolling back.
5. If you restored the Mnemosyne backup, stop Mnemosyne writers first. The
   stamps are plain `valid_until` values, so the previous release reads them as
   Mnemosyne's own expiry.
6. Remove any `LOCI_MCP_AGENT_TOKENS*`, `LOCI_DOCS_ROOTS` or
   `LOCI_RETRACT_PROPAGATE` lines you added to the unit, then run
   `systemctl --user daemon-reload && systemctl --user start loci-mcp`.

---

## Known issues and limitations

| Issue | Severity | Workaround |
|---|---|---|
| `settings.json` hook paths are hardcoded (no `$HOME` expansion in JSON) | LOW | Manual edit on new machine |
| Ebbinghaus timestamp format warnings for microsecond ISO strings | LOW | Non-fatal; entries fall back to 30-day default decay |
| `eval/harness.py` mean_score=0.167 baseline is low | INFO | Keyword matching is strict; trend matters more than absolute value |
| MemGAS index takes ~5min for 500+ entries (sequential embed) | MED | Run `--index` in off-hours; add batch embedding |
| agentHER requires a generative Ollama model to be available | MED | Set `AGENTHER_GEN_MODEL` to your installed model (default: `llama3.2:latest`) |
| The `verify` groom pass false-refutes 22% of true claims | HIGH | Do not schedule it. Measured by `eval/verify_skeptic_eval.py`; five prompt/guard variants were neutral or worse (#231) |
| Hermes cron jobs can fast-forward forever if a stale `next_run_at` is never persisted | MED | Use `scripts/hermes_cron_runner.py`, which executes one catch-up run and writes the future `next_run_at` on the same tick (#205) |
| `backends.toml.example` has no `[qdrant] retention_days` key | LOW | The key is read (`qdrant_ops._retention_days`) but not shown in the example; the code default of 0 applies |
| SCoRe `corrections=0` until sessions accumulate overlap | INFO | Corrections require same-session failure→success pairs; grow naturally |


## Hillclimb (graded self-improvement)

`mcp/hillclimb.py` improves one graded surface at a time. A suite supplies graded cases and an allow-list
of surfaces (a prompt guidance block, a numeric knob, a choice). Each round the proposer sees the
failing train cases and proposes ONE change. It is accepted only when train improves by `--margin`
(default 0.02) and the held-out test split improves by `--test-gain` (default 0.01); train up with
test flat is reverted as overfitting. The split is by case-id hash, so adding cases never moves old ones.

Before climbing it checks the grader: re-scoring must agree, each split should have at least 5 cases,
and a baseline at or above 0.95 (train or test) means no headroom, so the run stops (`--force` overrides).
Infrastructure failures (model down) are excluded from the mean; over 20% aborts the run.

    python mcp/hillclimb.py run --suite triage --rounds 6
    python mcp/hillclimb.py status --suite triage
    python mcp/hillclimb.py promote --suite triage     # candidate_overlay.json -> overlay.json
    python mcp/hillclimb.py rollback --suite triage    # previous overlay, else built-in defaults

A run never changes production. Consumers read `overlay_get(suite, key, default)`, which returns the default
when nothing has been promoted. State is under `<data home>/hillclimb/<suite>/` (`runs.jsonl` ledger with
patches, rationales, scores and case ids only; no case text). Built-in suite: `triage` (reflection
triage classifier, surface `guidance`, cases in `eval/hillclimb/triage_cases.jsonl`, override with
`LOCI_HILLCLIMB_TRIAGE_CASES`). Another suite plugs in as `--suite module:factory`. The proposer model
is the gen model, or `LOCI_HILLCLIMB_MODEL`.

### Hillclimb: real labels for the triage suite

The synthetic cases are too few to rank patches. Real ones come from the reflection loop:

- `hillclimb.capture_observations(batch)` keeps a scrubbed, de-duplicated copy of each processed tick item
  (kind, path tail, event/tool counts, short error and warning text; secrets, emails, long hex redacted) in
  `<data home>/hillclimb/reflection_triage/observations.jsonl`. De-duplication is by content, so one pattern seen in a
  hundred files is one item. Message text the tick reports as "errors" (workflow-harness prompts, teammate
  messages, anything over 120 chars) is dropped, and an item is kept only if a real error or warning
  remains. `hillclimb.py prune` re-applies that filter to rows captured earlier. The scheduled driver calls
  capture after each tick; it never raises.
- `python mcp/hillclimb.py label [--n 30] [--model] [--skipped]` shows one observation at a time. First answer:
  `r` regression, `f` flaky, `c` config/env, `n` noise, `u` unknown, `x` not a failure, `s` skip, `q` quit. For a
  category, a second line takes novelty and an optional note: Enter = unclear, `k` known pattern, `w` new,
  and anything after a colon is the note (`w: first time since the upgrade`). `x` asks why (optional) and records
  the item's error keys in `rejected.jsonl`: capture then drops later items whose only errors/warnings are keys
  you rejected, and `prune` applies the same to what is already stored. `--model` prints the classifier's answer
  only after you answer, and tallies agreement. Labels append to `labels.jsonl` and resume where you left off.
  `--decide` does the same with the decision model (`docs/decision_model.md`), with its confidence.
  `label --review [--n 30] [--proposals FILE]` reviews a model's proposals (`labels_claude.jsonl`: `{id, gold, rule,
  note, labeler}`) instead of labelling from scratch: Enter accepts, a letter changes, `x` rejects, `s` skips (kept
  in `review_skipped.json`), `q` quits. Proposals are shown rule by rule, largest first, so a few reviews test every
  rule. Reviewed labels join `labels.jsonl` with `labeler` ending in `+human-review` and the original `proposed`
  category; an unreviewed proposal is never a label. It ends with how often you accepted each rule, which is the
  proposer's measured accuracy on that rule. Enter is easy to press: read the evidence line, and distrust a run of
  accepts on a big rule.
  Scoring: a label with a novelty of known or new is graded on category and novelty (mean of the two); `unclear`
  is not graded, and labels without a novelty (synthetic, older) are graded on category alone. Notes are shown to
  the proposer next to the failing case.
- `python mcp/hillclimb.py labels` shows counts (labelled, rejected, with notes), per-category and per-novelty totals, and whether the real train and test splits each
  have the 30 cases the guard needs (`enough`).
- The `triage` suite reads `labels.jsonl` next to the synthetic cases (`LOCI_HILLCLIMB_TRIAGE_SYNTHETIC=0` for real only).

### loci_health: `degraded`, and what it can see

`status` is `ok`, `degraded` or `unhealthy`. `unhealthy` still means a configured backend does not answer. `degraded` means
everything answers but something the server advertises is not working; `degraded_reasons` names it, and `warnings` lists
things worth knowing that do not change the status. A reachability probe cannot see these, so they are measured:

| Field | Source | Degrades when |
|---|---|---|
| `embed_health` | rolling record of embed calls in this process (15 min window) | 3 or more failures in a row (includes brownout-breaker skips) |
| `index_write_health` | rolling record of index writes (`investigation_store` reports these as `qdrant_stored=false`, `degraded_reason=rag_index_write_failed`) | the most recent write failed |
| `main_collection` | does the findings collection resolve, **as a collection or an alias** (60 s cache) | it resolves to neither |
| `gen_residency` | `/api/ps` on the generation endpoint | the pool's gen model is loaded with `size_vram` 0 (CPU) |
| `warnings` | D10 shadow errors swallowed since start; failures that recovered; gen model not loaded | never (warning only) |

Counters start empty, so a fresh process reports `ok` until something actually fails. If the assessment itself raises, the
status is not silently optimistic: a `warnings` entry says the assessment failed.

**Aliases.** On this deployment `loci_memory` is a Qdrant alias of `hermes_memory`, and `GET /collections` does not list aliases.
`memory_health` and `retrieval_selftest` now resolve aliases (`qdrant_ops.collection_names_with_aliases`) and report
`main_is_alias_of`; before this they reported the findings collection missing. Resolve `GET /aliases` before any restore,
create or delete.

**Data home.** `scripts/loci_groom.py`, the model pool, the lease ledger and hillclimb now use the server's own rule
(`legacy_env.memory_dir()`: `LOCI_MEMORY_DIR`, else `~/.loci/memory-sessions`, else the legacy `~/.hermes` one). The groom
script used to default to `~/.hermes/memory-sessions` and reported coverage 1.0 over zero findings.
