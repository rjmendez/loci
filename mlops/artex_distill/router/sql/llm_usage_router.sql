-- extract: llm_usage_router
-- One row per ARTEX LLM call, for the router dataset. model / profile_name are constant
-- (ARTEX_LLM_MODEL = medium-tier) and are not selected.
SELECT row_to_json(t)::text FROM (
  SELECT id, ts, task_id, exploration_id, worker, status, latency_ms, input_tokens, output_tokens,
         cache_read, cache_write
  FROM llm_usage ORDER BY id
) t;
