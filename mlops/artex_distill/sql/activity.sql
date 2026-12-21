-- extract: activity
-- Tool steps only. detail holds tool_use args / tool_result output. metadata->call_id is the exact
-- llm_usage id once ARTEX writes it (spec section 9.2); it is null today.
SELECT row_to_json(t)::text FROM (
  SELECT id, exploration_id, node_id, worker, kind, tool, tool_use_id, is_error, detail,
         metadata->>'call_id' AS call_id, created_at
  FROM activity WHERE kind IN ('tool_use', 'tool_result') ORDER BY id
) t;
