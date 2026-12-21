-- extract: llm_usage
SELECT row_to_json(t)::text FROM (
  SELECT id, ts, task_id, worker, model, status FROM llm_usage ORDER BY id
) t;
