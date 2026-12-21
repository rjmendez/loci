-- extract: recall_tasks
-- One row per task with its run statistics. settled = no activity for an hour, so a running task does
-- not produce a new summary on every pass.
SELECT row_to_json(t)::text FROM (
  SELECT k.id, k.exploration_id, k.name, k.status, extract(epoch FROM k.created_at)::bigint AS created_epoch,
         coalesce(a.last_at < now() - interval '1 hour', false) AS settled,
         coalesce(a.tool_calls, 0) AS tool_calls, coalesce(a.tool_errors, 0) AS tool_errors,
         coalesce(u.calls, 0) AS llm_calls, coalesce(u.failed, 0) AS llm_failed,
         coalesce(u.tokens_in, 0) AS tokens_in, coalesce(u.tokens_out, 0) AS tokens_out,
         coalesce(i.denied, 0) AS denied_calls
  FROM tasks k
  LEFT JOIN (SELECT exploration_id, max(created_at) AS last_at,
                    count(*) FILTER (WHERE kind = 'tool_result') AS tool_calls,
                    count(*) FILTER (WHERE kind = 'tool_result' AND is_error) AS tool_errors
             FROM activity GROUP BY exploration_id) a ON a.exploration_id = k.exploration_id
  LEFT JOIN (SELECT task_id, count(*) AS calls, count(*) FILTER (WHERE status <> 'ok') AS failed,
                    sum(input_tokens) AS tokens_in, sum(output_tokens) AS tokens_out
             FROM llm_usage GROUP BY task_id) u ON u.task_id::text = k.id::text
  LEFT JOIN (SELECT task_id, count(*) FILTER (WHERE status = 'denied') AS denied
             FROM intercept_pending GROUP BY task_id) i ON i.task_id::text = k.id::text
  ORDER BY k.id
) t;
