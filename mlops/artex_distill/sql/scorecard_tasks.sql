-- extract: scorecard_tasks
-- One row per task for scorecard.py: when it ran and its call totals. Token totals come from llm_usage only:
-- activity.input_tokens is a running total within a session, so summing it overstates the cost.
-- k.goal, the text the operator wrote, is read only to classify the task; it is never printed or kept.
-- llm_usage.task_id and intercept_pending.task_id are text, tasks.id is bigint.
SELECT row_to_json(t)::text FROM (
  SELECT k.id, k.exploration_id, k.status, k.task_mode, k.coverage_enabled, k.goal,
         k.archived_at IS NOT NULL OR k.deleted_at IS NOT NULL AS removed,
         extract(epoch FROM k.created_at)::bigint AS created_epoch,
         extract(epoch FROM k.completed_at)::float8 AS completed_epoch,
         extract(epoch FROM least(a.first_at, u.first_at))::float8 AS first_epoch,
         extract(epoch FROM greatest(a.last_at, u.last_at))::float8 AS last_epoch,
         extract(epoch FROM now())::float8 AS now_epoch,
         coalesce(u.calls, 0) AS llm_calls, coalesce(u.failed, 0) AS llm_failed,
         coalesce(u.tokens, 0) AS tokens, coalesce(i.denied, 0) AS denied
  FROM tasks k
  LEFT JOIN (SELECT exploration_id, min(created_at) AS first_at, max(created_at) AS last_at
             FROM activity GROUP BY exploration_id) a ON a.exploration_id = k.exploration_id
  LEFT JOIN (SELECT task_id, min(ts) AS first_at, max(ts) AS last_at, count(*) AS calls,
                    count(*) FILTER (WHERE status <> 'ok') AS failed,
                    sum(coalesce(input_tokens, 0)::bigint + coalesce(output_tokens, 0)) AS tokens
             FROM llm_usage GROUP BY task_id) u ON u.task_id = k.id::text
  LEFT JOIN (SELECT task_id, count(*) FILTER (WHERE status = 'denied') AS denied
             FROM intercept_pending GROUP BY task_id) i ON i.task_id = k.id::text
  ORDER BY k.id
) t;
