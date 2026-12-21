-- extract: intercept_pending
-- tool_input is never selected (unknown author).
SELECT row_to_json(t)::text FROM (
  SELECT id, rule_id, task_id, agent_name, tool_name, status, decision_source, created_at
  FROM intercept_pending ORDER BY id
) t;
