-- extract: scorecard_tools
-- Tool results and errors per task and tool. For the two tools whose refusals are classified, the start of
-- the refusal text is a separate row; every other tool carries counts only.
SELECT row_to_json(t)::text FROM (
  SELECT exploration_id, tool, is_error,
         CASE WHEN is_error AND tool IN ('prove_goal', 'report_planning_wait') THEN left(detail, 900) END AS refusal,
         count(*) AS n
  FROM activity WHERE kind = 'tool_result'
  GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4
) t;
