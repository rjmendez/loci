-- extract: provider_text
-- Text a provider model (or Cairn through the API) wrote. It feeds only the echo shingles
-- (provenance/provider_shingles.sha holds hashes); it never enters a row.
SELECT row_to_json(t)::text FROM (
  SELECT 'goal' AS src, id::text AS id, payload->>'text' AS text, NULL::text AS origin
    FROM exploration_nodes WHERE kind = 'goal'
  UNION ALL SELECT 'task.name', id::text, name, NULL FROM tasks
  UNION ALL SELECT 'task.description', id::text, description, NULL FROM tasks
  UNION ALL SELECT 'task.goal', id::text, goal, NULL FROM tasks
  UNION ALL SELECT 'exploration.description', id::text, description, NULL FROM explorations
  UNION ALL SELECT 'exploration.goal', id::text, goal, NULL FROM explorations
  UNION ALL SELECT 'activity.' || kind, id::text, concat_ws(E'\n', summary, detail), NULL
    FROM activity WHERE kind IN ('user', 'system')
  UNION ALL SELECT 'conversation_activity', id::text, concat_ws(E'\n', summary, detail), NULL
    FROM conversation_activities
  UNION ALL SELECT 'task_constraint', id::text, text, origin FROM task_constraints
  UNION ALL SELECT 'intercept_rule.message', id::text, message, NULL FROM intercept_rules
) t WHERE t.text IS NOT NULL AND t.text <> '';
