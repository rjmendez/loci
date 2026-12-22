-- extract: tasks
-- No name / description / goal here: those are provider text (provider_text.sql).
SELECT row_to_json(t)::text FROM (
  SELECT id, exploration_id, status FROM tasks ORDER BY id
) t;
