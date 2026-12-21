-- extract: scorecard_nodes
-- Goals, intents and confirmed facts for scorecard.py. Goal and intent text is read to classify the task
-- and to find repeat work; none of it is printed, kept in the history file or written to Loci.
SELECT row_to_json(t)::text FROM (
  SELECT id, exploration_id, kind, state, extract(epoch FROM created_at)::float8 AS created_epoch,
         extract(epoch FROM completed_at)::float8 AS completed_epoch,
         CASE kind WHEN 'goal' THEN payload->>'text' WHEN 'intent' THEN payload->>'summary' END AS title,
         CASE WHEN kind = 'fact' THEN payload->>'outcome' END AS outcome,
         CASE WHEN kind = 'fact' THEN payload->>'provenance' END AS provenance
  FROM exploration_nodes
  WHERE kind IN ('goal', 'intent') OR (kind = 'fact' AND state = 'confirmed')
  ORDER BY id
) t;
