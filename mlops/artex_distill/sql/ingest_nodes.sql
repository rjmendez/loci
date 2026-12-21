-- extract: ingest_nodes
-- Goals, facts and intents for the deterministic coverage ingest. goal_text / summary / detail /
-- evidence are provider text: the ingest matches them (goal prose against the registry question,
-- intent "serves goal #<id>", fact path:line and hex tokens) and copies none of them into a stamped
-- field. Only fact summaries reach a record, as its verdict.
SELECT row_to_json(t)::text FROM (
  SELECT id, exploration_id, kind, state, created_at,
         CASE WHEN kind = 'goal' THEN payload->>'text' END AS goal_text,
         CASE WHEN kind = 'fact' THEN payload->>'provenance_activity_id' END AS provenance_activity_id,
         CASE WHEN kind IN ('fact', 'intent') THEN payload->>'summary' END AS summary,
         CASE WHEN kind = 'fact' THEN payload->>'detail' END AS detail,
         CASE WHEN kind = 'fact' THEN payload->>'evidence' END AS evidence
  FROM exploration_nodes WHERE kind IN ('goal', 'fact', 'intent') ORDER BY id
) t;
