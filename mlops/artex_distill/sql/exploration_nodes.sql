-- extract: exploration_nodes
-- goal_text is provider text. It is read only to parse the anchor marker deterministically; the
-- anchor enters a row only after the pinned tree confirms it (class tool).
SELECT row_to_json(t)::text FROM (
  SELECT id, exploration_id, kind, state, origin, owner,
         payload->>'provenance_activity_id' AS provenance_activity_id,
         CASE WHEN kind = 'goal' THEN payload->>'text' END AS goal_text,
         created_at
  FROM exploration_nodes ORDER BY id
) t;
