-- extract: activity_links
-- Every activity kind (activity.sql keeps tool steps only): the fact -> activity -> intent walk.
SELECT row_to_json(t)::text FROM (
  SELECT id, exploration_id, node_id, kind FROM activity ORDER BY id
) t;
