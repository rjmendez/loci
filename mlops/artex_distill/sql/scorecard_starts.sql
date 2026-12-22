-- extract: scorecard_starts
-- Every panel start (the line the backend logs when it begins listening) and the oldest server_logs row.
-- Before that row the log may have been pruned, so a start could be missing.
SELECT row_to_json(t)::text FROM (
  SELECT 'since' AS kind, extract(epoch FROM min(created_at))::float8 AS at FROM server_logs
  UNION ALL
  SELECT 'start', extract(epoch FROM created_at)::float8 FROM server_logs WHERE text LIKE 'ARTEX backend listening%'
  ORDER BY 1, 2
) t;
