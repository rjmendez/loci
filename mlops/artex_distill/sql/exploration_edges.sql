-- extract: exploration_edges
SELECT row_to_json(t)::text FROM (
  SELECT src_id, dst_id, rel FROM exploration_edges ORDER BY src_id, dst_id, rel
) t;
