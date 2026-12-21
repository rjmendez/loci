-- extract: target_pins
SELECT row_to_json(t)::text FROM (
  SELECT id, task_id, host, port, status, intercept_id, decided_from FROM target_pins ORDER BY id
) t;
