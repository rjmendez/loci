-- extract: recall_nodes
-- Every goal, confirmed or dismissed fact, finding and intent of every task, for the all-task recall ingest
-- (recall.py). Intents carry only the summary that names the goals they serve.
-- ending_*: how an inconclusive goal ended. ARTEX has no such goal yet, so the two payload keys are an assumption;
-- this is the only place that names them, and a key ARTEX does not write reads as null (recall.ending).
SELECT row_to_json(t)::text FROM (
  SELECT id, exploration_id, kind, state, extract(epoch FROM created_at)::bigint AS created_epoch,
         CASE WHEN kind = 'goal' THEN payload->>'text' WHEN kind = 'finding' THEN payload->>'name'
              ELSE payload->>'summary' END AS title,
         CASE WHEN kind = 'fact' THEN payload->>'detail' WHEN kind = 'finding' THEN payload->>'summary'
         END AS detail,
         CASE WHEN kind IN ('fact', 'finding') THEN payload->>'evidence' END AS evidence,
         CASE WHEN kind = 'fact' THEN payload->>'outcome' END AS outcome,
         CASE WHEN kind = 'fact' THEN payload->>'provenance' END AS provenance,
         CASE WHEN kind = 'finding' THEN payload->>'severity' END AS severity,
         CASE WHEN state = 'inconclusive' THEN payload->>'reason_class' END AS ending_reason,
         CASE WHEN state = 'inconclusive' THEN payload->>'precondition' END AS ending_needs,
         CASE WHEN state = 'inconclusive' THEN extract(epoch FROM completed_at)::bigint END AS ended_epoch
  FROM exploration_nodes
  WHERE kind IN ('goal', 'finding', 'intent') OR (kind = 'fact' AND state IN ('confirmed', 'dismissed'))
  ORDER BY id
) t;
