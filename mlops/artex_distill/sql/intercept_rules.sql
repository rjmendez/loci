-- extract: intercept_rules
-- message is provider text (provider_text.sql); pattern is not needed.
SELECT row_to_json(t)::text FROM (
  SELECT id, match_target, match_type, action, timeout_action FROM intercept_rules ORDER BY id
) t;
