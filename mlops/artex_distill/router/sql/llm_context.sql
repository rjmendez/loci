-- extract: llm_context
-- Numeric size columns only: no model, no profile, no message bodies.
SELECT row_to_json(t)::text FROM (
  SELECT id, ts, task_id, worker, status, tool_count, message_count, system_static_bytes,
         system_dynamic_bytes, tools_bytes, messages_user_bytes, messages_assistant_bytes,
         messages_other_bytes, tool_result_bytes, last_message_bytes, input_tokens, output_tokens,
         cache_read, cache_write
  FROM llm_context ORDER BY id
) t;
