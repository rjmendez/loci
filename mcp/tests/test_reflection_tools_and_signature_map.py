"""The reflection loop's tool counts and its bounded signature-observation maps.

2026-12-17 audit of the live loop state: every stored finding said ``top_tools={}`` (the Claude Code parser looked
for an ``attachments[].toolName`` field the transcripts never carry; tool calls are ``tool_use`` blocks in
assistant messages), Copilot session events in the current dotted format (``tool.execution_start``) gave nothing at
all, and the Hermes tool-audit log's ``"tool": "Bash"`` came out as the tool ``":"``. Both observation maps sat at
exactly 500 entries, and the prune kept the top 500 by count, so a brand-new signature (count 1) was the first
thing dropped: once full, the loop could no longer learn a new pattern.

Event shapes below copy real transcripts (Claude Code 2.1, Copilot CLI session-state, Hermes tool-audit); the
content is neutral.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

import server  # noqa: E402


def _scan(kind, lines, name="s.jsonl"):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return server._process_reflection_item(kind, str(path), max_lines=500)


def _jsonl(*events):
    return [json.dumps(e) for e in events]


def _tool_use(name, n):
    return {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": {"x": n}}


ASSISTANT_TOOL_EVENTS = (
    {"type": "assistant", "message": {"role": "assistant", "content": [
        {"type": "text", "text": "Reading the file first."}, _tool_use("Read", 1)]}},
    {"type": "assistant", "message": {"role": "assistant", "content": [_tool_use("Bash", 2)]}},
    {"type": "assistant", "message": {"role": "assistant", "content": [_tool_use("Bash", 3)]}},
    {"type": "assistant", "message": {"role": "assistant", "content": [_tool_use("mcp__loci__investigation_search", 4)]}},
)

# Claude Code also writes the request it sent: "api-request-blob" replays earlier turns, tool_use blocks included.
REQUEST_REPLAY = {"type": "api-request-blob", "sessionId": "s", "hash": "h", "message": {"role": "assistant", "content": [
    _tool_use("Read", 1), _tool_use("Bash", 2), _tool_use("Bash", 3)]}}


class TestClaudeCodeToolCalls(unittest.TestCase):
    def test_tool_use_blocks_in_assistant_messages_are_counted_by_name(self):
        out = _scan("claude_code_event", _jsonl(*ASSISTANT_TOOL_EVENTS))
        self.assertEqual(out["tools"], {"Bash": 2, "Read": 1, "mcp__loci__investigation_search": 1})

    def test_a_request_replay_does_not_count_the_same_calls_again(self):
        out = _scan("claude_code_event", _jsonl(*ASSISTANT_TOOL_EVENTS, REQUEST_REPLAY))
        self.assertEqual(out["tools"], {"Bash": 2, "Read": 1, "mcp__loci__investigation_search": 1})
        self.assertEqual(out["events"].get("api-request-blob"), 1)

    def test_a_replay_alone_counts_no_tools(self):
        """Negative twin of the first test: the same blocks, only in a replay."""
        out = _scan("claude_code_event", _jsonl(REQUEST_REPLAY))
        self.assertEqual(out["tools"], {})


COPILOT_EVENTS = (
    {"type": "assistant.message", "data": {"messageId": "m1", "content": "", "toolRequests": [
        {"toolCallId": "c1", "name": "grep", "type": "function"}, {"toolCallId": "c2", "name": "view", "type": "function"}]}},
    {"type": "tool.execution_start", "data": {"toolCallId": "c1", "toolName": "grep", "arguments": {"pattern": "x"}}},
    {"type": "tool.execution_start", "data": {"toolCallId": "c2", "toolName": "view", "arguments": {"path": "a"}}},
    {"type": "tool.execution_complete", "data": {"toolCallId": "c1", "success": True, "result": {"content": "ok"}}},
    {"type": "tool.execution_complete", "data": {"toolCallId": "c2", "success": True, "result": {"content": "ok"}}},
    {"type": "tool.execution_start", "data": {"toolCallId": "c3", "toolName": "grep", "arguments": {"pattern": "y"}}},
    {"type": "tool.execution_complete", "data": {"toolCallId": "c3", "success": False,
                                                  "error": {"message": "Search paths do not exist: /no/such/dir", "code": "failure"}}},
)


class TestCopilotSessionEvents(unittest.TestCase):
    def test_tool_executions_are_counted_once_each(self):
        out = _scan("session_event", _jsonl(*COPILOT_EVENTS), name="events.jsonl")
        self.assertEqual(out["tools"], {"grep": 2, "view": 1})

    def test_a_failed_tool_execution_is_an_error_and_a_successful_one_is_not(self):
        out = _scan("session_event", _jsonl(*COPILOT_EVENTS), name="events.jsonl")
        self.assertEqual(out["errors"], {"copilot tool error: grep: search paths do not exist: /no/such/dir": 1})
        self.assertEqual(out["warnings"], {})

    def test_a_session_error_is_an_error(self):
        event = {"type": "session.error", "data": {"errorType": "rate_limit", "statusCode": 429,
                                                   "message": "You've hit your rate limit. Please wait."}}
        out = _scan("session_event", _jsonl(event), name="events.jsonl")
        self.assertEqual(out["errors"], {"copilot session error: rate_limit: you've hit your rate limit. please wait.": 1})

    def test_assistant_text_is_scanned_and_harness_system_messages_are_not(self):
        events = (
            {"type": "system.message", "data": {"role": "system", "content": "ERROR: never report failures as warnings"}},
            {"type": "system.notification", "data": {"kind": "x", "content": "Warning: background agent failed"}},
            {"type": "user.message", "data": {"content": "error: please fix the build", "transformedContent": "error"}},
            {"type": "assistant.message", "data": {"messageId": "m", "content": "The build failed: missing header foo.h"}},
        )
        out = _scan("session_event", _jsonl(*events), name="events.jsonl")
        self.assertEqual(out["errors"], {"the build failed: missing header foo.h": 1})
        self.assertEqual(out["warnings"], {})


HERMES_AUDIT = (
    {"ts": "2026-12-15T04:21:25+00:00", "session": "s1", "tool": "Bash", "decision": "ALLOW(terminal)",
     "input_preview": "{\"command\": \"grep -i error build.log\"}"},
    {"ts": "2026-12-15T04:21:26+00:00", "session": "s1", "tool": "Read", "decision": "ALLOW",
     "input_preview": "{\"file_path\": \"/x/failure_notes.md\"}"},
    {"ts": "2026-12-15T04:21:27+00:00", "session": "s1", "tool": "Bash", "decision": "WARN(dangerous:rm -r)",
     "input_preview": "{\"command\": \"rm -r build\"}"},
)


class TestHermesToolAudit(unittest.TestCase):
    def test_audit_records_count_the_tool_by_name(self):
        out = _scan("hermes_log", _jsonl(*HERMES_AUDIT), name="tool-audit.log")
        self.assertEqual(out["tools"], {"Bash": 2, "Read": 1})

    def test_an_allowed_call_is_not_a_finding_whatever_its_command_says(self):
        out = _scan("hermes_log", _jsonl(*HERMES_AUDIT[:2]), name="tool-audit.log")
        self.assertEqual((out["errors"], out["warnings"]), ({}, {}))

    def test_a_warned_call_is_a_warning_keyed_by_decision_and_tool(self):
        """Positive twin: same record shape, the guard warned."""
        out = _scan("hermes_log", _jsonl(*HERMES_AUDIT), name="tool-audit.log")
        self.assertEqual(out["warnings"], {"hermes tool-audit warn(dangerous:rm -r): bash": 1})
        self.assertEqual(out["errors"], {})

    def test_a_flag_signature_keeps_the_verdict_and_drops_per_call_detail(self):
        records = [dict(HERMES_AUDIT[0], tool="write", decision=f"INJECTION-SUSPICIOUS(credential sending) paths=['/x/{n}.md']")
                   for n in ("a", "b")]
        out = _scan("hermes_log", _jsonl(*records), name="tool-audit.log")
        self.assertEqual(out["warnings"], {"hermes tool-audit injection-suspicious(credential sending): write": 2})

    def test_a_nested_reason_is_kept_whole(self):
        record = dict(HERMES_AUDIT[0], decision="WARN(dangerous:rm -rf (recursive)) paths=['/x/a.md']")
        out = _scan("hermes_log", _jsonl(record), name="tool-audit.log")
        self.assertEqual(out["warnings"], {"hermes tool-audit warn(dangerous:rm -rf (recursive)): bash": 1})

    def test_a_json_error_line_in_another_hermes_log_is_still_an_error(self):
        line = {"level": "ERROR", "tool": "web_search", "message": "Traceback: ConnectionError: upstream refused"}
        out = _scan("hermes_log", _jsonl(line), name="errors.log")
        self.assertEqual(out["errors"], {
            '{"level": "error", "tool": "web_search", "message": "traceback: connectionerror: upstream refused"}': 1})
        self.assertEqual(out["tools"], {"web_search": 1})

    def test_a_plain_text_hermes_line_still_names_its_tool(self):
        out = _scan("hermes_log", ["2026-01-01 00:00:01,100 INFO agent: tool_name=web_search done"], name="agent.log")
        self.assertEqual(out["tools"], {"web_search": 1})


def _summary(errors):
    return {"status": "processed", "kind": "process_log", "path": "/tmp/p.log", "lines_scanned": 1,
            "bytes_scanned": 10, "sampling_mode": "full", "events": {}, "tools": {}, "errors": errors, "warnings": {}}


class TestSignatureMapKeepsNewPatterns(unittest.TestCase):
    LIMIT = 500

    def tick(self, observations, errors):
        state = server._reflection_default_state()
        state["investigation_id"] = "test-inv"
        state["stats"]["error_signature_observations"] = dict(observations)
        state["queue"] = [{"kind": "process_log", "path": "/tmp/p.log"}]
        stored = []
        patches = [
            patch.object(server, "_load_reflection_state", side_effect=lambda: state),
            patch.object(server, "_save_reflection_state", side_effect=lambda new: state.update(new)),
            patch.object(server, "_ensure_investigation_exists", side_effect=lambda *a, **k: None),
            patch.object(server, "_process_reflection_item", side_effect=[_summary(errors)]),
            patch.object(server, "investigation_store",
                         side_effect=lambda **k: stored.append(k) or json.dumps({"stored": True})),
            patch.dict(os.environ, {"LOCI_REFLECTION_STORE_LOW_SIGNAL": ""}),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        server.reflection_loop_tick(max_items=1, max_lines_per_file=100, store_item_findings=True)
        return state["stats"]["error_signature_observations"]

    def full_map(self):
        # Mostly saturated (3), two seen twice: "sig 200" is older than "sig 400". Least-seen is neither first
        # nor alphabetical.
        obs = {f"sig {i:03d}": 3 for i in range(self.LIMIT)}
        obs["sig 200"] = 2
        obs["sig 400"] = 2
        return obs

    def test_the_501st_new_pattern_is_kept_and_the_least_seen_oldest_is_evicted(self):
        before = self.full_map()
        after = self.tick(before, {"brand new failure": 1})
        self.assertEqual(len(after), self.LIMIT)
        self.assertEqual(after["brand new failure"], 1)
        self.assertEqual(set(before) - set(after), {"sig 200"})
        self.assertEqual(after["sig 400"], 2)

    def test_a_suppressed_resighting_refreshes_recency(self):
        # All tied at 3: the oldest goes, unless it was seen again in an earlier tick.
        before = {f"sig {i:03d}": 3 for i in range(self.LIMIT)}
        middle = self.tick(before, {"sig 000": 4})
        self.assertEqual(middle["sig 000"], 3)
        after = self.tick(middle, {"brand new failure": 1})
        self.assertEqual(len(after), self.LIMIT)
        self.assertEqual(after["brand new failure"], 1)
        self.assertEqual(set(before) - set(after), {"sig 001"})

    def test_without_a_resighting_the_oldest_goes(self):
        """Twin: same map, no earlier sighting of "sig 000"."""
        before = {f"sig {i:03d}": 3 for i in range(self.LIMIT)}
        middle = self.tick(before, {"sig 250": 4})
        after = self.tick(middle, {"brand new failure": 1})
        self.assertEqual(set(before) - set(after), {"sig 000"})

    def test_several_new_patterns_are_all_kept_within_the_bound(self):
        before = self.full_map()
        after = self.tick(before, {"new a": 1, "new b": 2, "new c": 5})
        self.assertEqual(len(after), self.LIMIT)
        self.assertEqual((after["new a"], after["new b"], after["new c"]), (1, 1, 1))
        # Two count-2 entries go first (oldest first), then the oldest count-3 entry.
        self.assertEqual(set(before) - set(after), {"sig 200", "sig 400", "sig 000"})

    def test_a_map_under_the_bound_evicts_nothing(self):
        """Positive twin: same new pattern, room to spare."""
        before = {f"sig {i:03d}": 3 for i in range(10)}
        after = self.tick(before, {"brand new failure": 1})
        self.assertEqual(len(after), 11)
        self.assertEqual(set(before) - set(after), set())
        self.assertEqual(after["brand new failure"], 1)


if __name__ == "__main__":
    unittest.main()
