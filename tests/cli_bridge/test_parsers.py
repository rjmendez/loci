"""Parsers against real CLI captures (2026-12-20, codex-cli 0.179.0, Copilot CLI
1.0.129, Claude Code 2.1.353), each negative case with a positive twin built
from the same capture."""
import json
from pathlib import Path

import pytest

from cli_bridge.parsers import (
    CliOutputError,
    CliRunError,
    CliUnavailableError,
    Completion,
    parse_claude,
    parse_codex,
    parse_copilot,
)

FIX = Path(__file__).parent / "fixtures"


def _read(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


# ---------------------------------------------------------------- codex


def test_codex_real_capture_content_and_usage():
    assert parse_codex(_read("codex_exec.jsonl")) == Completion("PONG", 14729, 6)


def test_codex_truncated_before_turn_completed_raises():
    lines = _read("codex_exec.jsonl").splitlines()
    truncated = "\n".join(lines[:3])  # agent_message present, turn.completed missing
    with pytest.raises(CliOutputError, match="without turn.completed"):
        parse_codex(truncated)


def test_codex_partial_json_line_raises():
    text = _read("codex_exec.jsonl")
    with pytest.raises(CliOutputError, match="line 4 is not JSON"):
        parse_codex(text[: len(text) - 40])


def test_codex_turn_failed_login_is_unavailable():
    lines = _read("codex_exec.jsonl").splitlines()
    failed = json.dumps({"type": "turn.failed", "error": {"message": "Not logged in. Run codex login"}})
    with pytest.raises(CliUnavailableError, match="Not logged in"):
        parse_codex("\n".join(lines[:2] + [failed]))


def test_codex_turn_failed_other_error_is_run_error():
    lines = _read("codex_exec.jsonl").splitlines()
    failed = json.dumps({"type": "turn.failed", "error": {"message": "stream disconnected before completion"}})
    with pytest.raises(CliRunError, match="stream disconnected"):
        parse_codex("\n".join(lines[:2] + [failed]))


def test_codex_last_message_file_used_when_no_agent_message():
    lines = _read("codex_exec.jsonl").splitlines()
    without_item = "\n".join([lines[0], lines[1], lines[3]])
    assert parse_codex(without_item, "PONG from -o") == Completion("PONG from -o", 14729, 6)
    with pytest.raises(CliOutputError, match="without an agent_message"):
        parse_codex(without_item, None)


# ---------------------------------------------------------------- copilot


def _copilot_success_from_capture() -> str:
    """The real capture with its quota error swapped for the success events.

    Copilot was over quota at capture time, so no real success output exists.
    The two events below follow AssistantMessageData / AssistantUsageData in
    copilot-sdk/generated/session-events.d.ts of the installed 1.0.129.
    """
    out = []
    for line in _read("copilot_p.jsonl").splitlines():
        ev = json.loads(line)
        if ev["type"] == "session.error":
            out.append(json.dumps({"type": "assistant.usage", "data": {"model": "mai-code-2-flash", "inputTokens": 120, "outputTokens": 3}}))
            out.append(json.dumps({"type": "assistant.message", "data": {"messageId": "m1", "apiCallId": "c1", "content": "PONG"}}))
            continue
        out.append(line)
    return "\n".join(out)


def test_copilot_real_capture_quota_error_is_unavailable_with_cli_message():
    with pytest.raises(
        CliUnavailableError,
        match=r"^You have exceeded your monthly quota \(Request ID: 247ce3c0-103b-4b95-b569-1d7b4f719816\)$",
    ):
        parse_copilot(_read("copilot_p.jsonl"))


def test_copilot_success_twin_content_and_usage():
    assert parse_copilot(_copilot_success_from_capture()) == Completion("PONG", 120, 3)


def test_copilot_chunked_message_joined_by_api_call_id():
    base = _copilot_success_from_capture().splitlines()
    extra = [
        json.dumps({"type": "assistant.message", "data": {"messageId": "m0", "apiCallId": "c0", "content": "earlier turn"}}),
        json.dumps({"type": "assistant.message", "data": {"messageId": "m2", "apiCallId": "c1", "content": "-PONG2"}}),
    ]
    # insert the earlier-call message first, the second chunk of c1 after the first
    idx = next(i for i, l in enumerate(base) if '"messageId": "m1"' in l)
    lines = base[:idx] + [extra[0]] + base[idx : idx + 1] + [extra[1]] + base[idx + 1 :]
    assert parse_copilot("\n".join(lines)).content == "PONG-PONG2"


def test_copilot_truncated_before_result_raises():
    lines = _copilot_success_from_capture().splitlines()
    assert json.loads(lines[-1])["type"] == "result"
    with pytest.raises(CliOutputError, match="without a result event"):
        parse_copilot("\n".join(l for l in lines[:-1] if "assistant.message" not in l))


def test_copilot_result_without_message_raises():
    lines = [l for l in _copilot_success_from_capture().splitlines() if "assistant.message" not in l]
    with pytest.raises(CliOutputError, match=r"no assistant.message \(exitCode=1\)"):
        parse_copilot("\n".join(lines))


# ---------------------------------------------------------------- claude


def test_claude_real_capture_content_and_usage():
    # prompt = input 2 + cache_creation 10887 + cache_read 649
    assert parse_claude(_read("claude_p.json")) == Completion("PONG", 11538, 5)


def test_claude_truncated_json_raises():
    text = _read("claude_p.json")
    with pytest.raises(CliOutputError, match="output is not JSON"):
        parse_claude(text[: len(text) // 2])


def test_claude_is_error_login_is_unavailable():
    obj = json.loads(_read("claude_p.json"))
    obj.update(is_error=True, subtype="success", result="Not logged in · Please run /login")
    with pytest.raises(CliUnavailableError, match=r"^Not logged in · Please run /login$"):
        parse_claude(json.dumps(obj))


def test_claude_is_error_budget_is_run_error():
    obj = json.loads(_read("claude_p.json"))
    obj.update(is_error=True, subtype="error_max_budget_usd", result=None)
    with pytest.raises(CliRunError, match="^error_max_budget_usd$"):
        parse_claude(json.dumps(obj))


def test_claude_empty_output_raises():
    with pytest.raises(CliOutputError, match="empty output"):
        parse_claude("  \n")
