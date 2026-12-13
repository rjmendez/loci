"""LOCI_MCP_TOOL_ALLOWLIST: main() serves only the named tools.

Runs the real main() and the real FastMCP instance; only the blocking serve call is replaced.
"""
import asyncio
import json
from unittest import mock

import pytest

import server
from mcp.server.fastmcp.exceptions import ToolError

ALLOW = "LOCI_MCP_TOOL_ALLOWLIST"


@pytest.fixture(autouse=True)
def _restore_tools(monkeypatch):
    """main() removes tools from the module-level server; give each test its own registry."""
    monkeypatch.setattr(server.mcp._tool_manager, "_tools", dict(server.mcp._tool_manager._tools))
    monkeypatch.setattr(server, "_tool_allowlist", None)
    monkeypatch.delenv("LOCI_MCP_TRANSPORT", raising=False)
    monkeypatch.delenv(ALLOW, raising=False)


def _serve():
    with mock.patch.object(server.mcp, "run") as run:
        server.main()
    return run


def _listed():
    return sorted(t.name for t in asyncio.run(server.mcp.list_tools()))


def test_only_the_named_tools_are_listed(monkeypatch):
    monkeypatch.setenv(ALLOW, " policy_adherence_report , memory_hints,,")
    run = _serve()
    run.assert_called_once_with(transport="stdio")
    assert _listed() == ["memory_hints", "policy_adherence_report"]


@pytest.mark.parametrize("value", [None, "", "   "])
def test_unset_or_blank_serves_everything(monkeypatch, value):
    before = _listed()
    if value is not None:
        monkeypatch.setenv(ALLOW, value)
    _serve()
    assert _listed() == before
    assert "policy_adherence_record" in before


def test_an_unlisted_tool_cannot_be_called_and_a_listed_one_can(monkeypatch):
    monkeypatch.setenv(ALLOW, "policy_adherence_report")
    monkeypatch.setattr(server, "_ADHERENCE_AVAILABLE", False)
    _serve()
    with pytest.raises(ToolError, match="Unknown tool: policy_adherence_record"):
        asyncio.run(server.mcp.call_tool("policy_adherence_record", {}))
    result = asyncio.run(server.mcp.call_tool("policy_adherence_report", {"policy_id": "p1"}))
    content = result[0] if isinstance(result, tuple) else result
    assert json.loads(content[0].text) == {"error": "adherence module unavailable"}


@pytest.mark.parametrize("value, message", [
    ("memory_hints,memroy_hint,zzz", "names unknown tools: memroy_hint, zzz$"),
    (" , ,", "is set but names no tool"),
])
def test_a_bad_value_refuses_to_start(monkeypatch, value, message):
    before = _listed()
    monkeypatch.setenv(ALLOW, value)
    with mock.patch.object(server.mcp, "run") as run:
        with pytest.raises(SystemExit, match=message):
            server.main()
    assert run.call_args_list == []
    assert _listed() == before


def test_http_transport_is_filtered_too(monkeypatch):
    monkeypatch.setenv(ALLOW, "memory_hints")
    monkeypatch.setenv("LOCI_MCP_TRANSPORT", "streamable-http")
    for name in ("LOCI_MCP_HOST", "LOCI_MCP_PORT", "LOCI_MCP_TOKEN", "LOCI_MCP_AGENT_TOKENS",
                 "LOCI_MCP_AGENT_TOKENS_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server.mcp.settings, "host", server.mcp.settings.host)
    monkeypatch.setattr(server.mcp.settings, "port", server.mcp.settings.port)
    with mock.patch("uvicorn.run") as urun:
        server.main()
    assert urun.call_count == 1
    assert _listed() == ["memory_hints"]


@pytest.mark.parametrize("value, served", [
    ("policy_adherence_report", False),
    ("memory_hints", True),
    (None, True),
])
def test_hints_resource_follows_the_memory_hints_entry(monkeypatch, value, served):
    monkeypatch.setattr(server, "_load_manifest", lambda investigation_id: {"id": investigation_id})
    monkeypatch.setattr(server, "_compute_hints", lambda investigation_id, limit, since_ts: {"hints": ["f1"]})
    if value is not None:
        monkeypatch.setenv(ALLOW, value)
    _serve()
    contents = asyncio.run(server.mcp.read_resource("memory://hints/inv1"))
    body = json.loads(list(contents)[0].content)
    expected = {"hints": ["f1"]} if served else {"error": "memory_hints is not in LOCI_MCP_TOOL_ALLOWLIST"}
    assert body == expected
