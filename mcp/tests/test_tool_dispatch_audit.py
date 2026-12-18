"""Every Loci tool run dispatched through MCP writes an audit receipt.

Before this, receipts existed only when an agent remembered to call audit_log by
hand after a tool run. The live global audit log held 82 entries across nine days
between 2026-10-04 and 2026-12-18, all hand-written or route-trace samples, so
investigation_pre_answer_check reported its audit lane empty and
investigation_store could not accept tool_verified for most claims.

These tests go through the real FastMCP dispatch (``mcp.call_tool``), write into a
temporary MEMORY_DIR, and read the receipt back with the same readers the server
uses (the global daily log, _receipt_known, build_validation_evidence).

Mutations run (each reverted after; see the PR body for the output):
  - post_call hook not passed to tool_offload.install -> every dispatch test FAILED
  - _receipt_known looks up audit/YYYYMMDD.jsonl again -> test_receipt_without_investigation_is_accepted FAILED
  - include_trace no longer forces the route trace -> test_include_trace_is_recorded_even_with_sampling_off FAILED
  - recent-global collector limits before filtering by investigation -> test_audit_lane_survives_other_investigations FAILED
  - redaction removed from summarize_args -> test_secret_named_arguments_are_redacted FAILED
"""
import asyncio
import json
import re
from datetime import datetime, timezone

import pytest

import caller_identity
import server
import tool_audit

QUERY = "auth failure during the nightly batch"
TEXT_1 = "auth failure on cluster alpha during the nightly batch window"
TEXT_3 = "billing export stalled"


def _hits():
    return [
        {"finding_id": "f-1", "id": "f-1", "investigation_id": "inv-1", "text": TEXT_1,
         "source": "scan", "authored_by": "agent-a", "score": 0.91},
        {"finding_id": "f-3", "id": "f-3", "investigation_id": "inv-2", "text": TEXT_3,
         "source": "billing job", "authored_by": "agent-b", "score": 0.5},
    ]


@pytest.fixture
def mem(tmp_path, monkeypatch):
    root = tmp_path / "memory-sessions"
    root.mkdir()
    monkeypatch.setattr(server, "MEMORY_DIR", root)
    monkeypatch.setattr(server, "_get_qdrant", lambda: (object(), "loci_memory"))
    monkeypatch.setattr(server, "_qdrant_search_collection", lambda *a, **k: [dict(h) for h in _hits()])
    monkeypatch.setattr(server, "observe", lambda *a, **k: None)
    monkeypatch.setattr(server, "_mnemo_remember", lambda *a, **k: False)
    monkeypatch.setenv("HERMES_AGENT_ID", "proc-agent")
    monkeypatch.delenv("LOCI_ROUTE_TRACE_AUDIT_RATE", raising=False)
    monkeypatch.delenv("LOCI_TOOL_AUDIT", raising=False)
    return root


def _global_entries(mem_root):
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    path = mem_root.parent / "audit" / f"{day}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _dispatch(name, args):
    return asyncio.run(server.mcp.call_tool(name, args))


def _dispatch_receipts(mem_root, tool):
    return [e for e in _global_entries(mem_root)
            if e.get("source") == tool_audit.SOURCE and e.get("tool") == tool]


def test_dispatched_tool_run_writes_a_receipt_with_query_and_source(mem):
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    [entry] = _dispatch_receipts(mem, "memory_route")
    assert re.fullmatch(r"rcpt-\d{8}-[0-9a-f]{12}", entry["receipt_id"])
    assert entry["receipt_id"][5:13] == datetime.now(timezone.utc).strftime("%Y%m%d")
    assert entry["source"] == "tool_dispatch"
    assert entry["query"] == QUERY
    assert entry["caller"] == "proc-agent"
    assert entry["caller_bound"] is False
    assert entry["status"] == "ok"
    assert entry["investigation_id"] is None
    # FastMCP hands the tool every parameter, defaults included
    assert json.loads(entry["inputs"]) == {"query": QUERY, "agent_id": None, "top_k": 3, "deduplicate": True,
                                           "include_trace": False, "drive_state": None}
    assert entry["evidence_provenance_tier"] == "tool_verified"


def test_transport_bound_caller_is_recorded(mem):
    with caller_identity.bound("agent-x"):
        _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    [entry] = _dispatch_receipts(mem, "memory_route")
    assert entry["caller"] == "agent-x"
    assert entry["caller_bound"] is True


def test_direct_python_call_is_not_a_dispatch(mem):
    # twin of the dispatch test on the same fixture: only MCP-dispatched runs are receipted
    server.memory_route(query=QUERY, top_k=3)
    assert _dispatch_receipts(mem, "memory_route") == []


def test_audit_log_is_not_receipted_twice(mem):
    _dispatch("audit_log", {"tool_name": "nmap", "inputs_json": "{}", "output": "22/tcp open"})
    entries = _global_entries(mem)
    assert [(e["tool"], e.get("source")) for e in entries] == [("nmap", None)]


def test_error_result_is_reported_as_error(mem, monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(server, "_qdrant_search_collection", _boom)
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    [entry] = _dispatch_receipts(mem, "memory_route")
    assert entry["status"] == "error"
    assert entry["error"] == "memory_route requires Qdrant: qdrant down"


def test_failed_audit_write_never_fails_the_tool(mem, monkeypatch):
    calls = []

    def _refuse(path, entry):
        calls.append(path.name)
        raise OSError("disk full")

    monkeypatch.setattr(tool_audit, "_append", _refuse)
    result = _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    text = result[0][0].text if isinstance(result, tuple) else result[0].text
    assert [r["finding_id"] for r in json.loads(text)["routed"]] == ["f-1", "f-3"]
    assert calls == [datetime.now(timezone.utc).strftime("%Y-%m-%d") + ".jsonl"]


def test_tool_audit_can_be_switched_off(mem, monkeypatch):
    monkeypatch.setenv("LOCI_TOOL_AUDIT", "0")
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    assert _dispatch_receipts(mem, "memory_route") == []


def test_secret_named_arguments_are_redacted():
    out = json.loads(tool_audit.summarize_args({"api_key": "sk-live-123", "token": "t0k",
                                                "password": "hunter2", "query": "x"}))
    assert out == {"api_key": "<redacted>", "token": "<redacted>", "password": "<redacted>", "query": "x"}


def test_long_arguments_are_truncated_not_dropped():
    out = json.loads(tool_audit.summarize_args({"output": "a" * 5000, "top_k": 3}))
    assert out == {"output": "a" * tool_audit.MAX_ARG_CHARS + f"...<+{5000 - tool_audit.MAX_ARG_CHARS} chars>",
                   "top_k": 3}


# ---- receipts reach the readers -------------------------------------------------

@pytest.fixture
def inv(mem):
    server.investigation_start(investigation_id="inv-a", title="audit lane")
    return "inv-a"


def test_receipt_for_an_investigation_is_accepted_as_tool_verified(mem, inv):
    _dispatch("memory_route", {"query": QUERY, "top_k": 3, "agent_id": None})
    _dispatch("investigation_search", {"investigation_id": inv, "query": "auth"})
    [entry] = _dispatch_receipts(mem, "investigation_search")
    assert entry["investigation_id"] == inv
    scoped = [json.loads(l) for l in (mem / inv / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["receipt_id"] for e in scoped if e.get("tool") == "investigation_search"] == [entry["receipt_id"]]
    assert server._resolve_write_provenance(inv, "tool_verified", None,
                                            {"receipt_ids": [entry["receipt_id"]]}) == ("tool_verified", None)


def test_tool_verified_without_a_recorded_receipt_is_refused(mem, inv):
    # twin: same fixture, a receipt id nothing wrote
    tier, err = server._resolve_write_provenance(inv, "tool_verified", None,
                                                 {"receipt_ids": ["rcpt-20261218-000000000000"]})
    assert tier is None
    assert json.loads(err)["error"] == \
        "receipt_ids name no recorded audit receipt: ['rcpt-20261218-000000000000']"


def test_receipt_without_investigation_is_accepted(mem, inv):
    # Global-only receipts live in audit/YYYY-MM-DD.jsonl; the reader looked in audit/YYYYMMDD.jsonl.
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    [entry] = _dispatch_receipts(mem, "memory_route")
    assert not (mem / inv / "audit.jsonl").exists() or entry["receipt_id"] not in \
        (mem / inv / "audit.jsonl").read_text(encoding="utf-8")
    assert server._resolve_write_provenance(inv, "tool_verified", None,
                                            {"receipt_ids": [entry["receipt_id"]]}) == ("tool_verified", None)


def test_hand_written_global_receipt_is_accepted(mem, inv):
    out = json.loads(server.audit_log(tool_name="nmap", inputs_json="{}", output="22/tcp open"))
    assert server._resolve_write_provenance(inv, "tool_verified", None,
                                            {"receipt_ids": [out["receipt_id"]]}) == ("tool_verified", None)


def test_pre_answer_audit_lane_is_usable_after_a_dispatched_run(mem, inv):
    _, before = server.build_validation_evidence(inv, "low")
    assert (before["audit"]["status"], before["audit"]["reason"]) == ("empty", "no_audit_entries")
    _dispatch("investigation_search", {"investigation_id": inv, "query": "auth"})
    _, after = server.build_validation_evidence(inv, "low")
    assert (after["audit"]["status"], after["audit"]["usable"]) == ("fresh", True)
    assert after["audit"]["scoped_receipts"] == 1
    assert after["audit"]["global_receipts"] == 1


def test_audit_lane_survives_other_investigations(mem, inv):
    # One receipt for inv-a, then 200 newer receipts for other investigations: the
    # collector must filter before it applies its window, or inv-a's lane reads empty.
    _dispatch("investigation_search", {"investigation_id": inv, "query": "auth"})
    (mem / inv / "audit.jsonl").unlink()
    for i in range(200):
        server.audit_log(tool_name="nmap", inputs_json="{}", output=f"host {i}", investigation_id=f"other-{i}")
    _, meta = server.build_validation_evidence(inv, "low")
    assert (meta["audit"]["status"], meta["audit"]["global_receipts"]) == ("fresh", 1)


# ---- memory_route traces ----------------------------------------------------------

def _route_traces(mem_root):
    return [e for e in _global_entries(mem_root) if e.get("source") == server.ROUTE_TRACE_AUDIT_SOURCE]


def test_route_trace_sampling_is_on_by_default(mem):
    server.memory_route(query=QUERY, top_k=3)
    [entry] = _route_traces(mem)
    output = json.loads(entry["output"])
    assert output["query"] == QUERY
    assert json.loads(entry["inputs"])["sample_rate"] == 1.0
    assert re.fullmatch(r"rcpt-\d{8}-[0-9a-f]{12}", entry["receipt_id"])


def test_include_trace_is_recorded_even_with_sampling_off(mem, monkeypatch):
    monkeypatch.setenv("LOCI_ROUTE_TRACE_AUDIT_RATE", "0")
    server.memory_route(query=QUERY, top_k=3, include_trace=True)
    [entry] = _route_traces(mem)
    assert json.loads(entry["inputs"])["include_trace"] is True
    assert json.loads(entry["output"])["query"] == QUERY


def test_sampling_off_without_include_trace_writes_no_trace(mem, monkeypatch):
    # twin of the include_trace test on the same fixture
    monkeypatch.setenv("LOCI_ROUTE_TRACE_AUDIT_RATE", "0")
    server.memory_route(query=QUERY, top_k=3)
    assert _route_traces(mem) == []


def test_counterfactual_replay_reads_traces_past_dispatch_receipts(mem):
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    for i in range(150):
        server.audit_log(tool_name="nmap", inputs_json="{}", output=f"host {i}")
    out = json.loads(server.memory_route_counterfactual_simulate(limit=5))
    assert out["simulated"] == 1
    assert out["skipped_missing_trace"] == 0
    assert out["results"][0]["query"] == QUERY
