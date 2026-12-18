"""Every Loci tool run dispatched through MCP writes an audit receipt -- a log, not evidence.

Before this, receipts existed only when an agent remembered to call audit_log by
hand after a tool run. The live global audit log held 82 entries across nine days
between 2026-10-04 and 2026-12-18, all hand-written or route-trace samples, so
investigation_pre_answer_check reported its audit lane empty and
investigation_store could not accept tool_verified for most claims.

A dispatch receipt records what ran. It is evidence only for a tool that observes
something outside Loci's memory (tool_audit.EVIDENCE_TOOLS) and only when the run
succeeded: a receipt for investigation_store must never support the claim it stored.

These tests go through the real FastMCP dispatch (``mcp.call_tool``), write into a
temporary MEMORY_DIR, drain the background writer, and read receipts back with
the readers the server uses (the daily log, _receipt_known,
build_validation_evidence, investigation_pre_answer_check).

Mutations run (each reverted after; the PR body lists the output):
  - post_call hook not passed to tool_offload.install -> every dispatch test FAILED
  - _receipt_known looks up audit/YYYYMMDD.jsonl again -> global receipt tests FAILED
  - include_trace no longer forces the route trace -> test_include_trace_is_recorded_even_with_sampling_off FAILED
  - recent-global collector limits before filtering by investigation -> test_audit_lane_survives_other_investigations FAILED
  - is_evidence_receipt admits every entry -> self-support / store-receipt / error-receipt tests FAILED
  - global entries not deduplicated against scoped -> test_hand_receipt_is_counted_once FAILED
  - redaction at depth / value scrub removed -> redaction tests FAILED
  - writer runs inline instead of on the queue -> test_tool_call_does_not_wait_on_the_audit_lock FAILED
"""
import asyncio
import gc
import json
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

import caller_identity
import server
import tool_audit

QUERY = "auth failure during the nightly batch"
TEXT_1 = "auth failure on cluster alpha during the nightly batch window"
TEXT_3 = "billing export stalled"
CLAIM = "the backup job on host-q runs at 03:00 nightly"
TODAY = datetime.now(timezone.utc).strftime("%Y-%m-%d")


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
    monkeypatch.setattr(server, "_should_run_pre_answer_entailment_check", lambda *a, **k: False)
    monkeypatch.setenv("HERMES_AGENT_ID", "proc-agent")
    monkeypatch.delenv("LOCI_ROUTE_TRACE_AUDIT_RATE", raising=False)
    monkeypatch.delenv("LOCI_TOOL_AUDIT", raising=False)
    yield root
    assert tool_audit.flush(10.0)


def _read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _global_entries(mem_root):
    return _read(mem_root.parent / "audit" / f"{TODAY}.jsonl")


def _dispatch(name, args):
    result = asyncio.run(server.mcp.call_tool(name, args))
    assert tool_audit.flush(10.0)
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


def _dispatch_receipts(mem_root, tool):
    return [e for e in _global_entries(mem_root)
            if e.get("source") == tool_audit.SOURCE and e.get("tool") == tool]


def test_dispatched_tool_run_writes_a_receipt_with_query_and_source(mem):
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    [entry] = _dispatch_receipts(mem, "memory_route")
    assert re.fullmatch(r"rcpt-\d{8}-[0-9a-f]{12}", entry["receipt_id"])
    assert entry["receipt_id"][5:13] == TODAY.replace("-", "")
    assert entry["source"] == "tool_dispatch"
    assert entry["query"] == QUERY
    assert entry["caller"] == "proc-agent"
    assert entry["caller_bound"] is False
    assert entry["status"] == "ok"
    assert entry["investigation_id"] is None
    # FastMCP hands the tool every parameter, defaults included
    assert json.loads(entry["inputs"]) == {"query": QUERY, "agent_id": None, "top_k": 3, "deduplicate": True,
                                           "include_trace": False, "drive_state": None}
    assert len(entry["output"]) == tool_audit.MAX_OUTPUT_PREVIEW_CHARS + len(
        f"...<+{entry['output_chars'] - tool_audit.MAX_OUTPUT_PREVIEW_CHARS} chars>")


def test_transport_bound_caller_is_recorded(mem):
    with caller_identity.bound("agent-x"):
        _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    [entry] = _dispatch_receipts(mem, "memory_route")
    assert entry["caller"] == "agent-x"
    assert entry["caller_bound"] is True


def test_direct_python_call_is_not_a_dispatch(mem):
    # twin of the dispatch test on the same fixture: only MCP-dispatched runs are receipted
    server.memory_route(query=QUERY, top_k=3)
    assert tool_audit.flush(10.0)
    assert _dispatch_receipts(mem, "memory_route") == []


def test_audit_log_is_not_receipted_twice(mem):
    _dispatch("audit_log", {"tool_name": "nmap", "inputs_json": "{}", "output": "22/tcp open"})
    assert [(e["tool"], e.get("source")) for e in _global_entries(mem)] == [("nmap", "audit_log")]


def test_error_result_is_reported_as_error(mem, monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(server, "_qdrant_search_collection", _boom)
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    [entry] = _dispatch_receipts(mem, "memory_route")
    assert entry["status"] == "error"
    assert entry["error"] == "memory_route requires Qdrant: qdrant down"


def test_tool_audit_can_be_switched_off(mem, monkeypatch):
    monkeypatch.setenv("LOCI_TOOL_AUDIT", "0")
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    assert _dispatch_receipts(mem, "memory_route") == []


def test_read_tools_keep_no_output_preview(mem, inv):
    _dispatch("investigation_search", {"investigation_id": inv, "query": "auth"})
    [entry] = _dispatch_receipts(mem, "investigation_search")
    assert entry["output"] == ""
    assert entry["output_chars"] > 0
    assert re.fullmatch(r"[0-9a-f]{64}", entry["output_sha256"])


# ---- non-blocking writer ----------------------------------------------------------

def test_tool_call_does_not_wait_on_the_audit_lock(mem, monkeypatch):
    release = threading.Event()
    written = []

    def _held(path, entry):
        release.wait(10.0)       # the audit lock is held by someone else
        written.append((path.name, entry["tool"]))

    monkeypatch.setattr(tool_audit, "_append", _held)
    out = _dispatch_no_flush("memory_route", {"query": QUERY, "top_k": 3})
    assert [r["finding_id"] for r in out["routed"]] == ["f-1", "f-3"]
    assert written == []         # the tool returned while the write was still blocked
    release.set()
    assert tool_audit.flush(10.0)
    assert written == [(f"{TODAY}.jsonl", "memory_route")]


def _dispatch_no_flush(name, args):
    result = asyncio.run(server.mcp.call_tool(name, args))
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


def test_failed_global_write_still_writes_the_investigation_log(mem, inv, monkeypatch):
    calls = []
    real = tool_audit._append

    def _global_down(path, entry):
        calls.append(path.name)
        if path.name == f"{TODAY}.jsonl":
            raise OSError("disk full")
        real(path, entry)

    monkeypatch.setattr(tool_audit, "_append", _global_down)
    _dispatch("investigation_search", {"investigation_id": inv, "query": "auth"})
    assert calls == [f"{TODAY}.jsonl", "audit.jsonl"]
    assert [e["tool"] for e in _read(mem / inv / "audit.jsonl")] == ["investigation_search"]


def test_full_queue_drops_the_oldest_and_counts_it(tmp_path, monkeypatch):
    writer = tool_audit._Writer(maxlen=2)
    started, gate = threading.Event(), threading.Event()
    seen = []

    def _write(entry, audit_dir, scoped_path):
        started.set()
        gate.wait(10.0)
        seen.append(entry["n"])
        return True, False

    monkeypatch.setattr(tool_audit, "write_entry", _write)
    writer.submit(({"n": 0}, tmp_path, None))
    assert started.wait(10.0)          # n=0 is in the writer; the queue is empty
    for n in range(1, 5):              # queue holds 2: 3 drops 1, 4 drops 2
        writer.submit(({"n": n}, tmp_path, None))
    gate.set()
    assert writer.flush(10.0)
    assert seen == [0, 3, 4]
    assert {k: writer.stats()[k] for k in ("queued", "written", "dropped", "pending")} == \
        {"queued": 5, "written": 3, "dropped": 2, "pending": 0}


def test_loci_health_reports_the_audit_writer(mem, monkeypatch):
    import backends
    monkeypatch.setattr(backends, "_alive", lambda *a, **k: True)
    monkeypatch.setattr(backends, "_http_probe", lambda *a, **k: (True, {}))
    monkeypatch.setattr(server, "_ladybug_health_state", lambda: "available")
    before = tool_audit.stats()["written"]
    _dispatch("memory_route", {"query": QUERY, "top_k": 3})
    out = json.loads(server.loci_health())
    assert tool_audit.flush(10.0)
    assert set(out["audit_writer"]) == {"queued", "written", "write_failed", "dropped", "pending",
                                        "capacity", "enabled"}
    assert out["audit_writer"]["written"] >= before + 1
    assert out["audit_writer"]["capacity"] == tool_audit.QUEUE_MAX


# ---- redaction ----------------------------------------------------------------------

def test_secret_named_arguments_are_redacted():
    out = json.loads(tool_audit.summarize_args({"api_key": "sk-live-123", "token": "t0k",
                                                "password": "hunter2", "query": "x"}))
    assert out == {"api_key": "<redacted>", "token": "<redacted>", "password": "<redacted>", "query": "x"}


def test_secret_named_keys_are_redacted_at_every_depth():
    out = json.loads(tool_audit.summarize_args({"metadata": {"a": {"b": {"api_key": "plain", "n": 1}}}}))
    assert out == {"metadata": {"a": json.dumps({"b": {"api_key": "<redacted>", "n": 1}})}}


@pytest.mark.parametrize("secret,expected", [
    ("sk-abcdefghijklmnop", "<redacted>"),
    ("AKIAABCDEFGHIJKLMNOP", "<redacted>"),
    ("Bearer abc.def-ghi", "<redacted>"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2lnbmF0dXJl", "<redacted>"),
    ("-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----", "<redacted>"),
    ("OPENAI_API_KEY=abc123", "OPENAI_API_KEY=<redacted>"),
    ("GH_TOKEN: xyz", "GH_TOKEN=<redacted>"),
])
def test_secret_shaped_values_are_scrubbed_from_args_query_and_output(secret, expected):
    assert json.loads(tool_audit.summarize_args({"note": f"see {secret} here"})) == {"note": f"see {expected} here"}
    assert tool_audit.query_text({"query": f"see {secret} here"}) == f"see {expected} here"
    entry = tool_audit.build_entry("memory_health", {}, f"see {secret} here", None, 1.0, lambda t: {})
    assert entry["output"] == f"see {expected} here"
    assert entry["output_chars"] == len(f"see {secret} here")


def test_plain_values_are_not_scrubbed():
    # twin of the scrub tests: ordinary text passes through unchanged
    text = "skip the AKIA prefix talk; bearer of news; sk-1 is short"
    assert tool_audit.scrub(text) == text


def test_query_is_bounded_and_claims_count_as_query():
    assert tool_audit.query_text({"claims": ["a b", "c"]}) == "a b | c"
    long = "q" * 1000
    assert tool_audit.query_text({"query": long}) == "q" * 300 + "...<+700 chars>"


def test_long_arguments_are_truncated_not_dropped():
    out = json.loads(tool_audit.summarize_args({"output": "a" * 5000, "top_k": 3}))
    assert out == {"output": "a" * tool_audit.MAX_ARG_CHARS + f"...<+{5000 - tool_audit.MAX_ARG_CHARS} chars>",
                   "top_k": 3}


def test_provenance_fields_cannot_overwrite_receipt_fields():
    entry = tool_audit.build_entry("memory_health", {}, "{}", None, 1.0,
                                   lambda t: {"tool": "forged", "source": "forged", "evidence_provenance_tier": "x"})
    assert (entry["tool"], entry["source"], entry["evidence_provenance_tier"]) == ("memory_health", "tool_dispatch", "x")


# ---- receipts reach the readers -------------------------------------------------

@pytest.fixture
def inv(mem):
    server.investigation_start(investigation_id="inv-a", title="audit lane")
    return "inv-a"


def _write_receipt(mem_root, tool, output, investigation_id=None):
    entry = tool_audit.build_entry(tool, {"investigation_id": investigation_id} if investigation_id else {},
                                   output, None, 1.0, server.audit_provenance_fields)
    scoped = server._tool_audit_inv_path(investigation_id) if investigation_id else None
    tool_audit.write_entry(entry, mem_root.parent / "audit", scoped)
    return entry


def test_internal_tool_receipt_is_refused_as_tool_verified(mem, inv):
    _dispatch("investigation_search", {"investigation_id": inv, "query": "auth"})
    [entry] = _dispatch_receipts(mem, "investigation_search")
    tier, err = server._resolve_write_provenance(inv, "tool_verified", None, {"receipt_ids": [entry["receipt_id"]]})
    assert tier is None
    assert json.loads(err)["error"] == f"receipt_ids name no recorded audit receipt: ['{entry['receipt_id']}']"


def test_external_observation_receipt_is_accepted_as_tool_verified(mem, inv):
    # twin: same reader, a receipt for a tool that observes outside Loci's memory
    entry = _write_receipt(mem, "memory_health", '{"status": "ok"}')
    assert server._resolve_write_provenance(inv, "tool_verified", None,
                                            {"receipt_ids": [entry["receipt_id"]]}) == ("tool_verified", None)


def test_error_receipt_is_refused_as_tool_verified(mem, inv):
    entry = _write_receipt(mem, "memory_health", '{"error": "qdrant down"}')
    assert entry["status"] == "error"
    tier, _ = server._resolve_write_provenance(inv, "tool_verified", None, {"receipt_ids": [entry["receipt_id"]]})
    assert tier is None


def test_tool_verified_without_a_recorded_receipt_is_refused(mem, inv):
    tier, err = server._resolve_write_provenance(inv, "tool_verified", None,
                                                 {"receipt_ids": ["rcpt-20261218-000000000000"]})
    assert tier is None
    assert json.loads(err)["error"] == \
        "receipt_ids name no recorded audit receipt: ['rcpt-20261218-000000000000']"


def test_hand_written_global_receipt_is_accepted(mem, inv):
    # Global-only receipts live in audit/YYYY-MM-DD.jsonl; the reader looked in audit/YYYYMMDD.jsonl.
    out = json.loads(server.audit_log(tool_name="nmap", inputs_json="{}", output="22/tcp open"))
    assert server._resolve_write_provenance(inv, "tool_verified", None,
                                            {"receipt_ids": [out["receipt_id"]]}) == ("tool_verified", None)


def _check(inv, claim):
    out = _dispatch("investigation_pre_answer_check",
                    {"investigation_id": inv, "claims": [claim], "min_confidence": "high", "record": False})
    return out["claim_results"][0], out


def test_stored_claim_does_not_support_itself(mem, inv):
    _dispatch("investigation_store", {"investigation_id": inv, "finding_type": "inferred", "text": CLAIM,
                                      "source": "guess", "confidence": "low"})
    first, meta = _check(inv, CLAIM)
    assert (first["supported"], first["support_refs"]) == (False, [])
    second, _ = _check(inv, CLAIM)   # the first check's own receipt is not evidence either
    assert (second["supported"], second["support_refs"], second["contradiction_refs"]) == (False, [], [])


def test_hand_receipt_still_supports_the_claim(mem, inv):
    # positive twin on the same fixture: an observation recorded by hand is evidence
    _dispatch("investigation_store", {"investigation_id": inv, "finding_type": "inferred", "text": CLAIM,
                                      "source": "guess", "confidence": "low"})
    rid = _dispatch("audit_log", {"tool_name": "crontab-l", "inputs_json": "{}", "output": CLAIM,
                                  "investigation_id": inv})["receipt_id"]
    result, _ = _check(inv, CLAIM)
    assert result["supported"] is True
    assert {r["origin"] for r in result["support_refs"]} == {"audit_jsonl"}
    assert {r["source"] for r in result["support_refs"]} == {"crontab-l"}
    assert rid.startswith("rcpt-")


def test_pre_answer_audit_lane_ignores_dispatch_receipts(mem, inv):
    _dispatch("investigation_search", {"investigation_id": inv, "query": "auth"})
    _, meta = server.build_validation_evidence(inv, "low")
    assert (meta["audit"]["status"], meta["audit"]["reason"]) == ("empty", "no_audit_entries")


def test_pre_answer_audit_lane_is_fresh_after_a_hand_receipt(mem, inv):
    # twin of the dispatch-only case
    server.audit_log(tool_name="nmap", inputs_json="{}", output="22/tcp open", investigation_id=inv)
    _, meta = server.build_validation_evidence(inv, "low")
    assert (meta["audit"]["status"], meta["audit"]["usable"]) == ("fresh", True)


def test_hand_receipt_is_counted_once(mem, inv):
    server.audit_log(tool_name="nmap", inputs_json="{}", output="22/tcp open", investigation_id=inv)
    evidence, meta = server.build_validation_evidence(inv, "low")
    assert (meta["audit"]["scoped_receipts"], meta["audit"]["global_receipts"]) == (1, 0)
    assert [e["origin"] for e in evidence if e["record_type"] == "audit"] == ["audit_jsonl"]


def test_stale_lane_is_still_detected_with_fresh_dispatch_receipts(mem, inv):
    old = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    (mem / inv / "audit.jsonl").write_text(
        json.dumps({"ts": old, "receipt_id": "rcpt-20261118-aaaaaaaaaaaa", "tool": "nmap",
                    "investigation_id": inv, "output": "22/tcp open"}) + "\n", encoding="utf-8")
    _dispatch("investigation_store", {"investigation_id": inv, "finding_type": "inferred", "text": CLAIM,
                                      "source": "guess", "confidence": "low"})
    _, meta = server.build_validation_evidence(inv, "low")
    assert (meta["audit"]["status"], meta["audit"]["reason"]) == ("stale", "audit_older_than_investigation")


def test_audit_lane_survives_other_investigations(mem, inv):
    # One hand receipt for inv-a (global only), then 200 newer receipts for other
    # investigations: the collector must filter before its window.
    server.audit_log(tool_name="nmap", inputs_json="{}", output="host a",
                     investigation_id=inv)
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


# ---- review fixes (#567): only allowlisted sources are evidence -----------------------------------------------------

def test_route_trace_is_refused_as_tool_verified(mem, inv):
    """memory_route's trace sample is Loci's own routing decision (deterministic_derived), not an observation."""
    server.memory_route(query=QUERY, top_k=3)
    [entry] = _route_traces(mem)
    tier, err = server._resolve_write_provenance(inv, "tool_verified", None, {"receipt_ids": [entry["receipt_id"]]})
    assert tier is None
    assert json.loads(err)["error"] == f"receipt_ids name no recorded audit receipt: ['{entry['receipt_id']}']"


def test_hand_audit_log_receipt_is_the_accepted_twin_of_a_route_trace(mem, inv):
    """Same fixture, same reader: the hand audit_log row (now tagged source=audit_log) is accepted."""
    server.memory_route(query=QUERY, top_k=3)
    out = json.loads(server.audit_log(tool_name="nmap", inputs_json="{}", output="22/tcp open"))
    [hand] = [e for e in _global_entries(mem) if e["receipt_id"] == out["receipt_id"]]
    assert hand["source"] == "audit_log"
    assert server._resolve_write_provenance(inv, "tool_verified", None,
                                            {"receipt_ids": [out["receipt_id"]]}) == ("tool_verified", None)


@pytest.mark.parametrize("entry,expected", [
    ({"receipt_id": "r", "tool": "nmap", "source": "audit_log"}, True),
    ({"receipt_id": "r", "tool": "nmap"}, True),                                   # legacy hand row, no source
    ({"receipt_id": "r", "tool": "memory_health", "source": "tool_dispatch", "status": "ok"}, True),
    ({"receipt_id": "r", "tool": "memory_route", "source": "route_trace_sampler"}, False),
    ({"receipt_id": "r", "tool": "nmap", "source": "some_other_writer"}, False),
    ({"receipt_id": "r", "tool": "memory_route", "source": "tool_dispatch", "status": "ok"}, False),
    ("not a dict", False),
])
def test_is_evidence_receipt_allowlists_sources(entry, expected):
    assert tool_audit.is_evidence_receipt(entry) is expected


# ---- review fixes (#567): more secret shapes, no over-redaction --------------------------------------------------

@pytest.mark.parametrize("secret,expected", [
    ('{"api_key": "abcd1234efgh5678"}', '{"api_key": "<redacted>"}'),
    ('{"token":"abcd1234efgh5678"}', '{"token":"<redacted>"}'),
    ("{'client_secret': 'abcd1234efgh5678'}", "{'client_secret': '<redacted>'}"),
    ('{"db_password": 12345678}', '{"db_password": "<redacted>"}'),
    ("hf_AbCdEfGhIjKlMnOpQrStUvWxYz01234567", "<redacted>"),
    ("xoxb-123456789012-abcdefABCDEF", "<redacted>"),
    ("https://alice:s3cretpw@git.example.com/repo.git", "https://<redacted>@git.example.com/repo.git"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "Authorization: <redacted>"),
    ('{"Authorization": "Basic dXNlcjpwYXNzd29yZA=="}', '{"Authorization": "<redacted>"}'),
])
def test_more_secret_shapes_are_scrubbed(secret, expected):
    assert tool_audit.scrub(f"see {secret} here") == f"see {expected} here"
    assert tool_audit.query_text({"query": f"see {secret} here"}) == f"see {expected} here"


@pytest.mark.parametrize("text", [
    "monkey: banana",
    '{"monkey": "banana"}',
    '{"api_version": "2024-01-01", "max_tokens": 320}',
    "keyboard: qwerty; primary key: id",
    "hf_model is a column; xoxo-hugs",
    "https://git.example.com/repo.git and alice@example.com",
    "Basic authorization setup guide; Authorization required",
])
def test_plain_twins_of_the_new_secret_shapes_are_not_scrubbed(text):
    assert tool_audit.scrub(text) == text


# ---- re-review (#567): the memcheck PostToolUse hook row is not evidence ------------------------------------------

def _hook_row(mem_root, monkeypatch, inv, tool, content):
    """What the memcheck PostToolUse hook writes for a Loci tool call, through the real hook."""
    import memcheck.cli as memcheck_cli

    monkeypatch.setenv("LOCI_MEMORY_DIR", str(mem_root))
    record = memcheck_cli.process_code({
        "hook_event_name": "PostToolUse",
        "tool_name": tool,
        "tool_input": {"investigation_id": inv, "text": content},
        "tool_response": {"content": content, "error": ""},
    }, None, repo_root=str(mem_root))
    assert record["loci_audit_logged"] is True
    [row] = _read(mem_root / inv / "audit.jsonl")[-1:]
    return row


def test_memcheck_hook_row_does_not_let_a_stored_claim_support_itself(mem, inv, monkeypatch):
    """Reproduced end to end: investigation_store of a low-confidence claim, then the hook's mirror row of that
    call, then pre_answer_check(min_confidence=high). The hook row repeats the claim; it must not support it."""
    _dispatch("investigation_store", {"investigation_id": inv, "finding_type": "inferred", "text": CLAIM,
                                      "source": "guess", "confidence": "low"})
    row = _hook_row(mem, monkeypatch, inv, "mcp__loci__investigation_store", CLAIM)
    assert (row["source"], "receipt_id" in row) == ("memcheck_hook", False)
    result, _ = _check(inv, CLAIM)
    assert (result["supported"], result["support_refs"]) == (False, [])


def test_legacy_hand_row_is_the_supporting_twin_of_the_hook_row(mem, inv, monkeypatch):
    """Same claim, same reader: a legacy hand audit_log row (no source, but a receipt_id) still supports it."""
    _dispatch("investigation_store", {"investigation_id": inv, "finding_type": "inferred", "text": CLAIM,
                                      "source": "guess", "confidence": "low"})
    (mem / inv / "audit.jsonl").write_text(json.dumps({
        "ts": datetime.now(timezone.utc).isoformat(), "receipt_id": "rcpt-20261218-bbbbbbbbbbbb",
        "tool": "crontab-l", "investigation_id": inv, "inputs": "{}", "output": CLAIM}) + "\n", encoding="utf-8")
    result, _ = _check(inv, CLAIM)
    assert result["supported"] is True
    assert {r["source"] for r in result["support_refs"]} == {"crontab-l"}


@pytest.mark.parametrize("entry,expected", [
    ({"tool": "mcp__loci__investigation_store", "investigation_id": "i", "output": "x"}, False),   # hook, old shape
    ({"tool": "mcp__loci__investigation_store", "source": "memcheck_hook", "output": "x"}, False),
    ({"tool": "nmap", "source": "memcheck_hook", "receipt_id": "r", "output": "x"}, False),
    ({"tool": "nmap", "receipt_id": "rcpt-20261001-aaaaaaaaaaaa", "output": "x"}, True),            # legacy hand
    ({"tool": "nmap", "receipt_id": "  ", "output": "x"}, False),
])
def test_source_less_rows_need_a_receipt_id(entry, expected):
    assert tool_audit.is_evidence_receipt(entry) is expected


# ---- re-review (#567): secret names in camelCase / glued, more token shapes, no *_key over-redaction --------------

@pytest.mark.parametrize("secret,expected", [
    ("authToken=abcd1234efgh", "authToken=<redacted>"),
    ("PGPASSWORD=hunter2hunter2", "PGPASSWORD=<redacted>"),
    ("accessToken: abcd1234efgh", "accessToken=<redacted>"),
    ("clientSecret=abcd1234efgh", "clientSecret=<redacted>"),
    ('{"accessToken": "abcd1234efgh"}', '{"accessToken": "<redacted>"}'),
    ('{"clientSecret": "abcd1234efgh"}', '{"clientSecret": "<redacted>"}'),
    ('{"refreshToken": "abcd1234efgh"}', '{"refreshToken": "<redacted>"}'),
    ("passphrase: correct-horse", "passphrase=<redacted>"),
    ("Cookie: sid=abcd1234efgh", "Cookie: <redacted>"),
    ("glpat-AbCdEfGhIjKlMnOpQrSt", "<redacted>"),
    ("AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz0123456", "<redacted>"),
    ("npm_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789", "<redacted>"),
    ('{"api_key": "abcd1234efgh"}', '{"api_key": "<redacted>"}'),
    ("AWS_SECRET_ACCESS_KEY=abcd1234efgh", "AWS_SECRET_ACCESS_KEY=<redacted>"),
    ("signing_key: abcd1234efgh", "signing_key=<redacted>"),
    ('{"private_key": "abcd1234efgh"}', '{"private_key": "<redacted>"}'),
])
def test_camelcase_and_glued_secret_names_are_scrubbed(secret, expected):
    assert tool_audit.scrub(f"see {secret} here") == f"see {expected} here"


@pytest.mark.parametrize("text", [
    "monkey: banana",
    '{"max_tokens": 320, "token_count": 12}',
    "max_tokens=320 token_count=12",
    "hotkey: ctrl+k; keyboard: qwerty",
    "secret_scan: passed",
    "receipt rcpt-20261218-aaaaaaaaaaaa cited",
    "https://github.com/rjmendez/loci.git and git@github.com:rjmendez/loci.git",
    '{"primary_key": "id", "sort_key": "ts", "cache_key": "abc", "partition_key": "p1"}',
    "idempotency_key=req-42 public_key: ssh-ed25519",
    "AIza is a prefix; npm_install; glpat- is short",
])
def test_plain_twins_of_glued_names_and_key_fields_are_not_scrubbed(text):
    assert tool_audit.scrub(text) == text


# ---- re-review 3 (#567): *_pwd names, JSON booleans ------------------------------------------------------------

@pytest.mark.parametrize("secret,expected", [
    ("MYSQL_PWD=hunter2", "MYSQL_PWD=<redacted>"),
    ("DB_PWD: hunter2", "DB_PWD=<redacted>"),
    ("db-pwd=hunter2", "db-pwd=<redacted>"),
    ('{"pwd": "hunter2"}', '{"pwd": "<redacted>"}'),
    ('{"db_password": 12345678}', '{"db_password": "<redacted>"}'),   # a numeric secret is still a secret
])
def test_pwd_names_are_scrubbed(secret, expected):
    assert tool_audit.scrub(f"see {secret} here") == f"see {expected} here"


@pytest.mark.parametrize("text", [
    "PWD=/home/u",
    "cd $PWD; pwd: /srv",
    '{"is_secret": true, "has_token": false, "api_key": null}',
])
def test_shell_pwd_and_json_booleans_are_not_scrubbed(text):
    """Twins: the shell's working directory is not a password, and a JSON true/false/null names no secret value."""
    assert tool_audit.scrub(text) == text


def test_json_boolean_twin_with_a_string_value_is_scrubbed():
    """Same keys with string values are secrets and go."""
    assert tool_audit.scrub('{"is_secret": "s3cr3t", "has_token": "abc123"}') == \
        '{"is_secret": "<redacted>", "has_token": "<redacted>"}'


# ---- re-review 4 (#567): bare Pwd in connection strings / query strings; path-valued PWD ------------------------

@pytest.mark.parametrize("secret,expected", [
    ("Server=db;Uid=sa;Pwd=hunter2;", "Server=db;Uid=sa;Pwd=<redacted>;"),
    ("DRIVER={x};UID=sa;PWD=hunter2", "DRIVER={x};UID=sa;PWD=<redacted>"),
    ("url?user=a&pwd=hunter2", "url?user=a&pwd=<redacted>"),
    ("url?pwd=hunter2", "url?pwd=<redacted>"),
    ("password=/starts-with-a-slash", "password=<redacted>"),   # the path exemption is for pwd only
])
def test_bare_pwd_after_a_separator_is_scrubbed(secret, expected):
    assert tool_audit.scrub(f"see {secret} here") == f"see {expected} here"


@pytest.mark.parametrize("text", [
    "PWD=/home/u",
    "cd x\nPWD=/srv/app make",
    '{"PWD": "/home/u"}',
    '{"pwd": "~/src"}',
    '{"pwd": "~bob/src"}',
])
def test_path_valued_pwd_is_the_working_directory_not_a_password(text):
    """Twins of the separator cases: a plain PWD= at the start of a line or after whitespace, or a JSON "pwd" key,
    whose value is a path is the shell's working directory."""
    assert tool_audit.scrub(text) == text


@pytest.mark.parametrize("secret,expected", [
    ('{"password": "true"}', '{"password": "<redacted>"}'),
    ('{"password": "null"}', '{"password": "<redacted>"}'),
    ('{"token": "false"}', '{"token": "<redacted>"}'),
])
def test_quoted_literal_strings_are_still_secrets(secret, expected):
    """Only a bare JSON literal is a flag; the string "true" is a value like any other."""
    assert tool_audit.scrub(secret) == expected



# ---- re-review 5 (#567): the path exemption is for the shell's PWD only ---------------------------------------

@pytest.mark.parametrize("secret,expected", [
    ("MYSQL_PWD=/hunter2", "MYSQL_PWD=<redacted>"),
    ("export MYSQL_PWD='/x'", "export MYSQL_PWD=<redacted>"),
    ("db-pwd=~x", "db-pwd=<redacted>"),
    ('{"db_pwd": "/s3cret"}', '{"db_pwd": "<redacted>"}'),
    ("Server=db;Pwd=/hunter2;", "Server=db;Pwd=<redacted>;"),
    ("url?pwd=/x", "url?pwd=<redacted>"),
    ("Server=db;Pwd=C:\\data", "Server=db;Pwd=<redacted>"),
    ("a;PWD=/srv/app", "a;PWD=<redacted>"),
    ("PWD=~hunter2", "PWD=<redacted>"),
    ('{"pwd": "~hunter2"}', '{"pwd": "<redacted>"}'),
    ("url?pwd=hunter2&x=1", "url?pwd=<redacted>"),
])
def test_path_shaped_values_are_redacted_outside_the_shell_pwd_forms(secret, expected):
    assert tool_audit.scrub(secret) == expected


# ---- follow-up: ODBC Pwd after "; " or ";\n", dict pwd keys, braced ODBC values ----------------------------------

@pytest.mark.parametrize("secret,expected", [
    ("Server=db; Pwd=/hunter2;", "Server=db; Pwd=<redacted>;"),
    ("UID=a; PWD=/hunter2", "UID=a; PWD=<redacted>"),
    ("Server=db;\nPwd=/hunter2;", "Server=db;\nPwd=<redacted>;"),
    ("url?user=a& pwd=/x", "url?user=a& pwd=<redacted>"),
    ("url? pwd=/x", "url? pwd=<redacted>"),
])
def test_a_pwd_after_a_separator_and_whitespace_is_a_password(secret, expected):
    """The shell-PWD exemption needs the previous non-space character to be something other than ; & ?."""
    assert tool_audit.scrub(secret) == expected


@pytest.mark.parametrize("text", [
    "PWD=/home/u",
    "cd x\nPWD=/srv/app",
    "cd x  PWD=/srv/app",
    "cd $PWD; pwd: /srv",     # a shell command and its output: ODBC and query strings use "=", not ":"
])
def test_a_pwd_after_ordinary_text_and_whitespace_is_still_the_working_directory(text):
    """Twins: the same whitespace before PWD, but no connection-string separator before it."""
    assert tool_audit.scrub(text) == text


@pytest.mark.parametrize("args,expected", [
    ({"pwd": "hunter2", "db_pwd": "x"}, {"pwd": "<redacted>", "db_pwd": "<redacted>"}),
    ({"PWD": "hunter2"}, {"PWD": "<redacted>"}),
    ({"db_pwd": "/s3cret"}, {"db_pwd": "<redacted>"}),     # only the exact name pwd keeps a path
    ({"pwd": "~hunter2"}, {"pwd": "<redacted>"}),          # not a path: ~name needs a slash
    ({"pwd": 12345678}, {"pwd": "<redacted>"}),
])
def test_pwd_dict_keys_are_redacted(args, expected):
    assert json.loads(tool_audit.summarize_args(args)) == expected


@pytest.mark.parametrize("args", [
    {"pwd": "/home/u"},
    {"PWD": "C:\\work"},
    {"pwd": "~/src", "cwd": "/x"},
])
def test_a_path_valued_pwd_dict_key_is_the_working_directory(args):
    """Twin: the exact key pwd with a path value is kept, as in the text path."""
    assert json.loads(tool_audit.summarize_args(args)) == args


@pytest.mark.parametrize("secret,expected", [
    ("Server=db;PWD={hun;ter2};Uid=sa", "Server=db;PWD=<redacted>;Uid=sa"),
    ("Pwd={a b,c}", "Pwd=<redacted>"),
    ("password={x;y}", "password=<redacted>"),
])
def test_a_braced_odbc_value_is_redacted_whole(secret, expected):
    assert tool_audit.scrub(secret) == expected


def test_an_unbraced_value_still_stops_at_the_semicolon():
    """Twin: without braces the value ends at ';' and the rest of the string stays."""
    assert tool_audit.scrub("Server=db;PWD=hun;ter2=x") == "Server=db;PWD=<redacted>;ter2=x"


# ---- review of #576: linear PWD look-back, ODBC "}}" escape, closing JSON quote, OLDPWD key, "echo hi; PWD=" ------

class _ReadCountingStr(str):
    """A str that counts the characters handed out by indexing and slicing. re keeps the object it searched as
    Match.string, so _is_shell_pwd reads through this counter."""
    read = 0

    def __getitem__(self, key):
        out = str.__getitem__(self, key)
        type(self).read += len(out)
        return out


def _shell_pwd_verdicts_and_reads(text: str) -> tuple[list[bool], int]:
    class _Counted(_ReadCountingStr):
        read = 0
    s = _Counted(text)
    verdicts = [tool_audit._is_shell_pwd(m) for m in tool_audit._SECRET_PAIR_RE.finditer(s)]
    return verdicts, _Counted.read


def test_the_pwd_look_back_reads_a_constant_number_of_characters_per_match():
    """The look-back from PWD to the previous non-space character must not copy the whole prefix per match: that is
    quadratic ("x; PWD=/a " * 100_000 took 14 s). Counting characters read is deterministic on any CI machine;
    copying the prefix reads ~10 * n * n / 2 characters here. Doubling n must exactly double the characters read,
    and each match reads a handful, not a prefix."""
    n = 1_000
    verdicts, read = _shell_pwd_verdicts_and_reads("x; PWD=/a " * n)
    verdicts2, read2 = _shell_pwd_verdicts_and_reads("x; PWD=/a " * (2 * n))
    assert verdicts == [False] * n            # "; PWD=/a" is an ODBC password, not the working directory
    assert verdicts2 == [False] * (2 * n)
    assert read2 == 2 * read
    assert read <= 8 * n


def test_the_pwd_look_back_still_reads_past_whitespace_to_plain_text():
    """Twin: whitespace before PWD that follows ordinary text is walked over and the pair is the working directory;
    the read count is still bounded by the whitespace walked, not by the prefix."""
    n = 1_000
    verdicts, read = _shell_pwd_verdicts_and_reads("x   PWD=/a " * n)
    verdicts2, read2 = _shell_pwd_verdicts_and_reads("x   PWD=/a " * (2 * n))
    assert verdicts == [True] * n
    assert verdicts2 == [True] * (2 * n)
    assert read2 == 2 * read
    assert read <= 12 * n


def test_a_long_connection_string_list_is_scrubbed_exactly():
    n = 2_000
    assert tool_audit.scrub("x; PWD=/a " * n) == "x; PWD=<redacted> " * n
    assert tool_audit.scrub("x  PWD=/a " * n) == "x  PWD=/a " * n


@pytest.mark.parametrize("secret,expected", [
    ("Pwd={a}}b};Uid=x", "Pwd=<redacted>;Uid=x"),
    ("Server=db;PWD={}}};Uid=sa", "Server=db;PWD=<redacted>;Uid=sa"),
])
def test_an_odbc_braced_value_with_an_escaped_closing_brace_is_redacted_whole(secret, expected):
    """ODBC escapes '}' inside a braced value as '}}'; the value ends at the first single '}'."""
    assert tool_audit.scrub(secret) == expected


def test_a_braced_value_ends_at_the_first_single_closing_brace():
    """Twin: '}' followed by ';' closes the value, and the rest of the string is kept."""
    assert tool_audit.scrub("Pwd={a};b}}=1") == "Pwd=<redacted>;b}}=1"


def test_an_unquoted_value_stops_before_a_closing_json_quote():
    """The unquoted value must not swallow the '"' that closes the JSON string it sits in."""
    assert tool_audit.scrub('{"cfg": "Server=a; Pwd=/x"}') == '{"cfg": "Server=a; Pwd=<redacted>"}'
    assert tool_audit.scrub('{"cfg": "Server=a;Pwd=hunter2"}') == '{"cfg": "Server=a;Pwd=<redacted>"}'


def test_a_shell_pwd_inside_a_json_string_keeps_its_closing_quote():
    """Twin: the same JSON shape with a shell PWD is kept byte for byte."""
    assert tool_audit.scrub('{"cfg": "cd x PWD=/x"}') == '{"cfg": "cd x PWD=/x"}'


def test_an_oldpwd_dict_key_is_not_a_password():
    """pwd as a key counts only as the exact name or after a _ / - segment, as in text: OLDPWD is the shell's."""
    assert json.loads(tool_audit.summarize_args({"OLDPWD": "/home/u"})) == {"OLDPWD": "/home/u"}
    assert tool_audit.scrub("OLDPWD=/home/u") == "OLDPWD=/home/u"


@pytest.mark.parametrize("args,expected", [
    ({"db_pwd": "/home/u"}, {"db_pwd": "<redacted>"}),
    ({"db-pwd": "hunter2", "OLDPWD": "/x"}, {"db-pwd": "<redacted>", "OLDPWD": "/x"}),
    ({"MYSQL_PWD": "hunter2"}, {"MYSQL_PWD": "<redacted>"}),
])
def test_a_prefixed_pwd_dict_key_is_still_a_password(args, expected):
    """Twin: db_pwd / db-pwd / MYSQL_PWD stay redacted next to a kept OLDPWD."""
    assert json.loads(tool_audit.summarize_args(args)) == expected


def test_a_pwd_after_a_shell_semicolon_errs_toward_hiding():
    """Documented over-redaction: "echo hi; PWD=/x" looks like an ODBC "; Pwd=" pair, so the path is hidden."""
    assert tool_audit.scrub("echo hi; PWD=/x") == "echo hi; PWD=<redacted>"


def test_a_pwd_after_a_shell_newline_is_kept():
    """Twin: the same command split by a newline instead of ';' keeps the working directory."""
    assert tool_audit.scrub("echo hi\nPWD=/x") == "echo hi\nPWD=/x"


# ---- delta review of #576: a '"' inside an unquoted value, an unterminated brace inside a JSON string ----------------

@pytest.mark.parametrize("secret,expected", [
    ('password=hun"ter2', "password=<redacted>"),
    ('pwd=ab"cd', "pwd=<redacted>"),
    ('token=abc"def', "token=<redacted>"),
    ('Server=a;Pwd={a"b};Uid=x', "Server=a;Pwd=<redacted>;Uid=x"),
])
def test_a_quote_inside_an_unquoted_or_braced_value_is_part_of_the_secret(secret, expected):
    """A '"' that does not end the token is a character of the secret; stopping there leaks the rest."""
    assert tool_audit.scrub(secret) == expected


@pytest.mark.parametrize("secret,expected", [
    ('{"c": "a;pwd=hunter2"}', '{"c": "a;pwd=<redacted>"}'),
    ('{"cfg": "Server=a; Pwd=/x"}', '{"cfg": "Server=a; Pwd=<redacted>"}'),
    ('{"c": "a;pwd=ab\\"cd"}', '{"c": "a;pwd=<redacted>"}'),
])
def test_a_quote_that_ends_the_token_closes_the_json_string(secret, expected):
    """Twin: a '"' followed by } , ; or whitespace closes the JSON string and is kept."""
    assert tool_audit.scrub(secret) == expected


def test_an_unterminated_brace_does_not_run_past_the_closing_json_quote():
    assert (tool_audit.scrub('{"a": "pwd={x", "b": "public"}')
            == '{"a": "pwd=<redacted>", "b": "public"}')


def test_a_terminated_brace_inside_a_json_string_is_redacted_whole():
    """Twin: a closed braced value inside a JSON string is taken whole and the string keeps its quotes."""
    assert (tool_audit.scrub('{"a": "pwd={x;y}", "b": "public"}')
            == '{"a": "pwd=<redacted>", "b": "public"}')


# ---- round 3 of #576: a braced ODBC value holding '"' before a delimiter --------------------------------------------

@pytest.mark.parametrize("secret", ['Pwd={a" b};Uid=x', 'Pwd={a",b};Uid=x', 'Pwd={a"};Uid=x', 'Pwd={"};Uid=x'])
def test_a_braced_value_with_a_quote_before_a_delimiter_is_redacted_whole(secret):
    """Inside braces a '"' followed by a space , or } is still part of the secret; only a JSON boundary ends it."""
    assert tool_audit.scrub(secret) == "Pwd=<redacted>;Uid=x"


@pytest.mark.parametrize("secret,expected", [
    ('Pwd={a" b}', "Pwd=<redacted>"),                       # at the end of the text
    ('Pwd={a" b};c}=1', "Pwd=<redacted>;c}=1"),             # the value ends at the first single '}'
    ('{"a": "pwd={x", "b": "public"}', '{"a": "pwd=<redacted>", "b": "public"}'),
    ('{"a":"pwd={x","b":"public"}', '{"a":"pwd=<redacted>","b":"public"}'),
    ('{"a": "pwd={x", "b": "public", "c": "y}"}', '{"a": "pwd=<redacted>", "b": "public", "c": "y}"}'),
])
def test_a_braced_value_with_a_quote_stops_at_its_brace_or_at_a_json_boundary(secret, expected):
    """Twins: the braced value with '"' still ends at its own '}', and never runs over a '", "' JSON boundary."""
    assert tool_audit.scrub(secret) == expected


def test_a_braced_value_up_to_the_cap_is_redacted_whole():
    """The braced value is capped at _BRACED_MAX characters so that many unterminated '{' cost linear time
    ("pwd={a " * 8000 took 70 s when each '{' scanned to the end of the text)."""
    body = "a" * (tool_audit._BRACED_MAX - 2) + " b"
    assert len(body) == tool_audit._BRACED_MAX
    assert tool_audit.scrub("Pwd={" + body + "};Uid=x") == "Pwd=<redacted>;Uid=x"


def test_a_braced_value_past_the_cap_falls_back_to_the_unquoted_value():
    """Twin: one character past the cap the brace is not taken whole; the unquoted value redacts up to the '}'."""
    body = "a" * (tool_audit._BRACED_MAX + 1)
    assert tool_audit.scrub("Pwd={" + body + "};Uid=x") == "Pwd=<redacted>};Uid=x"


# ---- round 4 of #576: '"}' closing a JSON string, a JSON boundary inside an ODBC brace, linear time ---------------

@pytest.mark.parametrize("secret,expected", [
    ('{"a": "pwd={x"}', '{"a": "pwd=<redacted>"}'),
    ('{"a": "pwd={x"}, "b": "public"}', '{"a": "pwd=<redacted>"}, "b": "public"}'),
    ('["pwd={x"]', '["pwd=<redacted>"]'),
    ('{"a": {"b": "pwd={x"}}', '{"a": {"b": "pwd=<redacted>"}}'),
])
def test_an_unterminated_brace_keeps_the_quote_and_brace_that_close_a_json_string(secret, expected):
    """'"}' followed by , ] } or the end of the text closes a JSON string and object; the brace must not eat it."""
    assert tool_audit.scrub(secret) == expected


@pytest.mark.parametrize("secret,expected", [
    ('Pwd={a"};Uid=x', "Pwd=<redacted>;Uid=x"),
    ('Pwd={a"} Uid=x', "Pwd=<redacted> Uid=x"),
    # At the end of the text Pwd={a"} reads exactly like a JSON string closing; JSON wins, so only the trailing '"'
    # of such a password stays visible.
    ('Pwd={a"}', 'Pwd=<redacted>"}'),
])
def test_a_braced_value_ending_in_a_quote_is_whole_unless_it_closes_json(secret, expected):
    """Twin: '"}' followed by ';' or a space is the end of an ODBC value, not of a JSON string."""
    assert tool_audit.scrub(secret) == expected


@pytest.mark.parametrize("secret", ['Pwd={a", "b};Uid=x', 'Pwd={a": "b};Uid=x', 'Pwd={a","b}}c};Uid=x'])
def test_a_braced_value_holding_a_json_boundary_is_whole_when_its_brace_ends_the_pair(secret):
    """A '}' followed by ';' ends an ODBC value, so a '", "' inside it is part of the password."""
    assert tool_audit.scrub(secret) == "Pwd=<redacted>;Uid=x"


@pytest.mark.xfail(strict=True, reason="follow-up: at the end of the text {a\", \"b} cannot be told apart from a "
                                       "JSON object holding pwd={a; JSON wins and the tail after the boundary shows")
def test_a_braced_value_holding_a_json_boundary_at_the_end_of_the_text_is_whole():
    assert tool_audit.scrub('Pwd={a", "b}') == "Pwd=<redacted>"


def _cpu_seconds_per_scrub(text: str, min_seconds: float = 0.05) -> float:
    """CPU time of this thread per scrub(text), looped to at least min_seconds: thread_time does not count time
    spent waiting for a core, and 50 ms is several Windows clock ticks (~15.6 ms)."""
    calls, t0 = 0, time.thread_time()
    while True:
        tool_audit.scrub(text)
        calls += 1
        elapsed = time.thread_time() - t0
        if elapsed >= min_seconds:
            return elapsed / calls


@pytest.mark.parametrize("unit", [
    "pwd={a ",                # unterminated braces (5a86ae54 scanned each to the end of the text: ratio ~240)
    'pwd={a", "',             # a JSON boundary right after each brace
    'pwd={a"}, ',             # a '"}' boundary after each brace
    'pwd=a"b ',               # a mid-token quote in each unquoted value
    "x; PWD=/a ",             # the PWD look-back
    'pwd=a"]]]]]]]] ',        # a run of brackets after a quote that ends the token
    '"pwd": "a", ',           # quoted JSON pairs
])
def test_scrub_time_grows_linearly_with_the_input(unit):
    """The regex runs in C, so its steps cannot be counted from Python; compare the CPU time per scrub of n and 8n
    copies instead. That is a ratio, not a budget: linear code gives ~8, the quadratic brace scan of 5a86ae54 gave
    ~240. Small and big runs are interleaved in 7 pairs with gc off and the best pair counts, so a burst of load or a
    collection hits one sample, not the verdict; the bound of 48 leaves 6x headroom and is still 5x under quadratic."""
    small_text, big_text = unit * 250, unit * 2000
    ratios = []
    gc.disable()
    try:
        for _ in range(7):
            small = _cpu_seconds_per_scrub(small_text)
            big = _cpu_seconds_per_scrub(big_text)
            ratios.append(big / small)
    finally:
        gc.enable()
    assert min(ratios) < 48, ratios


# ---- #577 review: '"]' / '"}' inside a token, ';'-closed braces across JSON, Pwd={a"},Uid=x -----------------------

@pytest.mark.parametrize("secret,expected", [
    ('pwd=ab"]cd', "pwd=<redacted>"),
    ('pwd=ab"}cd', "pwd=<redacted>"),
    ('token=x"]y"}z', "token=<redacted>"),
    ('password=a"]b;Uid=x', "password=<redacted>;Uid=x"),
])
def test_a_quote_and_bracket_inside_a_token_are_part_of_the_secret(secret, expected):
    """'"]' or '"}' followed by another token character is inside the secret, not the end of a JSON string."""
    assert tool_audit.scrub(secret) == expected


@pytest.mark.parametrize("secret,expected", [
    ('["pwd=ab"]', '["pwd=<redacted>"]'),
    ('{"a": "pwd=ab"}', '{"a": "pwd=<redacted>"}'),
    ('{"a": ["pwd=ab"], "b": 1}', '{"a": ["pwd=<redacted>"], "b": 1}'),
    # '"]' / '"}' at the end of the token reads exactly like JSON closing; JSON wins, so a trailing '"' shows.
    ('pwd=a"]', 'pwd=<redacted>"]'),
    ('pwd=a"}', 'pwd=<redacted>"}'),
])
def test_a_quote_and_bracket_that_end_the_token_close_the_json(secret, expected):
    """Twin: '"]' / '"}' followed by a delimiter or the end of the text closes the JSON and is kept."""
    assert tool_audit.scrub(secret) == expected


def test_a_braced_value_closed_by_a_quote_brace_comma_reads_as_json():
    """'"},' is a JSON boundary: ODBC separates pairs with ';', so Pwd={a"},Uid=x keeps the '"},'."""
    assert tool_audit.scrub('Pwd={a"},Uid=x') == 'Pwd=<redacted>"},Uid=x'


@pytest.mark.parametrize("secret,expected", [
    ('{"a": "pwd={x", "b": "y};z"}', '{"a": "pwd=<redacted>;z"}'),
    ('{"a": "pwd={x", "b": "public"};', '{"a": "pwd=<redacted>;'),
])
def test_a_semicolon_closed_brace_may_cross_json_strings_rather_than_leak(secret, expected):
    """Chosen trade-off: a brace closed by '};' is an ODBC value even across '", "', because excluding that
    boundary would leak the tail of Pwd={a", "b};Uid=x. Inside JSON this over-redacts (no secret shows)."""
    assert tool_audit.scrub(secret) == expected


@pytest.mark.parametrize("secret", ['pwd=ab"]}cd', 'pwd=ab"]]cd', 'pwd=ab"}}cd', 'pwd=ab"}]cd'])
def test_a_quote_and_several_brackets_inside_a_token_are_part_of_the_secret(secret):
    """A run of ] } after a '"' is still inside the secret when another token character follows it."""
    assert tool_audit.scrub(secret) == "pwd=<redacted>"


@pytest.mark.parametrize("secret,expected", [
    ('[["pwd=ab"]]', '[["pwd=<redacted>"]]'),
    ('{"a": "pwd=ab"}]', '{"a": "pwd=<redacted>"}]'),
    ('{"a":{"b":"pwd=ab"}}', '{"a":{"b":"pwd=<redacted>"}}'),
    ('{"a": ["pwd=ab"]}', '{"a": ["pwd=<redacted>"]}'),
    ('pwd=a"]]', 'pwd=<redacted>"]]'),
])
def test_a_quote_and_several_brackets_that_end_the_token_close_the_json(secret, expected):
    """Twin: a run of ] } after a '"' that ends the token closes nested JSON and is kept."""
    assert tool_audit.scrub(secret) == expected
