"""Synthetic fixtures for ``check`` and the tests: a pinned tree, registries, a coverage and a ledger
export, a config dir, and the ARTEX extract outputs served by a recording fake psql runner.

Every free-text value carries the marker ``ZQX`` so a test can assert that no fixture text reaches
stdout. Nothing here is real ARTEX or Loci data.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .extract_artex import RunResult
from .export import ExportInputs

MARKER = "ZQX"
T0 = "2026-12-01T10:00:00+00:00"
LOCAL_MODEL = "fixture-local-qwen3"
ROUTER_MODEL = "fixture-router-alias"

CLOCK_C = (b'#include "demo_clock.h"\n'
           b"\n"
           b"int demo_clock_rate(int div) {\n"
           b"    return 48000 / div;\n"
           b"}\n")
WIRE_C = (b"static int wire_mode = 2;\n"
          b"int demo_wire_mode(void) { return wire_mode; }\n")
IMAGE = b"\x00\x01LDR" + bytes(range(64))

GOAL_TEXT_MET = (f"G1 | [ck:a1b2c3d4] {MARKER} does demo clock rate divide the base rate by div for every "
                 "caller in the egress path | Path: zynq/egress/demo_clock.c:demo_clock_rate | Acceptance: -")
GOAL_TEXT_OPEN = f"G2 | {MARKER} is the wire mode constant ever rewritten at runtime by any board init step"
QUESTION_D1 = (f"{MARKER} does demo clock rate divide the base rate by div for every caller in the egress "
               "path")


def ts(offset_s: float) -> str:
    whole = int(offset_s)
    micro = int(round((offset_s - whole) * 1_000_000))
    return f"2026-12-01T10:{whole // 60:02d}:{whole % 60:02d}.{micro:06d}+00:00"


def span_sha(data: bytes, start: int, end: int) -> str:
    lines = data.decode("utf-8").split("\n")
    return hashlib.sha256("\n".join(l.rstrip() for l in lines[start - 1:end]).encode("utf-8")).hexdigest()


def _jsonl(rows) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def artex_tables() -> dict[str, list[dict]]:
    tu = lambda i, worker, node, tool, args, t, expl=130: {  # noqa: E731
        "id": i, "exploration_id": expl, "node_id": node, "worker": worker, "kind": "tool_use", "tool": tool,
        "tool_use_id": f"tu{i}", "is_error": False, "detail": json.dumps(args), "call_id": None, "created_at": ts(t)}
    tr = lambda i, use, out, t, expl=130, err=False: {  # noqa: E731
        "id": i, "exploration_id": expl, "node_id": None, "worker": "tool", "kind": "tool_result", "tool": None,
        "tool_use_id": f"tu{use}", "is_error": err, "detail": out, "call_id": None, "created_at": ts(t)}
    return {
        "meta": [{"pg_version": "16.16"}],
        "tasks": [{"id": 10, "exploration_id": 100, "status": "done"}, {"id": 12, "exploration_id": 120, "status": "done"},
                  {"id": 13, "exploration_id": 130, "status": "running"}, {"id": 14, "exploration_id": 140, "status": "running"}],
        "llm_usage": [
            {"id": 1, "ts": ts(0), "task_id": "13", "worker": "planner-w", "model": LOCAL_MODEL, "status": "ok"},
            {"id": 2, "ts": ts(10), "task_id": "13", "worker": "planner-w", "model": LOCAL_MODEL, "status": "ok"},
            {"id": 3, "ts": ts(20), "task_id": "14", "worker": "router-w", "model": ROUTER_MODEL, "status": "ok"},
            {"id": 4, "ts": ts(30), "task_id": "13", "worker": "planner-w", "model": LOCAL_MODEL, "status": "error"},
            {"id": 5, "ts": ts(40), "task_id": "13", "worker": "planner-w", "model": LOCAL_MODEL, "status": "ok"},
        ],
        "exploration_nodes": [
            {"id": 1001, "exploration_id": 130, "kind": "goal", "state": "met", "origin": "cairn", "owner": None,
             "provenance_activity_id": None, "goal_text": GOAL_TEXT_MET, "created_at": ts(0)},
            {"id": 1002, "exploration_id": 140, "kind": "goal", "state": "open", "origin": "cairn", "owner": None,
             "provenance_activity_id": None, "goal_text": GOAL_TEXT_OPEN, "created_at": ts(0)},
            {"id": 2001, "exploration_id": 130, "kind": "intent", "state": "done", "origin": "planner", "owner": "planner",
             "provenance_activity_id": None, "goal_text": None, "created_at": ts(0)},
            {"id": 2002, "exploration_id": 140, "kind": "intent", "state": "done", "origin": "router", "owner": "router",
             "provenance_activity_id": None, "goal_text": None, "created_at": ts(0)},
            {"id": 3001, "exploration_id": 130, "kind": "fact", "state": "confirmed", "origin": "planner",
             "owner": None, "provenance_activity_id": "11", "goal_text": None, "created_at": ts(1)},
            {"id": 3002, "exploration_id": 140, "kind": "fact", "state": "confirmed", "origin": "router",
             "owner": None, "provenance_activity_id": None, "goal_text": None, "created_at": ts(21)},
        ],
        "exploration_edges": [{"src_id": 3001, "dst_id": 2001, "rel": "derived_from"},
                              {"src_id": 3001, "dst_id": 1001, "rel": "serves"},
                              {"src_id": 3002, "dst_id": 2002, "rel": "derived_from"},
                              {"src_id": 3002, "dst_id": 1002, "rel": "serves"}],
        "activity": [
            tu(11, "planner", 2001, "read_file", {"path": "zynq/egress/demo_clock.c"}, 0.5),
            tr(12, 11, f"{MARKER} int demo_clock_rate(int div) returns 48000 over div", 0.7),
            tu(13, "planner", 2001, "grep", {"pattern": "demo_clock_rate", "dir": "zynq"}, 10.4),
            tr(14, 13, f"{MARKER} zynq/egress/demo_clock.c:3 match", 10.6),
            tu(15, "router", 2002, "read_file", {"path": "zynq/egress/demo_wire.c"}, 20.2, expl=140),
            tr(16, 15, f"{MARKER} static int wire_mode", 20.3, expl=140),
            tu(17, "ghost", 2001, "list_dir", {"path": "zynq"}, 25.0),
            tr(18, 17, f"{MARKER} egress pl", 25.1),
            tu(19, "planner", 2001, "read_file", {"path": "zynq/egress/demo_wire.c"}, 26.0),
            tu(21, "planner", 2001, "grep", {"pattern": "wire_mode"}, 50.0),
            tr(22, 21, f"{MARKER} one match", 50.1),
            tu(23, "planner", 2001, "note", {"text": "does demo clock rate divide the base rate by div for every caller"},
               40.3),
            tr(24, 23, f"{MARKER} noted", 40.4),
        ],
        "intercept_rules": [{"id": 1, "match_target": "tool_name", "match_type": "exact", "action": "ask",
                             "timeout_action": "deny"}],
        "intercept_pending": [
            {"id": 1, "rule_id": 1, "task_id": "13", "agent_name": "agent-a", "tool_name": "shell",
             "status": "approved", "decision_source": "operator", "created_at": ts(5)},
            {"id": 2, "rule_id": 1, "task_id": "13", "agent_name": "agent-a", "tool_name": "shell",
             "status": "denied", "decision_source": "rule", "created_at": ts(6)},
            {"id": 3, "rule_id": 1, "task_id": "14", "agent_name": "agent-b", "tool_name": "http",
             "status": "weird", "decision_source": "operator", "created_at": ts(7)},
        ],
        "target_pins": [
            {"id": 1, "task_id": 14, "host": "10.0.0.5", "port": 443, "status": "active", "intercept_id": 1,
             "decided_from": "operator-ui"},
            {"id": 2, "task_id": 14, "host": "10.0.0.6", "port": 80, "status": "active", "intercept_id": None,
             "decided_from": "auto"},
        ],
        "provider_text": [
            {"src": "goal", "id": "1001", "text": GOAL_TEXT_MET, "origin": None},
            {"src": "goal", "id": "1002", "text": GOAL_TEXT_OPEN, "origin": None},
            {"src": "task.name", "id": "13", "text": f"{MARKER} audit clock", "origin": None},
            {"src": "task_constraint", "id": "1", "text": f"{MARKER} owner says never flash the board without asking first please",
             "origin": "owner-ui"},
        ],
    }


@dataclass
class RecordingRun:
    """Fake psql: serves ``tables[name]`` for the SQL whose header names it, and records every call."""
    tables: dict[str, list[dict]]
    fail: dict[str, int] = field(default_factory=dict)
    calls: list[tuple] = field(default_factory=list)

    def __call__(self, argv, stdin: bytes, timeout_s: float) -> RunResult:
        table = stdin.decode("utf-8").splitlines()[0].removeprefix("-- extract: ").strip()
        self.calls.append((tuple(argv), table, timeout_s))
        if table in self.fail:
            return RunResult(self.fail[table], b"", f"ERROR {MARKER} value in error".encode())
        return RunResult(0, _jsonl(self.tables.get(table, [])).encode("utf-8"), b"")


CONFIG = {
    "model_registry.toml": f'''
[[model]]
model = "{LOCAL_MODEL}"
class = "local_open_weight"
attested_by = "fixture"
evidence = {{route_file = "fixture.yaml", route_sha256 = "00", deployment_lines = [1]}}

[[model]]
model = "{ROUTER_MODEL}"
class = "router_mixed"
attested_by = "fixture"
evidence = {{route_file = "fixture.yaml", route_sha256 = "00", deployment_lines = [2, 3]}}
''',
    "worker_map.toml": '''
[attribution]
offset_min_seconds = 0.0
offset_max_seconds = 1.0
ok_statuses = ["ok"]
[workers]
planner = "planner-w"
router = "router-w"
''',
    "origin_map.toml": '''
[origins]
"owner-ui" = "human"
[authors]
owner = "human"
''',
    "state_map.toml": 'met = ["met"]\nnot_met = ["failed"]\n',
    "decision_map.toml": '''
[intercept_status]
approved = "approve"
denied = "deny"
[pin_status]
active = "pin"
revoked = "revoke"
[decision_source]
operator = "human"
rule = "rule"
[pin_decided_from]
"operator-ui" = "human"
auto = "auto"
''',
    "slate_task_map.toml": '[registries]\n"T-FW-D" = "task:10"\n"T-FW-E" = "task:12"\n',
    "splits.toml": '''
seed = 7
validation = 0.15
test = 0.15
force_test = []
[min_test_rows]
coverage_triage = 1
[criteria]
metric = "accuracy"
mutation_false_skip_rate_max = 0.0
positive_twin_recall_min = 1.0
min_margin_over_incumbent = 0.02
''',
}


def write_config(d: Path, overrides: dict[str, str] | None = None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    for name, text in dict(CONFIG, **(overrides or {})).items():
        (d / name).write_text(text, encoding="utf-8")
    return d


def write_pinned(d: Path) -> Path:
    for rel, data in (("zynq/egress/demo_clock.c", CLOCK_C), ("zynq/egress/demo_wire.c", WIRE_C),
                      ("sharc_image/demo.ldr", IMAGE)):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(data)
    return d


def registry_rows() -> dict[str, list]:
    d = [
        {"gid": "G1", "claim_key": "a1b2c3d4", "anchor": "zynq/egress/demo_clock.c:demo_clock_rate",
         "question": QUESTION_D1, "pre_close_eligible": True,
         "span_shas": [["zynq/egress/demo_clock.c", "3-5", span_sha(CLOCK_C, 3, 5)]],
         "commit": "65e11051aaaa", "repo": "fixture-fw"},
        {"gid": "G2", "claim_key": "b2c3d4e5", "anchor": "zynq/egress/demo_wire.c:demo_wire_mode",
         "question": f"{MARKER} is wire mode read only through the accessor in every egress build variant",
         "pre_close_eligible": True, "span_shas": [["zynq/egress/demo_wire.c", "2", "0" * 64]],
         "commit": "65e11051aaaa", "repo": "fixture-fw"},
        {"gid": "G3", "claim_key": "c3d4e5f6", "anchor": "zynq/egress/demo_clock.c:no_such_symbol",
         "question": f"{MARKER} does the missing symbol exist", "pre_close_eligible": True,
         "span_shas": [["zynq/egress/demo_clock.c", "1", span_sha(CLOCK_C, 1, 1)]],
         "commit": "65e11051aaaa", "repo": "fixture-fw"},
    ]
    e = [
        {"gid": "G1", "claim_key": "d4e5f6a7", "anchor": "sharc_image/demo.ldr:core1:0x10",
         "question": f"{MARKER} what does core one execute at the reset vector of the demo image",
         "pre_close_eligible": True, "span_shas": [["sharc_image/demo.ldr", "image", hashlib.sha256(IMAGE).hexdigest()]],
         "commit": "65e11051aaaa", "repo": "fixture-fw"},
    ]
    for row in d + e:
        row["acceptance"] = "ZQX cite the fixture lines."
        row["acceptance_id"] = "v1:" + hashlib.sha256(b"ZQX cite the fixture lines.").hexdigest()
    return {"T-FW-D": d, "T-FW-E": e}


def coverage_rows() -> list[dict]:
    return [{"finding_id": "f0000001", "anchor": "zynq/egress/demo_wire.c:demo_wire_mode", "claim_key": "e5f6a7b8",
             "claim": f"{MARKER} wire mode is two at boot and never written after init in this firmware",
             "verdict": f"{MARKER} confirmed by reading", "pre_close_eligible": False,
             "span_shas": [["zynq/egress/demo_wire.c", "1-2", span_sha(WIRE_C, 1, 2)]],
             "commit": "65e11051aaaa", "repo": "fixture-fw"}]


def ledger_rows() -> list[dict]:
    return [
        {"ledger_id": "L-001", "author": "owner", "decision_text": f"go {MARKER} merge it after review passes",
         "lane_kind": "build", "action_class": "merge", "task_ids": [12], "prior_decision_ids": ["L-000"],
         "question": f"{MARKER} pm asks whether to merge the coverage lane now or wait"},
        {"ledger_id": "L-002", "author": "pm", "decision_text": f"{MARKER} pm decided to wait",
         "task_ids": [13]},
        {"ledger_id": "L-003", "author": "owner",
         "decision_text": f"yes {MARKER} does demo clock rate divide the base rate by div for every caller",
         "task_ids": [13]},
    ]


@dataclass
class Fixture:
    root: Path
    config_dir: Path
    data_dir: Path
    inputs: ExportInputs
    runner: RecordingRun


def build_fixture(root: Path) -> Fixture:
    root = Path(root)
    pinned = write_pinned(root / "pinned")
    regs = []
    for name, rows in registry_rows().items():
        p = root / "inputs" / f"{name}-registry.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        text = _jsonl(rows) + ("{not json\n" if name == "T-FW-E" else "")
        p.write_text(text, encoding="utf-8")
        regs.append(p)
    cov = root / "inputs" / "coverage.jsonl"
    cov.write_text(_jsonl(coverage_rows()) + "[1, 2]\n", encoding="utf-8")
    led = root / "inputs" / "ledger.jsonl"
    led.write_text(_jsonl(ledger_rows()) + "oops\n", encoding="utf-8")
    slate = root / "inputs" / "slate_fixture.txt"
    slate.write_text(GOAL_TEXT_MET + "\n", encoding="utf-8")
    return Fixture(root, write_config(root / "config"), root / "data",
                   ExportInputs(registries=regs, coverage=cov, ledger=led, slates=[slate], pinned_repo=pinned),
                   RecordingRun(artex_tables()))
