"""Synthetic router fixture: ARTEX extracts (served by the recording fake psql runner of
``..fixtures``), a cost ledger, colony shadow rows, a governor audit and a pinned tree. Free text
carries the marker ``ZQX``. Nothing here is real ARTEX, ledger or proxy data.

Hand-computed join (see tests/test_router_join.py):
  usage 1-7 exact (2 via in+cache_read, 3 via in+cache_read+cache_write), 8 out_ts, 9 ambiguous (two
  ledger rows 2 s either side), 10 none, 11-12 error_ts (11 a GovernorRejection on the downgraded arm B,
  12 a GovernorRejection with no deployment); ledger row "L13" is the one orphan.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..fixtures import MARKER, RecordingRun, write_config, write_pinned
from .pipeline import RouterInputs

T0 = 1797700000.0
ARM_A = "fx-hosted-alpha"
ARM_B = "fx-local-beta"
KEY = "artex-owasp-runner"

WORKER_MAP = '''
[attribution]
offset_min_seconds = 0.0
offset_max_seconds = 1.0
ok_statuses = ["ok"]
[workers]
planner = "planner"
worker = "worker"
compactor = "compactor"
'''


def iso(off: float) -> str:
    return datetime.fromtimestamp(T0 + off, timezone.utc).isoformat()


def _jsonl(rows) -> str:
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


# id, offset, task, worker, status, in, out, cache_read, cache_write
USAGE = [
    (1, 100, "41", "planner", "ok", 1000, 50, 0, 0),
    (2, 200, "41", "worker", "ok", 2000, 60, 500, 40),
    (3, 300, "41", "worker", "ok", 3000, 70, 100, 200),
    (4, 400, "42", "compactor", "ok", 4000, 80, 0, 0),
    (5, 500, "42", "planner", "ok", 1200, 90, 0, 0),
    (6, 600, "42", "worker", "ok", 2200, 100, 0, 0),
    (7, 700, "41", "compactor", "ok", 1300, 110, 0, 0),
    (8, 800, "41", "planner", "ok", 1500, 120, 0, 0),
    (9, 900, "42", "worker", "ok", 500, 130, 0, 0),
    (10, 1000, "42", "planner", "ok", 600, 140, 0, 0),
    (11, 1100, "41", "worker", "error", 0, 0, 0, 0),
    (12, 1200, "42", "worker", "error", 0, 0, 0, 0),
]


def usage_rows() -> list[dict]:
    return [{"id": i, "ts": iso(off), "task_id": t, "exploration_id": int(t) * 10, "worker": w, "status": s,
             "latency_ms": 1000 + i, "input_tokens": a, "output_tokens": b, "cache_read": cr, "cache_write": cw}
            for i, off, t, w, s, a, b, cr, cw in USAGE]


def context_rows() -> list[dict]:
    out = []
    for i, off, t, w, s, a, b, cr, cw in USAGE:
        if i == 10:
            continue
        out.append({"id": 100 + i, "ts": iso(off + 0.002), "task_id": t, "worker": w, "status": s,
                    "tool_count": 3, "message_count": 2 + i, "system_static_bytes": 10 * i,
                    "system_dynamic_bytes": 1, "tools_bytes": 2, "messages_user_bytes": 3,
                    "messages_assistant_bytes": 4, "messages_other_bytes": 5, "tool_result_bytes": 6,
                    "last_message_bytes": 7, "input_tokens": a, "output_tokens": b, "cache_read": cr,
                    "cache_write": cw})
    # same key as usage 1, 6 s away: outside the 5 s window, never used
    out.append(dict(out[0], id=199, ts=iso(106)))
    return out


def led(call_id: str, off: float, deployment: str, *, group: str = "medium-tier", ok: bool = True,
        error_class: str = "", tools: bool = False, prompt: int = 0, completion: int = 0,
        cost: float = 0.0, latency: float = 1.0, key: str = KEY) -> dict:
    return {"call_id": call_id, "ts": T0 + off, "key_alias": key, "group": group, "deployment": deployment,
            "ok": ok, "error_class": error_class, "has_tools": tools, "prompt_tokens": prompt,
            "completion_tokens": completion, "cache_read_tokens": 0, "cache_write_tokens": 0, "cost_usd": cost,
            "latency_s": latency, "stream": True, "empty_response": False,
            "finish_reason": "stop" if ok else "", "session_id": "", "task_class": "", "agent": f"{MARKER} agent"}


def ledger_rows() -> list[dict]:
    return [
        led("L1", 101.0, ARM_A, prompt=1000, completion=50, cost=0.004, latency=2.0),
        led("L2", 200.5, ARM_A, tools=True, prompt=2500, completion=60, cost=0.006, latency=3.0),
        led("L3", 300.4, ARM_A, tools=True, prompt=3300, completion=70, cost=0.007, latency=3.5),
        led("L4", 400.2, ARM_A, prompt=4000, completion=80, cost=0.008, latency=2.5),
        led("L5", 500.3, ARM_B, prompt=1200, completion=90, cost=0.0, latency=6.0),
        led("L6", 600.6, ARM_A, tools=True, prompt=2200, completion=100, cost=0.005, latency=2.2),
        led("L7", 700.1, ARM_B, prompt=1300, completion=110, cost=0.0, latency=7.0),
        led("L8", 801.0, ARM_A, prompt=9999, completion=120, cost=0.003, latency=1.5),
        led("L9a", 902.0, ARM_A, tools=True, prompt=500, completion=130),
        led("L9b", 898.0, ARM_A, tools=True, prompt=500, completion=130),
        led("L11", 1100.5, ARM_B, group="local-tools", ok=False, error_class="GovernorRejection", tools=True),
        led("L12", 1200.2, "", ok=False, error_class="GovernorRejection", tools=True),
        led("L13", 1500.0, ARM_A, prompt=10, completion=999),
        led("L90", 100.5, ARM_A, prompt=1000, completion=50, key="someone-else"),
    ]


def shadow_rows() -> list[dict]:
    rows = []
    for cid in ("L1", "L2", "L3", "L4", "L5", "L6", "L7"):
        rows.append({"kind": "decision", "decision_id": f"d-{cid}", "call_id": cid, "safe_arms": [ARM_A, ARM_B, "cli-fx"],
                     "greedy_arm": ARM_A, "chosen_arm": ARM_A, "propensity": 1.0, "epsilon_reason": "tools",
                     "control_reason": "no_session", "control": True})
    rows.append({"kind": "outcome", "decision_id": "d-L1", "call_id": "L1", "arm": ARM_A, "ok": True})
    return rows


def audit_rows() -> list[dict]:
    def ev(off, kind, data):
        return {"ts": T0 + off, "kind": kind, "data": data, "hash": "0" * 64, "prev": "0" * 64, "seq": int(off)}
    return [ev(1100.3, "downgrade", {"action": "downgrade", "code": "budget_hour_downgrade", "model": "medium-tier"}),
            ev(1150.0, "block", {"code": "concurrency", "model": "local-tools"}),
            ev(1200.1, "block", {"action": "reject", "code": "budget_hour", "model": "medium-tier"})]


def artex_tables() -> dict[str, list[dict]]:
    tu = lambda i, node, t, detail: {"id": i, "exploration_id": 410, "node_id": node, "worker": "worker",  # noqa: E731
                                     "kind": "tool_use", "tool": "read_file", "tool_use_id": f"tu{i}",
                                     "is_error": False, "detail": detail, "call_id": None, "created_at": iso(t)}
    tr = lambda i, use, t, err: {"id": i, "exploration_id": 410, "node_id": None, "worker": "tool",  # noqa: E731
                                 "kind": "tool_result", "tool": None, "tool_use_id": f"tu{use}", "is_error": err,
                                 "detail": f"{MARKER} result", "call_id": None, "created_at": iso(t)}
    return {
        "llm_usage_router": usage_rows(),
        "llm_context": context_rows(),
        "tasks": [{"id": 41, "exploration_id": 410, "status": "running"},
                  {"id": 42, "exploration_id": 420, "status": "running"}],
        "activity": [tu(101, 5101, 200.5, json.dumps({"path": f"{MARKER} a"})), tr(102, 101, 200.6, False),
                     tu(103, 5101, 300.4, json.dumps({"path": f"{MARKER} b"})), tr(104, 103, 300.5, True)],
        "exploration_nodes": [
            {"id": 5001, "exploration_id": 410, "kind": "goal", "state": "met", "origin": "cairn", "owner": None,
             "provenance_activity_id": None, "created_at": iso(0),
             "goal_text": f"G1 | {MARKER} clock | Path: zynq/egress/demo_clock.c:demo_clock_rate"},
            {"id": 5101, "exploration_id": 410, "kind": "intent", "state": "done", "origin": "worker",
             "owner": None, "provenance_activity_id": None, "created_at": iso(0), "goal_text": None},
            {"id": 5201, "exploration_id": 410, "kind": "fact", "state": "confirmed", "origin": "worker",
             "owner": None, "provenance_activity_id": None, "created_at": iso(0), "goal_text": None}],
        "exploration_edges": [{"src_id": 5201, "dst_id": 5101, "rel": "derived_from"},
                              {"src_id": 5201, "dst_id": 5001, "rel": "serves"}],
    }


@dataclass
class RouterFixture:
    root: Path
    config_dir: Path
    data_dir: Path
    inputs: RouterInputs
    runner: RecordingRun


def write_inputs(root: Path, ledger: list[dict] | None = None) -> RouterInputs:
    d = Path(root) / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ledger.jsonl").write_text(_jsonl(ledger if ledger is not None else ledger_rows()) + "{bad json\n",
                                    encoding="utf-8")
    rows = shadow_rows()
    (d / "shadow.jsonl.1").write_text(_jsonl(rows[:3]), encoding="utf-8")
    (d / "shadow.jsonl").write_text(_jsonl(rows[3:]) + "not json\n", encoding="utf-8")
    (d / "audit.jsonl").write_text(_jsonl(audit_rows()), encoding="utf-8")
    return RouterInputs(ledger=d / "ledger.jsonl", shadows=[d / "shadow.jsonl.1", d / "shadow.jsonl"],
                        governor=d / "audit.jsonl", coverage=None, pinned=write_pinned(Path(root) / "pinned"))


def build(root: Path, ledger: list[dict] | None = None, tables: dict | None = None) -> RouterFixture:
    root = Path(root)
    cfg = write_config(root / "config", {"worker_map.toml": WORKER_MAP})
    return RouterFixture(root, cfg, root / "data", write_inputs(root, ledger),
                         RecordingRun(tables if tables is not None else artex_tables()))


# ------------------------------------------------------------------ synthetic dataset rows (policy / OPE tests)

def synth_row(uid: int, ts: float, worker: str, arm: str, *, tools: bool = False, success: int = 1,
              cost: float = 0.0, latency: float = 1.0, ctx: int = 1000, level: int = 0, action: str = "pass",
              task: str = "t1") -> dict:
    from .features import ctx_bucket
    return {"usage_id": uid, "ts": ts, "task_id": task, "worker": worker, "status": "ok",
            "cell": f"artex-{worker}|-", "train_eligible": True, "exclusion": None, "arm": arm,
            "governor_action": action,
            "features": {"has_tools": tools, "ctx_tokens": ctx, "ctx_bucket": ctx_bucket(ctx), "governor_level": level},
            "labels": {"success": success, "cost_usd": cost, "latency_s": latency, "goal_outcome": None,
                       "retried": None}}
