"""The scorecard SQL on a throwaway Postgres: its own cluster in a temporary folder, reached over a unix socket.

Skipped where the Postgres server programs are not installed (Windows). CI's Ubuntu image has them.
Proving mutations, each run and each red here: drop ``WHERE status = 'denied'``, ``WHERE status <> 'ok'``,
``AND state = 'confirmed'``, ``WHERE kind = 'tool_result'``, the ``LIKE 'ARTEX backend listening%'`` filter;
sum input tokens only; ``removed`` from archived_at or deleted_at alone; first or last activity from one table only;
leave report_planning_wait out of the refusals; ending_* read for any state in recall_nodes.sql.
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from mlops.artex_distill.extract_artex import fetch, subprocess_runner
from mlops.artex_distill.recall import ending

BIN = next((p.parent for p in sorted(Path("/usr/lib/postgresql").glob("*/bin/initdb"), reverse=True)),
           Path(shutil.which("initdb") or "/nowhere/initdb").parent)
pytestmark = pytest.mark.skipif(not (BIN / "initdb").is_file(), reason="Postgres server programs not installed")

SCHEMA = """
CREATE TABLE tasks (id bigint, exploration_id bigint, status text, task_mode text, coverage_enabled boolean, goal text,
  archived_at timestamptz, deleted_at timestamptz, created_at timestamptz, completed_at timestamptz);
CREATE TABLE activity (exploration_id bigint, kind text, tool text, is_error boolean, detail text, created_at timestamptz);
CREATE TABLE llm_usage (task_id text, ts timestamptz, status text, input_tokens integer, output_tokens integer);
CREATE TABLE intercept_pending (task_id text, status text);
CREATE TABLE exploration_nodes (id bigint, exploration_id bigint, kind text, state text, payload jsonb,
  created_at timestamptz, completed_at timestamptz);
CREATE TABLE server_logs (created_at timestamptz, text text);

INSERT INTO tasks VALUES (7, 70, 'done', 'goal', false, 'check a.c', NULL, NULL, to_timestamp(90), to_timestamp(200)),
  (8, 80, 'created', 'goal', true, NULL, to_timestamp(95), NULL, to_timestamp(91), NULL),
  (9, 90, 'done', 'goal', false, 'x', NULL, to_timestamp(400), to_timestamp(92), to_timestamp(300));
INSERT INTO activity VALUES (70, 'tool_use', 'Bash', false, 'x', to_timestamp(100)),
  (70, 'tool_result', 'Bash', false, 'x', to_timestamp(101)), (70, 'tool_result', 'Bash', false, 'y', to_timestamp(102)),
  (70, 'tool_result', 'Bash', true, 'boom', to_timestamp(103)),
  (70, 'tool_result', 'prove_goal', true, 'refused: ' || repeat('z', 1000), to_timestamp(210)),
  (70, 'text', NULL, NULL, 'x', to_timestamp(211)),
  (90, 'text', NULL, NULL, 'x', to_timestamp(110)),
  (90, 'tool_result', 'report_planning_wait', true, 'node 5 is not', to_timestamp(115));
INSERT INTO llm_usage VALUES ('7', to_timestamp(99), 'ok', 2000000000, 5), ('7', to_timestamp(120), 'ok', 2000000000, NULL),
  ('7', to_timestamp(121), 'error', NULL, NULL), ('7', to_timestamp(122), 'canceled', 1, 1),
  ('9', to_timestamp(112), 'ok', 3, 4), ('9', to_timestamp(290), 'ok', 0, 0);
INSERT INTO intercept_pending VALUES ('7', 'denied'), ('7', 'approved'), ('7', 'denied'), ('7', 'pending');
INSERT INTO exploration_nodes VALUES
  (1, 70, 'goal', 'met', '{"text": "g"}', to_timestamp(100), NULL),
  (2, 70, 'intent', 'done', '{"summary": "i"}', to_timestamp(101), to_timestamp(105)),
  (3, 70, 'fact', 'confirmed', '{"outcome": "verified", "provenance": "unverified", "text": "f"}', to_timestamp(102), NULL),
  (4, 70, 'fact', 'candidate', '{"outcome": "verified"}', to_timestamp(103), NULL),
  (5, 70, 'finding', 'confirmed', '{}', to_timestamp(104), NULL),
  (6, 70, 'goal', 'inconclusive', '{"text": "h", "reason_class": "tooling_gap", "precondition": "a decoder"}',
   to_timestamp(105), to_timestamp(130)),
  (7, 70, 'goal', 'inconclusive', '{"text": "old"}', to_timestamp(106), NULL),
  (8, 70, 'goal', 'open', '{"text": "k", "reason_class": "tooling_gap", "precondition": "x"}', to_timestamp(107),
   to_timestamp(108));
INSERT INTO server_logs VALUES (to_timestamp(40), 'migrated'), (to_timestamp(52), 'ARTEX backend listening on :8080'),
  (to_timestamp(60), 'the ARTEX backend listening line');
"""


@pytest.fixture(scope="module")
def query():
    folder = Path(tempfile.mkdtemp(prefix="sc-pg-"))            # short: a socket path has a length limit
    env = {k: v for k, v in os.environ.items() if not k.startswith("PG")}

    def tool(name, *args):
        subprocess.run([str(BIN / name), *args], check=True, capture_output=True, timeout=90, env=env)
    psql = [str(BIN / "psql"), "-h", str(folder), "-U", "tester", "-d", "postgres", "-At", "-v", "ON_ERROR_STOP=1", "-f", "-"]
    try:
        tool("initdb", "-D", str(folder / "d"), "-U", "tester", "-A", "trust", "-N")
        # no TCP port: only this folder's socket. Output goes to a file, or pg_ctl's pipe would never close.
        tool("pg_ctl", "-D", str(folder / "d"), "-w", "-l", str(folder / "log"), "-o",
             f"-c listen_addresses='' -k {folder}", "start")
        assert subprocess_runner(psql, SCHEMA.encode(), 60).returncode == 0
        yield lambda table: fetch(subprocess_runner, psql, 60, table)[0]
    finally:
        subprocess.run([str(BIN / "pg_ctl"), "-D", str(folder / "d"), "-m", "immediate", "stop"],
                       capture_output=True, timeout=60, env=env)
        shutil.rmtree(folder, ignore_errors=True)


def test_tasks(query):
    first, second, third = query("scorecard_tasks")
    assert first.pop("now_epoch") > 1.7e9 and second.pop("now_epoch") > 1.7e9
    # deleted, not archived; its first sign of life is an activity and its last one an LLM call
    assert (third["id"], third["removed"], third["first_epoch"], third["last_epoch"]) == (9, True, 110, 290)
    assert first == {"id": 7, "exploration_id": 70, "status": "done", "task_mode": "goal", "coverage_enabled": False,
                     "goal": "check a.c", "removed": False, "created_epoch": 90, "completed_epoch": 200, "first_epoch": 99,
                     "last_epoch": 211, "llm_calls": 4, "llm_failed": 2, "tokens": 4000000007, "denied": 2}
    assert second == {"id": 8, "exploration_id": 80, "status": "created", "task_mode": "goal", "coverage_enabled": True,
                      "goal": None, "removed": True, "created_epoch": 91, "completed_epoch": None, "first_epoch": None,
                      "last_epoch": None, "llm_calls": 0, "llm_failed": 0, "tokens": 0, "denied": 0}


def test_nodes(query):
    def node(i, kind, state, title, at, done=None, outcome=None, provenance=None):
        return {"id": i, "exploration_id": 70, "kind": kind, "state": state, "created_epoch": at, "completed_epoch": done,
                "title": title, "outcome": outcome, "provenance": provenance}
    assert query("scorecard_nodes") == [
        node(1, "goal", "met", "g", 100), node(2, "intent", "done", "i", 101, 105),
        node(3, "fact", "confirmed", None, 102, outcome="verified", provenance="unverified"),
        node(6, "goal", "inconclusive", "h", 105, 130), node(7, "goal", "inconclusive", "old", 106),
        node(8, "goal", "open", "k", 107, 108)]


def test_recall_reads_how_a_goal_ended_and_tolerates_the_absence(query):
    goals = [n for n in query("recall_nodes") if n["kind"] == "goal"]
    assert [(n["id"], n["ending_reason"], n["ending_needs"], n["ended_epoch"]) for n in goals] == [
        (1, None, None, None), (6, "tooling_gap", "a decoder", 130), (7, None, None, None), (8, None, None, None)]
    assert [ending(n) for n in goals] == [
        None, {"reason": "tooling_gap", "needs": "a decoder", "epoch": 130},
        {"reason": "inconclusive_unstated", "needs": "", "epoch": None}, None]


def test_tools(query):
    def tool(name, is_error, refusal, n, x=70):
        return {"exploration_id": x, "tool": name, "is_error": is_error, "refusal": refusal, "n": n}
    assert query("scorecard_tools") == [
        tool("Bash", False, None, 2), tool("Bash", True, None, 1),
        tool("prove_goal", True, "refused: " + "z" * 891, 1),
        tool("report_planning_wait", True, "node 5 is not", 1, 90)]


def test_starts(query):
    assert query("scorecard_starts") == [{"kind": "since", "at": 40}, {"kind": "start", "at": 52}]
