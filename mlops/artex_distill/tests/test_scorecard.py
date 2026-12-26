"""scorecard.py on a synthetic extract and a recording fake Loci that keeps the server's provenance rule.

Proving mutations: every branch named below was changed, the named test went red, the change was reverted.
  * compute: strong proof ignores the outcome; a yields edge to an unconfirmed fact counts; restarts not
    counted; tasks_dead ignores the status or the goals       -> test_task_row_counts, test_a_dead_task_is_counted
  * compute: settle check dropped; completed_epoch ignored    -> test_only_finished_quiet_tasks_get_a_row
  * cli: <data-dir>/inputs/staging not read                   -> test_cli_counts_what_became_of_a_rewrite
  * repeats: any part of the rule dropped                     -> test_repeat_rule
  * task_kind: a stray file name decides                      -> test_task_kind
  * attribute, timeline, inspect_*: each branch               -> the tests under "builds"
  * judge: a task with tokens and no proven goal dropped      -> test_tokens_without_a_proven_goal_count_against_a_build
  * judge: no Holm, no stop at the first miss, no min_samples -> the test_compare_* tests
  * compare: later tasks or a record change a verdict         -> test_a_build_and_kind_is_tested_once
  * compare: every arrival is a new look                      -> test_false_verdict_rate_as_tasks_arrive
  * compare: no limit on looks; builds in the wrong order; outage tasks kept; baseline is just the one before
                                                              -> the tests named after each
  * loop: an expectation read as a result, or registered late -> the test_loop_* tests
  * compare: no skip of a worse build; a response of any action makes it eligible; one accepted measure accepts
    all; the skip ignores the kind; the fallback is just the one before; looks of this pass not skipped
                                                              -> the tests under "worse builds"
  * unanswered_worse, hold_gaps: each branch                  -> the tests under "worse builds"
  * merge, _append_jsonl, _read_jsonl, _good_*                -> the test_history_* and test_damaged_* tests
  * windows, plan, store_args, write                          -> the tests under "Loci"
  * run: files written in a dry run, exit 0 on a failed store, remembered starts or the oldest log row not used,
    no warning                                                -> the test_cli_* tests
The SQL filters are tested in test_scorecard_sql.py.
"""
import copy
import json
import random

import pytest

from mlops.artex_distill import cli, scorecard as S
from mlops.artex_distill.config import CONFIG_DIR
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.extract_artex import RunResult
from mlops.artex_distill.loci_write import LociError

from ._ingest_fx import FakeLoci

INV = "inv-zzz"
A, B = "sha256:" + "a" * 12, "sha256:" + "b" * 12
SECRET = "ZQXTEXT"
CFG = {"settle_seconds": 900, "statuses": ["done", "failed"], "tasks_per_build": 6, "looks": 4, "alpha": 0.05,
       "outage": 0.2, "window_tasks": 3, "window_min_tasks": 2, "resolve_after": 2, "material_change": 0.2,
       "measures": {**{m: {"threshold": 0.5, "min_samples": 10, "reason": f"why {m}"} for m in S.MEASURES},
                    "tasks_dead": {"threshold": 0.5, "min_samples": 2, "reason": "why tasks_dead"},
                    "tool_errors_one_tool": {"threshold": 0.7, "min_samples": 10, "reason": "why one tool"}}}
KIND = "goal:source:plain"


# ------------------------------------------------------------------ fixture

def _node(i, kind, state="done", title=None, at=100.0, done=None, **kw):
    return {"id": i, "exploration_id": 70, "kind": kind, "state": state, "created_epoch": at, "completed_epoch": done,
            "title": title, "outcome": None, "provenance": None, **kw}


def _fact(i, outcome, provenance):
    return _node(i, "fact", "confirmed", outcome=outcome, provenance=provenance)


def _task(i, x, status="done", **kw):
    return {"id": i, "exploration_id": x, "status": status, "task_mode": "goal", "coverage_enabled": False,
            "goal": f"check the ring in src/ring.c\nand {SECRET}", "removed": False, "created_epoch": 90, "completed_epoch": 200.0, "first_epoch": 100.0, "last_epoch": 210.5,
            "now_epoch": 5000.0, "llm_calls": 20, "llm_failed": 3, "tokens": 700, "denied": 2, **kw}


def tables():
    return {
        "scorecard_tasks": [
            _task(7, 70), _task(8, 80, status="created"), _task(9, 90, first_epoch=None, last_epoch=None),
            _task(10, 100, now_epoch=1110.0)],
        "scorecard_nodes": [
            _node(1, "goal", "met", f"{SECRET} is the ring in src/ring.c full"),
            _node(2, "goal", "met", "is the clock in src/clock.c right"),
            _node(3, "goal", "open", "is the lane mapped"),
            _node(10, "intent", title="serves goal #1: read src/ring.c", at=100.0, done=110.0),
            _node(11, "intent", title="serves goal #1 (G1): print line 4 of ring.c", at=120.0, done=121.0),
            _node(12, "intent", title="serves goal #2: re-verify the clock", at=120.0, done=121.0),
            _node(13, "intent", title="serves goal #1: read ring.c and lane.c", at=120.0, done=121.0),
            _node(14, "intent", title="serves goals #1 and #2: re\u2011run it", at=130.0, done=131.0),
            _node(15, "intent", title="serves goal #3: read ring.c, unlike goal text 1", at=130.0, done=131.0),
            _node(16, "intent", title="serves goal #1: read ring.c", at=105.0, done=106.0),
            _node(17, "intent", title="serves goal #3: read lane.c", at=120.0, done=125.0),
            _node(18, "intent", title="serves goal #3: re-read lane.c", at=140.0, done=141.0),
            _fact(20, "verified", "recorded_activity"), _fact(21, "incomplete", "recorded_activity"),
            _fact(22, "verified", "unverified"), _fact(23, None, None)],
        "exploration_edges": [
            {"src_id": 20, "dst_id": 1, "rel": "proves"}, {"src_id": 21, "dst_id": 2, "rel": "proves"},
            {"src_id": 22, "dst_id": 2, "rel": "spawns"}, {"src_id": 10, "dst_id": 20, "rel": "yields"},
            {"src_id": 17, "dst_id": 24, "rel": "yields"}],         # 24 is not among the confirmed facts
        "scorecard_tools": [
            {"exploration_id": 70, "tool": "Bash", "is_error": False, "refusal": None, "n": 6},
            {"exploration_id": 70, "tool": "Bash", "is_error": True, "refusal": None, "n": 1},
            {"exploration_id": 70, "tool": f"run {SECRET}", "is_error": True, "refusal": None, "n": 1},
            {"exploration_id": 70, "tool": "prove_goal", "is_error": False, "refusal": None, "n": 2},
            {"exploration_id": 70, "tool": "prove_goal", "is_error": True, "n": 3,
             "refusal": f"prove_goal refused: fact 4 is unverified (evidence does not quote any line {SECRET}"},
            {"exploration_id": 70, "tool": "report_planning_wait", "is_error": True, "n": 1,
             "refusal": "node 6 is not a scheduled, paused, or evidenced blocked prerequisite"}],
        "scorecard_starts": [{"kind": "since", "at": 10.0}, {"kind": "start", "at": 52.0}],
    }


def row(task, build=A, finished=None, kind=KIND, state="attributed", tools=None, **m):
    """A finished-task row; a measure not named has no samples."""
    return {"schema": S.SCHEMA, "task": task, "created": 90, "finished": float(finished or task), "status": "done",
            "kind": kind, "build_state": state, "build": build if state == "attributed" else None, "restarts": 0,
            "m": {n: list(m.get(n, (0, 0))) for n in S.MEASURES}, "tools": tools or {}, "refused": {}}


class Loci(FakeLoci):
    """Adds what the live server enforces: deterministic_derived needs derived_from of stored findings, any
    derived_from must exist, and a resolution carries its time. ``down`` names measures whose store fails."""

    down: tuple = ()
    clock = "2026-12-21T00:01:00+00:00"

    def store(self, **kw):
        known = {f["id"] for f in self.findings if isinstance(f, dict) and "id" in f}
        parents = list(kw.get("derived_from") or [])
        if kw["metadata"]["measure"] in self.down or not set(parents) <= known or \
                (kw["evidence_provenance_tier"] == "deterministic_derived" and not parents):
            self.calls.append(("refused", kw["metadata"]["measure"]))
            raise LociError("loci investigation_store: error response")
        return super().store(**kw)

    def resolve(self, inv, fid, resolution, note):
        super().resolve(inv, fid, resolution, note)
        if not self.drop_resolves:
            self.updates[-1]["ts"] = self.clock

    def person(self, fid, how):
        if how == "retracted":
            self.retractions.append({"finding_id": fid, "active": True})
        else:
            self.updates.append({"record_type": "resolution", "finding_id": fid, "resolution": how,
                                 "note": "not a problem", "ts": self.clock})


def sync(fake, rows, cfg=CFG):
    acts, state = S.plan(rows, cfg, fake.export(INV))
    return S.write(fake, acts, cfg, INV, {A: "alpha"}), state


def repeat_rows(*bad, start=1):
    """One task per value: ``bad`` of 10 intents repeat work."""
    return [row(start + i, intents_repeat=(b, 10)) for i, b in enumerate(bad)]


NOTHING = {"open": 0, "supersede": 0, "resolve": 0, "reconcile": 0, "failed": 0}


# ------------------------------------------------------------------ measures

def test_task_row_counts():
    rows, _ = S.compute(tables(), CFG, [(50.0, A)], 10.0)
    r = next(r for r in rows if r["task"] == 7)
    assert r["m"] == {
        "tasks_dead": [0, 1], "goals_not_met": [1, 3], "goals_weak_proof": [1, 2], "facts_unrecorded": [2, 4], "intents_repeat": [2, 9],
        "tool_errors": [6, 14], "prove_goal_refused": [3, 5], "planning_wait_refused": [1, 1],
        "llm_failed": [3, 20], "tokens_per_proven_goal": [700, 1], "guard_denied": [2, 14]}
    assert r["tools"] == {"Bash": [1, 7], "other": [1, 1], "prove_goal": [3, 5], "report_planning_wait": [1, 1]}
    assert r["refused"] == {"prove_goal": {"evidence_not_quoted": 3}, "report_planning_wait": {"not_a_prerequisite": 1}}
    assert (r["kind"], r["finished"], r["build_state"], r["build"], r["restarts"]) == (KIND, 210.5, "attributed", A, 0)
    assert SECRET not in json.dumps(rows)
    # 100 is the start before its first activity; 150 and 210.5 are restarts while it ran; 211 is after it
    starts = [(100.0, A), (150.0, A), (210.5, A), (211.0, A)]
    assert S.compute(tables(), CFG, starts, 10.0)[0][0]["restarts"] == 2


def test_inconclusive_goals_have_their_own_count():
    def one(state):
        tb = tables()
        tb["scorecard_nodes"][2]["state"] = state
        return S.compute(tb, CFG, [], None)[0][0]
    was, now = one("open"), one("inconclusive")
    assert (was["m"]["goals_not_met"], "goals_inconclusive" in was) == ([1, 3], False)
    assert (now["m"]["goals_not_met"], now["goals_inconclusive"]) == ([0, 2], 1)
    assert {k: v for k, v in now["m"].items() if k != "goals_not_met"} == {
        k: v for k, v in was["m"].items() if k != "goals_not_met"}                 # its tokens and calls still count
    assert [S.aggregate(r)["goals_inconclusive"] for r in ([was], [was, now, now])] == [0, 2]
    assert S._good_row(was) and S._good_row(now)
    assert not any(S._good_row(dict(now, goals_inconclusive=n)) for n in (0, "1", True))
    idle = dict(row(7, tasks_dead=(1, 1)), status="failed")
    assert S._empty(idle) and not S._empty(dict(idle, goals_inconclusive=1))


def test_a_dead_task_is_counted():
    def dead(status, goals):
        tb = tables()
        tb["scorecard_tasks"] = [_task(7, 70, status=status)]
        tb["scorecard_nodes"] = [n for n in tb["scorecard_nodes"] if goals or n["kind"] != "goal"]
        return S.compute(tb, CFG, [], 10.0)[0][0]
    got = [dead(*a) for a in (("done", True), ("failed", True), ("done", False))]
    assert [r["m"]["tasks_dead"] for r in got] == [[0, 1], [1, 1], [1, 1]]
    assert [r["kind"] for r in got] == [KIND] * 3               # the kind does not depend on what the build did


def test_a_task_that_failed_before_any_activity_is_dead():
    def one(**kw):
        tb = tables()
        tb["scorecard_tasks"] = [_task(9, 90, first_epoch=None, last_epoch=None, llm_calls=0, llm_failed=0, tokens=0,
                                       **{"denied": 0, **kw})]
        return S.compute(tb, CFG, [(50.0, A), (150.0, B)], 10.0)
    (r,), states = one(status="failed")                         # closed at 200, created at 90
    assert (r["m"]["tasks_dead"], r["finished"], r["build"], r["restarts"], states) == ([1, 1], 200.0, B, 0, {"finished": 1})
    assert S._good_row(r)
    (r,), _ = one(status="failed", completed_epoch=None)
    assert (r["m"]["tasks_dead"], r["finished"], r["build_state"], r["build"]) == ([1, 1], 90, "unattributed", None)
    assert one(status="failed", now_epoch=1099.5) == ([], {"settling": 1})
    assert one(status="done") == ([], {"never_ran": 1})


def test_only_finished_quiet_tasks_get_a_row():
    tb = tables()
    rows, states = S.compute(tb, CFG, [], 10.0)
    assert [r["task"] for r in rows] == [7]                    # task 10 was last active 899.5 s ago
    assert states == {"finished": 1, "not_finished": 1, "never_ran": 1, "settling": 1}
    tb["scorecard_tasks"][3]["now_epoch"] = 1110.5
    assert [r["task"] for r in S.compute(tb, CFG, [], 10.0)[0]] == [7, 10]
    tb["scorecard_tasks"][3]["completed_epoch"] = 211.0        # closed after its last activity
    assert [r["task"] for r in S.compute(tb, CFG, [], 10.0)[0]] == [7]
    tb["scorecard_tasks"][3]["now_epoch"] = 1111.0
    assert [(r["task"], r["finished"]) for r in S.compute(tb, CFG, [], 10.0)[0]] == [(7, 210.5), (10, 211.0)]


def test_repeat_rule():
    nodes = [n for n in tables()["scorecard_nodes"] if n["kind"] == "intent"]
    # 11 names a file intent 10 read for goal 1; 14 says so. Not: 12 (first on its goal), 13 (a new file),
    # 15 (another goal), 16 (intent 10 was still running), 18 (intent 17 produced nothing)
    assert S.repeats(nodes, {1, 2, 3}, {10}) == {11, 14}
    # intent 17 did produce a fact: reading its file again for the same goal is a repeat
    assert S.repeats(nodes, {1, 2, 3}, {10, 17}) == {11, 14, 18}


@pytest.mark.parametrize("text, want", [
    ("serves goal #12: see fact #3", {12}), ("Serves goals #12 (G1), #3 (G2) and #40: x", {12, 3, 40}),
    ("serves goal #12 and goal #3: x", {12, 3}), ("look at #12", set()), ("serves goal #99: x", set())])
def test_goals_named(text, want):
    assert S.goals_named(text, {3, 12, 40}) == want


@pytest.mark.parametrize("text, want", [
    ("x (the quoted tool output also appears in the input of an earlier tool call of this task", "evidence_from_own_input"),
    ("fact 1 is unverified (evidence does not quote any line of this intent's", "evidence_not_quoted"),
    ("(evidence is missing or too short to quote", "evidence_missing"),
    ("(a line of the evidence is not in the recorded tool_result that holds", "evidence_mixed"),
    ("source \"target_response\": its content comes from the target, which could", "target_sourced"),
    ("fact 1 has provenance \"unverified\": an unverified fact cannot justify waiting.", "unverified_fact"),
    ("node 5 is not a scheduled, paused, or evidenced blocked prerequisite", "not_a_prerequisite"),
    ("evidence_id must be a fact/finding node of this task", "not_in_task"),
    ("Error: invalid tool input: input is not valid JSON", "invalid_input"),
    ("a sentence ARTEX has not used before", "other"), (None, "other")])
def test_refusal_classes(text, want):
    assert S.refusal_class(text) == want


@pytest.mark.parametrize("text, want", [
    ("a in x/y.c\nb in z.py\n\nc", "goal:source:plain"), ("q of heb.bin\nFUN_1c in a.c\nz.py", "goal:binary:plain"),
    ("a.bin\nb.c", "goal:varied:plain"), ("what\nwhy", "goal:free:plain"), ("", "goal:free:plain"), (None, "goal:free:plain"),
    ("a.c\n" + "x\n" * 4, "goal:source:plain"), ("a.c\n" + "x\n" * 5, "goal:free:plain")])    # 1 of 5, 1 of 6
def test_task_kind(text, want):
    assert S.task_kind({"task_mode": "goal", "coverage_enabled": False, "goal": text}) == want


def test_task_kind_keeps_modes_apart():
    assert S.task_kind({"task_mode": "goal", "coverage_enabled": True, "goal": "x.c"}) == "goal:source:coverage"
    assert S.task_kind({"task_mode": f"a {SECRET}", "coverage_enabled": False, "goal": "x.c"}) == "other:source:plain"


# ------------------------------------------------------------------ builds

@pytest.mark.parametrize("begin, end, starts, since, want", [
    (60.0, 90.0, [(50.0, A), (100.0, B)], 0.0, ("attributed", A)),
    (60.0, 100.0, [(50.0, A), (100.0, B)], 0.0, ("mixed", None)),
    (60.0, 200.0, [(50.0, A), (100.0, B), (150.0, None)], 0.0, ("mixed", None)),
    (60.0, 200.0, [(50.0, A), (100.0, A)], 0.0, ("attributed", A)),             # a restart of the same image
    (60.0, 200.0, [(50.0, A), (100.0, None)], 0.0, ("unattributed", None)),
    (100.0, 200.0, [(50.0, A), (100.0, None)], 0.0, ("unattributed", None)),
    (40.0, 45.0, [(50.0, A)], 0.0, ("unattributed", None)),                     # before the first known start
    (60.0, 90.0, [(50.0, A)], 61.0, ("unattributed", None)),                    # the log may have lost a start
    (60.0, 90.0, [(50.0, A)], None, ("unattributed", None))])
def test_attribution(begin, end, starts, since, want):
    assert S.attribute(begin, end, starts, since) == want


def test_timeline_matches_labels_to_log_lines():
    # 100: container start 4 s before its line. 300: no label. 500: labelled, no line (another log format).
    assert S.timeline([104.0, 300.0], [(100.0, A), (500.0, B)]) == [(104.0, A), (300.0, None), (500.0, B)]
    # B came up at 700 and never listened; A was put back at 760 and did
    assert S.timeline([762.0], [(700.0, B), (760.0, A)]) == [(700.0, B), (762.0, A)]
    # one start recorded twice, with one image and with two
    assert S.timeline([104.0], [(100.0, A), (100.25, A)]) == [(104.0, A)]
    assert S.timeline([104.0], [(100.0, A), (100.25, B)]) == [(104.0, None)]


def test_shipped_builds_file():
    labels, names = S.load_builds(CONFIG_DIR / "scorecard_builds.toml")
    by_start = dict(labels)
    # the three starts around the WSL restart, 18:13:34Z, 18:16:47Z and 18:21:00Z; none is given for 16:58:01Z
    assert [by_start[s] for s in (1797876814.0, 1797877007.0, 1797877260.0)] == ["sha256:65b933161e7a"] * 3
    assert not [s for s in by_start if 1797872160 < s < 1797872300]
    logged = [1797872281.409789, 1797876814.94277, 1797877007.89755, 1797877260.159317]
    assert [i for s, i in S.timeline(logged, labels) if s in logged] == [None, *["sha256:65b933161e7a"] * 3]
    # 2026-12-21T01:08:49Z, the move to batch 96f3c0c, and the start before it
    assert by_start[1797815329.0] == "sha256:1f7de0bdebfd"
    assert by_start[1797814414.0] == "sha256:6eb9b68ce019"
    assert by_start[1797872310.0] == "sha256:65b933161e7a"     # 2026-12-21T16:58:30Z
    assert (names["sha256:1f7de0bdebfd"], names["sha256:6eb9b68ce019"]) == ("batch-96f3c0c", "pre-batch")
    assert [r for r in S.load_responses(CONFIG_DIR / "scorecard_builds.toml") if r["build"] not in names] == []
    got = [(names[c["build"]], c["measure"], c["expect"]) for c in S.load_changes(CONFIG_DIR / "scorecard_builds.toml")]
    assert got[:3] == [("batch-cdc3a88", "facts_unrecorded", "lower"), ("batch-cdc3a88", "intents_repeat", "lower"),
                       ("batch-cdc3a88", "prove_goal_refused", "lower")]


def test_inspect_panel():
    calls = []

    def runner(argv, stdin, timeout_s, out=b"2026-12-21T01:08:49.254232933Z sha256:" + b"c" * 64 + b"\n", rc=0):
        calls.append(argv)
        return RunResult(rc, out, b"")
    assert S.inspect_panel(runner, "Deb", "panel-1", 5) == (1797815329.254232, "sha256:" + "c" * 12)
    assert calls == [["wsl", "-d", "Deb", "-e", "docker", "inspect", "--format",
                      "{{.State.StartedAt}} {{.Image}}", "panel-1"]]
    assert S.inspect_panel(lambda *a: runner(*a, rc=1), "Deb", "panel-1", 5) is None
    assert S.inspect_panel(lambda *a: runner(*a, out=b"garbage"), "Deb", "panel-1", 5) is None
    assert S.inspect_panel(too_slow, "Deb", "panel-1", 5) is None


def too_slow(argv, stdin, timeout_s):
    raise ArtexDistillError("psql timed out after 5s")          # what subprocess_runner does


def test_inspect_worker():
    calls = []

    def runner(argv, stdin, timeout_s, out=b"sha256:" + b"d" * 64 + b"\n", rc=0):
        calls.append(argv)
        return RunResult(rc, out, b"")
    assert S.inspect_worker(runner, "Deb", "worker:x", 5) == "sha256:" + "d" * 12
    assert calls == [["wsl", "-d", "Deb", "-e", "docker", "image", "inspect", "--format", "{{.Id}}", "worker:x"]]
    assert S.inspect_worker(lambda *a: runner(*a, rc=1), "Deb", "worker:x", 5) is None
    assert S.inspect_worker(lambda *a: runner(*a, out=b""), "Deb", "worker:x", 5) is None
    assert S.inspect_worker(too_slow, "Deb", "worker:x", 5) is None


# ------------------------------------------------------------------ comparison

def _sides(old, new, n_old=6, n_new=6, of=20, measure="tool_errors", **kw):
    return [row(i, A, **{measure: (old + i % 2, of)}, **kw) for i in range(1, n_old + 1)] + \
           [row(100 + i, B, **{measure: (new + i % 2, of)}, **kw) for i in range(1, n_new + 1)]


def _look(rows, cfg=CFG, kind=KIND, order=(A, B), records=()):
    (c,) = [c for c in S.compare(rows, cfg, order, records) if c["kind"] == kind]
    return c


def _verdict(rows, cfg=CFG, measure="tool_errors"):
    return _look(rows, cfg)["measures"][measure]


@pytest.mark.parametrize("old, new, verdict", [(15, 2, S.BETTER), (2, 15, S.WORSE), (8, 8, "no_difference_shown")])
def test_compare_calls_a_large_change(old, new, verdict):
    got = _verdict(_sides(old, new))
    assert (got["verdict"], got["old"], got["new"]) == (verdict, (old + .5) / 20, (new + .5) / 20)
    assert got["p"] == (1.0 if old == new else round(2 / 924, 6))
    assert (S.BETTER, S.WORSE) == ("better_with_new_build", "worse_with_new_build")


def test_compare_needs_enough_tasks():
    assert _verdict(_sides(15, 2, n_new=5)) == {"verdict": "not_enough_data", "tasks": [6, 5], "samples": [120, 100]}
    assert _verdict(_sides(15, 2, n_old=5)) == {"verdict": "not_enough_data", "tasks": [5, 6], "samples": [100, 120]}
    assert [_look(_sides(15, 2, n_new=n))["state"] for n in (5, 6)] == ["waiting", "judged"]


def test_compare_needs_enough_samples():
    cfg = copy.deepcopy(CFG)
    cfg["measures"]["tool_errors"]["min_samples"] = 121
    assert _verdict(_sides(15, 2), cfg) == {"verdict": "not_enough_data", "tasks": [6, 6], "samples": [120, 120]}
    cfg["measures"]["tool_errors"]["min_samples"] = 120
    assert _verdict(_sides(15, 2), cfg)["verdict"] == S.BETTER


def test_compare_corrects_for_the_number_of_measures():
    pairs_old, pairs_new = [9, 9, 9, 9, 9, 3], [2, 2, 2, 2, 2, 9]
    one = [row(i, A, tool_errors=(b, 20)) for i, b in enumerate(pairs_old)] + \
          [row(10 + i, B, tool_errors=(b, 20)) for i, b in enumerate(pairs_new)]
    a, b = ([(x, 20) for x in side] for side in (pairs_old, pairs_new))
    p = S.permutation_p(a, b)
    assert 0.0125 < p < 0.125                                  # so 8 * p below is a legal alpha
    cfg = dict(CFG, alpha=4 * p)                                # four looks: p is just enough for one measure
    assert _verdict(one, cfg)["verdict"] == S.BETTER
    assert _verdict(one, dict(cfg, looks=5))["verdict"] == "no_difference_shown"
    two = copy.deepcopy(one)
    for i, r in enumerate(two):
        r["m"]["goals_not_met"] = [5 + i % 2, 20]
    assert _verdict(two, cfg)["verdict"] == "no_difference_shown"
    assert _verdict(two, dict(cfg, alpha=8 * p))["verdict"] == S.BETTER
    # two measures with the same p, over the limit of the first step and under that of the second: neither
    for r in two:
        r["m"]["goals_not_met"] = list(r["m"]["tool_errors"])
    got = _look(two, dict(cfg, alpha=6 * p))["measures"]
    assert [got[m]["verdict"] for m in ("goals_not_met", "tool_errors")] == ["no_difference_shown"] * 2


def test_compare_holm_relaxes_after_the_first_measure():
    rows = _sides(15, 2, measure="goals_not_met")               # p 0.002, the smallest there is
    for r, b in zip(rows, [9, 9, 9, 9, 9, 3, 2, 2, 2, 2, 2, 9]):
        r["m"]["tool_errors"] = [b, 20]
    p = _verdict(rows)["p"]
    got = _look(rows, dict(CFG, alpha=6 * p))["measures"]       # its limit: 0.75 p as one of two, 1.5 p as the last
    assert [got[m]["verdict"] for m in ("goals_not_met", "tool_errors")] == [S.BETTER, S.BETTER]


def test_one_task_with_samples_is_no_side():
    rows = _sides(15, 2)
    for r in rows[7:]:
        r["m"]["tool_errors"] = [0, 0]
    assert _verdict(rows) == {"verdict": "not_enough_data", "tasks": [6, 1], "samples": [120, 20]}
    rows[7]["m"]["tool_errors"] = [2, 20]
    assert _verdict(rows)["verdict"] == "no_difference_shown"


def test_a_look_short_of_samples_is_final():
    rows = _sides(15, 2)
    for r in rows[6:]:
        r["m"]["tool_errors"] = [0, 1]                          # 6 samples, 10 needed
    look = _look(rows)
    assert (look["state"], look["measures"]["tool_errors"]["verdict"]) == ("judged", "not_enough_data")
    more = [*rows, *(row(200 + i, B, tool_errors=(2, 20)) for i in range(9))]
    assert _look(more, records=[_record(look)]) == dict(look, recorded=True)
    assert _look(more) == look


def test_compare_leaves_out_other_kinds_and_mixed_tasks():
    rows = _sides(15, 2, n_new=5)
    assert _verdict([*rows, row(200, B, tool_errors=(2, 20))])["verdict"] == S.BETTER
    assert _verdict([*rows, row(200, state="mixed", tool_errors=(2, 20))])["verdict"] == "not_enough_data"
    got = S.compare([*rows, row(200, B, kind="goal:binary:plain", tool_errors=(2, 20))], CFG, [A, B])
    assert [(c["kind"], [len(t) for t in c["tasks"]], c["state"]) for c in got] == [
        ("all", [6, 6], "judged"), ("goal:binary:plain", [0, 1], "waiting"), (KIND, [6, 5], "waiting")]


def test_tokens_without_a_proven_goal_count_against_a_build():
    good = [row(i, A, tokens_per_proven_goal=(4_000_000, 4)) for i in range(6)]
    # the task with a proven goal is cheap; the five that proved nothing, as live task 17, are not
    bad = [row(10 + i, B, tokens_per_proven_goal=(8_979_552, 0)) for i in range(5)]
    got = _verdict([*good, *bad, row(20, B, tokens_per_proven_goal=(1_500_000, 2))], measure="tokens_per_proven_goal")
    assert got == {"verdict": S.WORSE, "tasks": [6, 6], "samples": [24, 2], "old": 1e6, "new": 23198880.0,
                   "p": round(2 / 924, 6)}
    got = _verdict([*good, *bad, row(20, B, tokens_per_proven_goal=(8_979_552, 0))], measure="tokens_per_proven_goal")
    assert (got["verdict"], got["samples"], got["new"]) == (S.WORSE, [24, 0], None)
    # a task with neither tokens nor goals is no sample
    got = _verdict([*good, *bad, row(20, B)], measure="tokens_per_proven_goal")
    assert got["tasks"] == [6, 5]


def test_dead_tasks_are_compared_across_kinds():
    old = [row(i, A, kind=f"k{i % 3}", tasks_dead=(0, 1), llm_failed=(1, 50)) for i in range(6)]
    new = [row(10 + i, B, kind=f"n{i % 3}", tasks_dead=(1, 1), llm_failed=(4, 4)) for i in range(6)]
    got = _look([*old, *new], kind="all")
    assert got["tasks"] == [[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]]          # outage tasks included
    assert {m: v["verdict"] for m, v in got["measures"].items()} == {"tasks_dead": S.WORSE, "llm_failed": S.WORSE}
    same = [dict(r, build=B, task=20 + r["task"], finished=20.0 + r["task"]) for r in old]
    got = _look([*old, *same], kind="all")
    assert {m: v["verdict"] for m, v in got["measures"].items()} == dict.fromkeys(S.ACROSS, "no_difference_shown")


def test_outage_tasks_count_only_for_the_two_measures_across_kinds():
    rows = _sides(15, 2)
    assert _look(rows)["state"] == "judged"
    rows[-1]["m"]["llm_failed"] = [20, 100]                     # at the limit
    assert _look(rows)["state"] == "judged"
    rows[-1]["m"]["llm_failed"] = [21, 100]
    got = _look(rows)
    assert (got["state"], got["tasks"][1]) == ("waiting", [101, 102, 103, 104, 105])


def _record(look):
    return {k: v for k, v in look.items() if k not in ("state", "recorded")}


def test_a_build_and_kind_is_tested_once():
    rows = _sides(15, 2)
    first = _look(rows)
    assert (first["state"], first["recorded"], first["filled"]) == ("judged", False, 106.0)
    more = [*rows, *(row(200 + i, B, tool_errors=(20, 20)) for i in range(20))]
    assert _look(more) == first                                 # later tasks are not looked at
    # the record stands even when the first tasks now read differently
    changed = [*rows[:6], *(row(100 + i, B, tool_errors=(20, 20)) for i in range(1, 7))]
    assert _verdict(changed)["verdict"] == S.WORSE
    assert _look(changed, records=[_record(first)]) == dict(first, recorded=True)
    # and the first record of two counts
    assert _look(changed, records=[_record(first), _record(_look(changed))]) == dict(first, recorded=True)


def test_a_build_gets_no_more_looks_than_configured():
    rows = [r for n, k in enumerate(("k3", "k1", "k2")) for r in [
        *(row(10 * n + i, A, kind=k, tool_errors=(15 + i % 2, 20)) for i in range(6)),
        *(row(100 + 10 * n + i, B, kind=k, tool_errors=(2 + i % 2, 20)) for i in range(6))]]
    rows.sort(key=lambda r: r["finished"])

    def states(looks, records=()):
        return {c["kind"]: (c["state"], c["measures"].get("tool_errors", {}).get("verdict"))
                for c in S.compare(rows, dict(CFG, looks=looks), [A, B], records)}
    yes, no = ("judged", S.BETTER), ("no_look_left", "not_enough_data")
    assert states(4) == {"all": ("judged", None), "k1": yes, "k2": yes, "k3": yes}
    assert states(3) == {"all": ("judged", None), "k3": yes, "k1": yes, "k2": no}      # the first two filled
    k2 = _record(_look(rows, kind="k2"))
    assert states(3, [k2]) == {"all": ("judged", None), "k3": yes, "k1": no, "k2": yes}
    assert states(1) == {"all": ("judged", None), "k1": no, "k2": no, "k3": no}
    # neither the look across all kinds nor a look of another build uses one up
    every = _record(_look(rows, kind="all"))
    assert states(3, [every]) == states(3)
    other = [dict(k2, new="sha256:" + "c" * 12, kind=f"o{i}") for i in range(3)]
    got = {c["kind"]: c["state"] for c in S.compare(rows, dict(CFG, looks=3), [A, B], other) if c["new"] == B}
    assert got == {"all": "judged", "k3": "judged", "k1": "judged", "k2": "no_look_left"}


def test_builds_are_compared_in_the_order_they_started():
    rows = _sides(15, 2)
    got = _look(rows, order=(B, A))
    assert (got["old"], got["new"], got["measures"]["tool_errors"]["verdict"]) == (B, A, S.WORSE)
    got = _look(rows, order=())                                 # known from the history only: by first task
    assert (got["old"], got["new"], got["measures"]["tool_errors"]["verdict"]) == (A, B, S.BETTER)
    got = _look(rows, order=(A,))                               # ... and older than any build with a known start
    assert (got["old"], got["new"]) == (B, A)


def test_the_baseline_is_the_latest_build_with_enough_tasks():
    C = "sha256:" + "c" * 12
    rows = [*_sides(15, 2, n_new=2), *(row(200 + i, C, tool_errors=(2 + i % 2, 20)) for i in range(6))]
    got = {(c["old"], c["new"]): c["state"] for c in S.compare(rows, CFG, [A, B, C]) if c["kind"] == KIND}
    assert got == {(A, B): "waiting", (A, C): "judged"}
    rows += [row(150 + i, B, tool_errors=(2, 20)) for i in range(4)]
    rows.sort(key=lambda r: r["finished"])
    got = {(c["old"], c["new"]): c["state"] for c in S.compare(rows, CFG, [A, B, C]) if c["kind"] == KIND}
    assert got == {(A, B): "judged", (B, C): "judged"}


def test_false_verdict_rate_as_tasks_arrive():
    """1000 pairs of equal builds with tasks of very unequal size, compared again after every new task."""
    cfg = dict(CFG, tasks_per_build=5, alpha=0.4, looks=4)      # so 0.1 for this one look
    rng, wrong = random.Random(11), 0

    def tasks(build, start, n):
        for i in range(n):
            of = rng.choice([4, 10, 40, 200])
            yield row(start + i, build, tool_errors=(rng.randint(of // 4, 3 * of // 4), of))
    for _ in range(1000):
        old, new, records = list(tasks(A, 0, 8)), list(tasks(B, 100, 12)), []
        for n in range(4, 13):
            look = _look([*old, *new[:n]], cfg, records=records)
            if look["state"] == "judged" and not look["recorded"]:
                records.append(_record(look))
        assert len(records) == 1
        wrong += records[0]["measures"]["tool_errors"]["verdict"] in (S.BETTER, S.WORSE)
    assert wrong == 91  # at 0.1 about 100 are expected


def test_permutation_p_is_deterministic_past_the_exact_limit():
    a, b = [(9, 20)] * 12, [(2, 20)] * 12                      # 2.7 million splits: sampled, not enumerated
    assert S.permutation_p(a, b) == 1 / (1 + S.MAX_SPLITS)
    assert S.permutation_p(a, a) == 1.0


def test_permutation_p_with_nothing_in_the_second_number():
    # of the 6 splits, 2 separate the tasks that proved a goal from those that did not
    assert S.permutation_p([(5, 0), (5, 0)], [(5, 1), (5, 1)]) == 2 / 6
    assert S.permutation_p([(5, 0), (5, 1)], [(5, 0), (5, 1)]) == 1.0
    assert S.permutation_p([(0, 5), (0, 5)], [(0, 9), (0, 1)]) == 1.0


def test_larger_tasks_alone_are_no_change():
    """Equal rates, but one build gets tasks four times as large: of 200 pairs at most 20 may reach p <= 0.1."""
    def called(old, new):
        rng, hits = random.Random(3), 0
        for _ in range(200):
            a, b = ([(round(of * rng.uniform(lo, lo + 0.5)), of) for _ in range(5)] for of, lo in (old, new))
            hits += S.permutation_p(a, b) <= 0.1
        return hits
    assert called((20, 0.25), (80, 0.25)) == 6
    assert called((20, 0.5), (80, 0.0)) == 190                 # the twin: half the rate is found


# ------------------------------------------------------------------ worse builds are no baseline

C, D = "sha256:" + "c" * 12, "sha256:" + "d" * 12
BIN = "goal:binary:plain"
NAMES = {A: "alpha", B: "beta", C: "gamma"}


def _builds(a=2, b=15, c=15, kind=KIND, start=0, counts=(6, 6, 6), measure="tool_errors"):
    """Builds A, B, C in turn; by default B is worse than A and C equals B."""
    return [row(start + 100 * n + i, build, kind=kind, **{measure: (bad + i % 2, 20)})
            for n, (build, bad, count) in enumerate(zip((A, B, C), (a, b, c), counts)) for i in range(count)]


def _response(build=B, action="accepted", kind=KIND, measure="tool_errors"):
    return {"build": build, "measure": measure, "kind": kind, "action": action, "ref": "PR 1", "why": "w", "at": 1.0}


def _against(looks, new=C, kind=KIND, measure="tool_errors"):
    (c,) = [c for c in looks if c["new"] == new and c["kind"] == kind]
    return c["old"], c["state"], c["measures"][measure]["verdict"]


def _taken(new, verdict=S.WORSE, old=D, kind=KIND):
    """A recorded look."""
    return {"schema": S.SCHEMA, "kind": kind, "old": old, "new": new, "filled": 1.0,
            "measures": {"tool_errors": {"verdict": verdict}}}


def test_a_worse_build_is_not_the_next_baseline():
    looks = S.compare(_builds(), CFG, [A, B, C])
    assert _against(looks, B) == (A, "judged", S.WORSE)
    assert _against(looks) == (A, "judged", S.WORSE)            # not (B, no difference): B does not become the norm
    accepted = S.compare(_builds(), CFG, [A, B, C], responses=[_response()])
    assert _against(accepted) == (B, "judged", "no_difference_shown")
    assert _against(accepted, B) == (A, "judged", S.WORSE)


@pytest.mark.parametrize("action", ["reverted", "fixed_forward"])
def test_only_accepted_makes_a_worse_build_a_baseline(action):
    looks = S.compare(_builds(), CFG, [A, B, C], responses=[_response(action=action)])
    assert _against(looks) == (A, "judged", S.WORSE)


@pytest.mark.parametrize("other", [{"build": A}, {"kind": BIN}, {"measure": "goals_not_met"}])
def test_an_accepted_response_to_something_else_changes_nothing(other):
    looks = S.compare(_builds(), CFG, [A, B, C], responses=[dict(_response(), **other)])
    assert _against(looks)[0] == A
    assert _against(S.compare(_builds(), CFG, [A, B, C], responses=[_response()]))[0] == B


def test_every_worse_measure_of_a_build_has_to_be_accepted():
    rows = _builds()
    for r in rows:
        r["m"]["goals_not_met"] = list(r["m"]["tool_errors"])
    both = [_response(), _response(measure="goals_not_met")]
    assert _against(S.compare(rows, CFG, [A, B, C]), B, measure="goals_not_met") == (A, "judged", S.WORSE)
    assert [_against(S.compare(rows, CFG, [A, B, C], responses=both[n:]))[0] for n in (2, 1, 0)] == [A, A, B]


def test_only_the_worse_kind_is_skipped():
    rows = sorted([*_builds(), *_builds(8, 8, 8, kind=BIN, start=20)], key=lambda r: r["finished"])
    looks = S.compare(rows, CFG, [A, B, C])
    assert _against(looks) == (A, "judged", S.WORSE)
    assert _against(looks, kind=BIN) == (B, "judged", "no_difference_shown")


def test_a_recorded_worse_verdict_bars_the_build_and_records_stay_as_they_are():
    rows = _builds()
    assert _against(S.compare(rows, CFG, [A, B, C], [_taken(B, old=A)]))[0] == A
    assert _against(S.compare(rows, CFG, [A, B, C], [_taken(B, S.BETTER, old=A)]))[0] == B
    # a look of C taken against B before the skip existed, and the worse one of B: repeated, not taken again
    records = [_taken(B, old=A), _taken(C, "no_difference_shown", old=B)]
    before = copy.deepcopy(records)
    got = [c for c in S.compare(rows, CFG, [A, B, C], records) if c["kind"] == KIND]
    assert got == [dict(r, state="judged", recorded=True) for r in before]
    assert records == before


def test_with_every_earlier_build_worse_the_look_waits():
    rows, records = _builds(), [_taken(A), _taken(B, old=A)]
    (look,) = [c for c in S.compare(rows, CFG, [A, B, C], records) if c["new"] == C and c["kind"] == KIND]
    assert (look["old"], look["state"], look["reason"], look["recorded"]) == (
        None, "waiting", "no_eligible_baseline", False)
    assert look["tasks"] == [[], [200, 201, 202, 203, 204, 205]]
    assert look["measures"]["tool_errors"] == {"verdict": "not_enough_data", "tasks": [0, 6], "samples": [0, 120]}
    shown = S.report(rows, CFG, [], NAMES, [look], [])["compare"]["results"]
    assert [(c["old"], c["new"]) for c in shown] == [(None, "gamma")]
    looks = S.compare(rows, CFG, [A, B, C], records, [_response(A)])
    assert _against(looks) == (A, "judged", S.WORSE)
    assert all("reason" not in c for c in looks)


def test_the_fallback_baseline_skips_a_worse_build_too():
    rows, records = _builds(counts=(3, 3, 6)), [_taken(B, old=A)]      # no earlier build has 6 tasks
    assert _against(S.compare(rows, CFG, [A, B, C], records))[:2] == (A, "waiting")
    assert _against(S.compare(rows, CFG, [A, B, C], records, [_response()]))[:2] == (B, "waiting")


def test_the_skip_can_be_turned_off():
    looks = S.compare(_builds(), CFG, [A, B, C], skip_worse=False)
    assert _against(looks) == (B, "judged", "no_difference_shown")
    assert [c["old"] for c in S.compare(_builds(), CFG, [A, B, C], [_taken(A), _taken(B, old=A)], skip_worse=False)
            if c["new"] == C and c["kind"] == KIND] == [B]


def _worse(build, against, filled, measure="tool_errors", kind=KIND):
    return {"build": build, "kind": kind, "measure": measure, "against": against, "filled": filled}


def test_unanswered_worse_lists_every_worse_verdict_without_a_response():
    looks = S.compare(_builds(), CFG, [A, B, C])
    both = [_worse("beta", "alpha", 105.0), _worse("gamma", "alpha", 205.0)]
    assert S.unanswered_worse(looks, [], NAMES) == both
    assert S.unanswered_worse(looks[::-1], [], NAMES) == both                   # oldest first
    for action in S.ACTIONS:
        assert S.unanswered_worse(looks, [_response(action=action)], NAMES) == both[1:]
    assert S.unanswered_worse(looks, [_response(kind=BIN), _response(measure="goals_not_met")], NAMES) == both
    assert S.unanswered_worse(S.compare(_builds(8, 8, 8), CFG, [A, B, C]), [], NAMES) == []


GAPS = "loci-loop-gaps"
STARTED = [("start", GAPS, S.GAPS_TITLE), ("export", GAPS)]


def _held(open=0, resolve=0, failed=0):
    return {"open": open, "resolve": resolve, "failed": failed}


def test_each_unanswered_verdict_holds_one_open_gap():
    fake, looks = Loci(), S.compare(_builds(), CFG, [A, B, C])
    assert S.hold_gaps(fake, looks, [], NAMES) == _held(open=2)
    assert fake.calls == [*STARTED, ("store", "fid-001"), ("store", "fid-002")]
    p = _look(_builds()[:12], order=(A, B))["measures"]["tool_errors"]["p"]
    assert fake.stores[0] == {
        "investigation_id": GAPS, "finding_type": "gap", "source": "artex-scorecard-v1", "confidence": "high",
        "tags": "artex,metric-artex-unanswered-worse", "code_refs": [], "evidence_provenance_tier": "model_asserted",
        "text": "[ARTEX scorecard] beta is worse than alpha in tool_errors for goal:source:plain tasks "
                f"(0.125 -> 0.775, p {p}) and no [[response]] in scorecard_builds.toml answers it. Add one with "
                "build, measure, kind, action (reverted, fixed_forward or accepted), ref, why and at.",
        "metadata": {"kind": "unanswered_worse", "schema": S.SCHEMA, "gap_key": f"{B}|{KIND}|tool_errors",
                     "build": B, "against": A, "task_kind": KIND, "measure": "tool_errors", "filled": 105.0}}
    fake.reset_calls()
    assert S.hold_gaps(fake, looks, [], NAMES) == _held()
    assert fake.calls == STARTED
    assert S.plan([], CFG, fake.export(GAPS)) == ([], {})       # a gap is no finding of a measure
    fake.reset_calls()
    answer = [_response(action="fixed_forward")]
    assert S.hold_gaps(fake, looks, answer, NAMES) == _held(resolve=1)
    assert fake.resolves == [("fid-001", "fixed", "scorecard-v1: fixed_forward: PR 1")]
    assert S.hold_gaps(fake, looks, answer, NAMES) == _held()
    assert fake.stores == []


@pytest.mark.parametrize("how, again", [("wontfix", 0), ("intentional", 0), ("superseded", 0), ("retracted", 0),
                                        ("fixed", 1)])
def test_a_gap_a_person_closed(how, again):
    fake, looks = Loci(), S.compare(_builds()[:12], CFG, [A, B])
    assert S.hold_gaps(fake, looks, [], NAMES) == _held(open=1)
    fake.person("fid-001", how)
    assert S.hold_gaps(fake, looks, [], NAMES) == _held(open=again)            # "fixed" with no response is not


def test_gap_failures_are_counted(capsys):
    looks = S.compare(_builds(), CFG, [A, B, C])
    fake = Loci()
    fake.down = ("tool_errors",)
    assert S.hold_gaps(fake, looks, [], NAMES) == _held(failed=2)
    fake.down = ()
    assert S.hold_gaps(fake, looks, [], NAMES) == _held(open=2)

    class NoStart(Loci):
        def start(self, inv, title):
            raise LociError("loci investigation_start: ConnectError")
    down = NoStart()
    assert S.hold_gaps(down, looks, [], NAMES) == _held(failed=1)
    assert down.calls == []
    assert capsys.readouterr().err == "artex_distill: loci investigation_start: ConnectError; no gap was held\n"


RESPONSE = """[images]
"sha256:1f7de0bdebfd" = "x"
[[response]]
build = "x"
measure = "intents_repeat"
kind = "goal:source:plain"
action = "accepted"
ref = "PR 9"
why = "the new rule counts more"
at = 1970-01-01T00:01:00Z
"""


def test_responses_are_read(tmp_path):
    p = tmp_path / "b.toml"
    across = RESPONSE[RESPONSE.index("[[response]]"):].replace("intents_repeat", "tasks_dead").replace(
        "goal:source:plain", "all").replace("accepted", "reverted")
    p.write_text(RESPONSE + across, encoding="utf-8")
    first = {"build": "sha256:1f7de0bdebfd", "measure": "intents_repeat", "kind": "goal:source:plain",
             "action": "accepted", "ref": "PR 9", "why": "the new rule counts more", "at": 60.0}
    assert S.load_responses(p) == [first, dict(first, measure="tasks_dead", kind="all", action="reverted")]
    p.write_text("[images]\n", encoding="utf-8")
    assert S.load_responses(p) == []


@pytest.mark.parametrize("old, new, message", [
    ('build = "x"', 'build = "y"', r"response 1: build must be a name from \[images\]"),
    ('"intents_repeat"', '"speed"', "measure must be a scorecard measure"),
    ('"accepted"', '"ignored"', "action one of"),
    ('"goal:source:plain"', '"goal:sorce:plain"', "kind of intents_repeat must be a task kind"),
    ('"goal:source:plain"', '"all"', "kind of intents_repeat must be a task kind"),
    ('"intents_repeat"', '"llm_failed"', 'kind of llm_failed is "all"'),
    ('ref = "PR 9"', "", "ref, why and at"), ('why = "the new rule counts more"', 'why = ""', "ref, why and at"),
    ("00:01:00Z", "00:01:00", r"at \(a time with an offset\)")])
def test_response_errors(tmp_path, old, new, message):
    p = tmp_path / "b.toml"
    assert RESPONSE.count(old) == 1
    p.write_text(RESPONSE.replace(old, new), encoding="utf-8")
    with pytest.raises(ArtexDistillError, match=message):
        S.load_responses(p)


# ------------------------------------------------------------------ the loop

def _change(measure, expect="lower", registered=1.0, build=B):
    return {"build": build, "measure": measure, "expect": expect, "source": "why", "registered": registered}


def _loop(rows, *changes, cfg=CFG):
    return S.loop(rows, cfg, S.compare(rows, cfg, [A, B]), changes, [A, B])


def test_loop_an_expectation_alone_is_no_result():
    (b,) = _loop(_sides(15, 2, n_new=1), _change("tool_errors"))
    assert (b["build"], b["tasks"], b["still_over"], b["moved_unexpectedly"]) == (B, 1, {}, [])
    assert b["expected"] == [{"measure": "tool_errors", "expect": "lower", "source": "why", "moved": "not_enough_data",
                              "by_kind": {}, "tasks_finished_before_registration": 0}]
    assert _loop([], _change("tool_errors"))[0]["expected"][0]["moved"] == "not_enough_data"      # not deployed yet
    assert _loop(_sides(15, 2)[:6]) == []                       # the first build replaced nothing


@pytest.mark.parametrize("old, new, expect, moved", [
    (15, 2, "lower", "as_expected"), (2, 15, "lower", "opposite"), (8, 8, "lower", "no_difference_shown"),
    (15, 2, "higher", "opposite"), (2, 15, "higher", "as_expected")])
def test_loop_says_what_the_look_showed(old, new, expect, moved):
    (b,) = _loop(_sides(old, new), _change("tool_errors", expect))
    assert (b["expected"][0]["moved"], b["expected"][0]["by_kind"]) == (moved, {KIND: moved})
    assert b["moved_unexpectedly"] == []


def test_loop_reports_moves_nobody_expected_and_what_is_still_over():
    (b,) = _loop(_sides(2, 15), _change("goals_not_met"))
    assert b["moved_unexpectedly"] == [{"measure": "tool_errors", "kind": KIND, "verdict": S.WORSE}]
    assert b["still_over"] == {"tool_errors": {"value": round(46 / 60, 4), "threshold": 0.5}}
    assert b["expected"][0]["moved"] == "not_enough_data"
    assert "goals_not_met" in b["not_enough_data"] and "tool_errors" not in b["not_enough_data"]


def test_loop_uses_only_the_judged_looks_of_the_build():
    C, rows = "sha256:" + "c" * 12, _sides(15, 2)
    (b,) = _loop(rows, _change("tool_errors"), cfg=dict(CFG, looks=1))         # the kind has no look left
    assert (b["expected"][0]["moved"], b["expected"][0]["by_kind"]) == ("not_enough_data", {})
    rows += [row(200, C, tool_errors=(2, 20))]
    looks = S.compare(rows, CFG, [A, B, C])
    b, c = S.loop(rows, CFG, looks, [_change("tool_errors"), _change("tool_errors", build=C)], [A, B, C])
    assert [x["expected"][0]["by_kind"] for x in (b, c)] == [{KIND: "as_expected"}, {}]


@pytest.mark.parametrize("verdicts, moved", [
    ((S.BETTER, S.WORSE), "opposite"), ((S.BETTER, "no_difference_shown"), "as_expected"),
    (("no_difference_shown", "not_enough_data"), "no_difference_shown"), ((S.WORSE, "no_difference_shown"), "opposite"),
    (("late", S.BETTER), "as_expected"), (("late", "no_difference_shown"), "no_difference_shown"),
    (("late", "not_enough_data"), "registered_too_late"), (("not_enough_data",), "not_enough_data")])
def test_loop_sums_up_the_kinds(verdicts, moved):
    for vs in (verdicts, verdicts[::-1]):
        looks = [{"new": B, "kind": f"k{i}", "state": "judged", "filled": 0.5 if v == "late" else 9.0,
                  "measures": {"tool_errors": {"verdict": S.BETTER if v == "late" else v}}} for i, v in enumerate(vs)]
        assert S.loop([], CFG, looks, [_change("tool_errors")], [A, B])[0]["expected"][0]["moved"] == moved


def test_loop_does_not_credit_an_expectation_written_after_the_look_was_filled():
    late, last = (_loop(_sides(15, 2), _change("tool_errors", registered=at))[0]["expected"][0] for at in (106.0, 105.5))
    assert (late["moved"], late["tasks_finished_before_registration"]) == ("registered_too_late", 6)
    assert (last["moved"], last["tasks_finished_before_registration"]) == ("as_expected", 5)


# ------------------------------------------------------------------ history

def test_history_is_appended_once_and_outlives_the_task(tmp_path):
    path, tb = tmp_path / "h.jsonl", tables()
    rows, _ = S.compute(tb, CFG, [(50.0, A)], 10.0)
    _, fresh = S.merge(rows, tb["scorecard_tasks"], [])
    S._append_jsonl(path, fresh)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    history, bad = S._read_jsonl(path, S._good_row)
    assert (history, bad) == (rows, 0)
    assert S.merge(rows, tb["scorecard_tasks"], history) == (rows, [])
    assert S.merge([], [], history) == (rows, [])                              # deleted from ARTEX
    assert S.merge([], tb["scorecard_tasks"], history) == ([], [])             # running again: not finished
    purged = [dict(rows[0], m={m: [0, 0] for m in S.MEASURES})]
    archived = [dict(tb["scorecard_tasks"][0], removed=True)]
    assert S.merge(purged, archived, history) == (rows, [])                    # archived: activity purged
    assert S.merge(purged, tb["scorecard_tasks"], history) == (purged, purged)     # held, new counts: the database wins
    S._append_jsonl(path, [dict(rows[0], schema="artex-scorecard/v0")])
    assert S._read_jsonl(path, S._good_row) == (rows, 0)                       # another meaning: not used, not damaged


def test_history_takes_newer_counts_and_keeps_the_newest():
    live = [{"id": 7, "created_epoch": 90, "removed": False}]
    old, new = row(7, finished=50, tool_errors=(1, 9)), row(7, finished=60, tool_errors=(4, 12))
    assert S.merge([new], live, [old]) == ([new], [new])                       # it was resumed and ran on
    assert S.merge([new], live, [old, new]) == ([new], [])
    assert S.merge([], [], [old, new]) == ([new], [])
    assert S.merge([old], live, [new]) == ([new], [])                          # part of its activity was purged
    gone = [dict(live[0], removed=True)]
    assert S.merge([new], gone, [old]) == ([new], [new])                       # it ran on, then was archived


def test_history_with_counts_outlives_a_failed_task_without_activity():
    live = [{"id": 7, "created_epoch": 90, "removed": False}]
    old = row(7, finished=50, tasks_dead=(1, 1), tool_errors=(1, 9))
    for finished in (50, 60):                                   # closed with its last activity, or later
        gone = dict(row(7, finished=finished, tasks_dead=(1, 1)), status="failed")
        assert S.merge([gone], live, [old]) == ([old], [])
        some = dict(row(7, finished=finished, tasks_dead=(1, 1), llm_failed=(4, 4)), status="failed")
        assert S.merge([some], live, [old]) == ([some], [some])
    # it never started, yet its goals are listed: goals are no activity
    listed = dict(row(7, finished=60, tasks_dead=(1, 1), goals_not_met=(3, 3)), status="failed")
    never = [dict(live[0], status="failed", first_epoch=None)]
    assert S.merge([listed], never, [old]) == ([old], [])
    assert S.merge([listed], [dict(never[0], first_epoch=40.0)], [old]) == ([listed], [listed])
    first, later = (dict(row(7, finished=at, tasks_dead=(1, 1)), status="failed") for at in (50, 60))
    assert S.merge([later], live, [first]) == ([later], [later])              # neither has counts: the database wins


def test_tasks_are_pooled_in_the_order_they_finished():
    a, b, c = row(1, finished=30), row(2, finished=10), row(3, finished=20)
    live = [{"id": i, "created_epoch": 90, "removed": False} for i in (1, 3)]
    assert S.merge([a, c], live, [b])[0] == [b, c, a]


def test_history_keeps_a_build_whose_start_left_the_log():
    known, lost = row(7), row(7, state="unattributed")
    live = [{"id": 7, "created_epoch": 90, "removed": False}]
    assert S.merge([lost], live, [known])[0] == [known]
    assert S.merge([known], live, [lost])[0] == [known]                        # labelled later


def test_history_survives_a_torn_line(tmp_path):
    path = tmp_path / "h.jsonl"
    path.write_text(json.dumps(row(1)) + '\n{"task": 2, "cre', encoding="utf-8")
    S._append_jsonl(path, [row(3)])
    assert S._read_jsonl(path, S._good_row) == ([row(1), row(3)], 1)


@pytest.mark.parametrize("change", [
    {"task": "7"}, {"status": None}, {"finished": None}, {"finished": float("nan")}, {"kind": 3}, {"build_state": "odd"}, {"build": None},
    {"m": {}}, {"m": {**row(7)["m"], "tool_errors": [1]}}, {"m": {**row(7)["m"], "tool_errors": [1, "2"]}},
    {"tools": {"Read": 4}}, {"tools": None}, {"refused": {"prove_goal": 3}}, {"refused": {"Read": {}}}])
def test_damaged_history_rows_are_not_used(change):
    assert S._good_row(row(7, tools={"Read": [1, 2]})) and S._good_row(row(7, state="mixed"))
    assert not S._good_row(dict(row(7), **change))


@pytest.mark.parametrize("change", [{"at": "x"}, {"at": True}, {"image": None}, {"image": "nope"}, {"worker": "nope"}])
def test_damaged_starts_are_not_used(change):
    good = {"at": 50.0, "image": A, "worker": B}
    assert S._good_start(good) and S._good_start(dict(good, worker=None))
    assert not S._good_start(dict(good, **change))


@pytest.mark.parametrize("change", [
    {"new": None}, {"filled": "x"}, {"measures": []}, {"measures": {"tool_errors": {"verdict": "great"}}},
    {"measures": {"speed": {"verdict": "not_enough_data"}}}])
def test_damaged_verdicts_are_not_used(change):
    good = _record(_look(_sides(15, 2)))
    assert S._good_verdict(good)
    assert not S._good_verdict(dict(good, **change))


# ------------------------------------------------------------------ Loci

def test_opens_one_finding_per_measure_over_its_threshold():
    fake = Loci()
    rows = [row(i, intents_repeat=(8, 10), llm_failed=(1, 10), tools={
        "Read": [9, 9], "Bash": [6, 9], "other": [9, 9], "prove_goal": [9, 9]}) for i in (1, 2, 3)]      # Bash: 0.67
    got, state = sync(fake, rows)
    assert got == dict(NOTHING, open=2)
    assert state == {"intents_repeat": "open", "tool_errors.Read": "open"}
    a = fake.stores[0]
    assert a["text"] == ("[ARTEX scorecard] intents_repeat is 0.8, over its threshold 0.5 (24 of 30, lower is better) "
                         "in the last 3 finished tasks (t1, t2, t3; builds: alpha 3). "
                         "Why this threshold: why intents_repeat")
    assert (a["investigation_id"], a["finding_type"], a["source"], a["tags"], a["evidence_provenance_tier"]) == (
        INV, "observed", "artex-scorecard-v1", "artex,scorecard-v1,measure-intents_repeat", "model_asserted")
    assert (a["metadata"]["measure"], a["metadata"]["value"], a["metadata"]["tasks"]) == ("intents_repeat", 0.8, [1, 2, 3])
    fake.reset_calls()
    assert sync(fake, rows) == (NOTHING, {"intents_repeat": "keep", "tool_errors.Read": "keep"})
    assert fake.calls == [("export", INV)]


def test_at_the_threshold_or_short_of_data_is_not_over():
    fake = Loci()
    assert sync(fake, repeat_rows(5, 5, 5)) == (NOTHING, {})
    assert sync(fake, repeat_rows(9)) == (NOTHING, {})                         # one task, two needed
    assert sync(fake, [row(i, intents_repeat=(4, 4)) for i in (1, 2)]) == (NOTHING, {})       # 8 of 10 samples
    assert sync(fake, repeat_rows(5, 5, 6))[0] == dict(NOTHING, open=1)


def test_dead_tasks_open_a_finding():
    dead = [row(i, tasks_dead=(1, 1), llm_failed=(4, 4)) for i in (2, 3)]
    fake = Loci()
    assert sync(fake, [row(1, tasks_dead=(0, 1)), *dead])[1] == {"tasks_dead": "open"}      # 8 failed calls: too few
    assert fake.stores[0]["metadata"]["value"] == 0.6667
    assert sync(Loci(), [row(1, tasks_dead=(0, 1)), dead[0]]) == (NOTHING, {})                # at the threshold


def test_tokens_with_no_goal_proven_open_a_finding():
    def value(*pairs):
        (w,) = S.windows([row(i, tokens_per_proven_goal=p) for i, p in enumerate(pairs)], S.COST, dict(CFG, resolve_after=1),
                         {"threshold": 100, "min_samples": 5})
        return w["value"]
    assert (value((900, 0), (900, 0)), value((900, 0), (900, 2)), value((900, 3), (900, 3))) == (1800.0, 900.0, 300.0)
    assert value((250, 0), (250, 2)) is None                                   # 500 would be fine for 5 goals
    assert value((250, 0), (251, 2)) == 250.5


def test_the_cost_finding_stays_open_while_no_goal_is_proven():
    fake, rows = Loci(), [row(i, tokens_per_proven_goal=(900, 0)) for i in range(1, 8)]
    assert sync(fake, rows[:3])[1] == {"tokens_per_proven_goal": "open"}
    assert sync(fake, rows) == (NOTHING, {"tokens_per_proven_goal": "keep"})   # no goal is not "no use"


def test_an_outage_does_not_move_the_other_measures():
    rows = repeat_rows(6, 6, 6)
    rows[2]["m"]["llm_failed"] = [30, 100]
    fake = Loci()
    assert sync(fake, rows)[0] == dict(NOTHING, open=1)
    assert fake.stores[0]["metadata"]["tasks"] == [1, 2]


def test_no_churn_until_the_value_moves_materially():
    fake, rows = Loci(), repeat_rows(6, 6, 6)
    sync(fake, rows)
    # windows of 3: 0.6 -> 0.6333 -> 0.7 (17% up) -> 0.8 (33% up)
    rows += repeat_rows(7, start=4)
    assert sync(fake, rows) == (NOTHING, {"intents_repeat": "keep"})
    rows += repeat_rows(8, start=5)
    assert sync(fake, rows) == (NOTHING, {"intents_repeat": "keep"})
    rows += repeat_rows(9, start=6)
    assert sync(fake, rows) == (dict(NOTHING, supersede=1), {"intents_repeat": "supersede"})
    assert fake.resolves == [("fid-001", "superseded", "fid-002")]
    # named, not derived from: a retraction of the first would spread along derived_from
    assert (fake.stores[1]["metadata"]["replaces"], "derived_from" in fake.stores[1]) == ("fid-001", False)
    assert "replaces" not in fake.stores[0]["metadata"]
    assert sync(fake, rows) == (NOTHING, {"intents_repeat": "keep"})


def test_no_churn_when_the_same_tasks_are_counted_again():
    fake = Loci()
    sync(fake, repeat_rows(6, 6, 6))
    assert sync(fake, repeat_rows(9, 9, 9)) == (NOTHING, {"intents_repeat": "keep"})
    assert sync(fake, repeat_rows(9, 9, 9, start=2))[0] == dict(NOTHING, supersede=1)


def test_resolved_after_enough_tasks_under_the_threshold():
    fake, rows = Loci(), repeat_rows(8, 8, 8)
    sync(fake, rows)
    rows += repeat_rows(0, start=4)                                            # window 0.5333, still over
    assert sync(fake, rows)[1] == {"intents_repeat": "supersede"}
    rows += repeat_rows(0, start=5)                                            # 0.2667, the first one under
    assert sync(fake, rows) == (NOTHING, {"intents_repeat": "keep"})
    rows += repeat_rows(0, start=6)
    fake.reset_calls()
    assert sync(fake, rows) == (dict(NOTHING, resolve=1), {"intents_repeat": "resolve"})
    assert fake.resolves == [("fid-002", "fixed", "scorecard-v1: 0.0, at or under 0.5 for the last 2 finished tasks")]
    assert sync(fake, rows) == (NOTHING, {})
    rows += repeat_rows(9, 9, start=7)                                         # it came back: a new finding
    assert sync(fake, rows) == (dict(NOTHING, open=1), {"intents_repeat": "open"})


def test_a_finding_of_a_tool_nobody_uses_any_more_is_closed():
    fake = Loci()
    rows = [row(i, tools={"Read": [9, 9]}) for i in (1, 2, 3)]
    assert sync(fake, rows)[1] == {"tool_errors.Read": "open"}
    rows += [row(i, tools={"Bash": [0, 9]}, tool_errors=(0, 9)) for i in (4, 5, 6)]
    assert sync(fake, rows) == (NOTHING, {"tool_errors.Read": "keep"})         # the window before still has a use
    # tasks that did no work say nothing about the tool: dead ones, with or without results, and one without any
    idle = [row(7, tasks_dead=(1, 1)), row(8, tasks_dead=(1, 1), tool_errors=(0, 9)), row(9, tasks_dead=(0, 1))]
    for r in idle:
        assert sync(fake, [*rows, r]) == (NOTHING, {"tool_errors.Read": "keep"})
    rows += [idle[0], row(10, tools={"Bash": [0, 9]}, tool_errors=(0, 9), tasks_dead=(0, 1))]
    fake.reset_calls()
    assert sync(fake, rows) == (dict(NOTHING, resolve=1), {"tool_errors.Read": "resolve"})
    assert fake.resolves == [("fid-001", "fixed", "scorecard-v1: no use in the last 3 finished tasks that did work")]
    assert sync(fake, rows) == (NOTHING, {})


def _open_all():
    """A fake with one open finding for each measure except llm_failed, and one of a tool."""
    fake = Loci()
    bad = {m: (90, 100) for m in S.MEASURES if m != "llm_failed"}
    bad["tasks_dead"] = (1, 1)
    sync(fake, [row(i, tools={"Read": [9, 9]}, **bad) for i in (1, 2, 3)])
    names = [s["metadata"]["measure"] for s in fake.stores]
    assert sorted(names) == sorted([*bad, "tool_errors.Read"])
    return fake, names


def test_dead_tasks_close_no_finding():
    fake, names = _open_all()
    assert sync(fake, [row(i, tasks_dead=(1, 1)) for i in range(4, 11)]) == (NOTHING, dict.fromkeys(names, "keep"))


def test_tasks_that_met_no_goal_do_not_close_the_weak_proof_finding():
    fake, names = _open_all()
    live = [row(i, tasks_dead=(0, 1), goals_not_met=(5, 5), tool_errors=(0, 50), tools={"Bash": [0, 50]}) for i in range(4, 11)]
    got, state = sync(fake, live)
    # what these tasks do show is closed; every measure they hold no sample of stays open
    closed = {"tasks_dead", "tool_errors", "tool_errors.Read"}
    assert state == {n: "resolve" if n in closed else "keep" for n in names}
    assert got == dict(NOTHING, resolve=3)


@pytest.mark.parametrize("tasks, closed", [
    ("bgbbgb DDgDDDD bb", []), ("bgbbgb DgDDgDD bb", []), ("bgbbgb ggggggg", [11])])
def test_a_task_without_samples_takes_no_place_in_a_window(tasks, closed):
    """b: half of its goals unmet, g: all met, D: dead. The shipped config, one pass after every task."""
    cfg, fake, rows, got = S.load_config(CONFIG_DIR / "scorecard.toml"), Loci(), [], []
    kinds = {"b": {"goals_not_met": (5, 10)}, "g": {"goals_not_met": (0, 10)}, "D": {"tasks_dead": (1, 1)}}
    for i, c in enumerate(tasks.replace(" ", ""), start=1):
        rows.append(row(i, **{"tasks_dead": (0, 1), **kinds[c]}))
        if sync(fake, rows, cfg)[1].get("goals_not_met") == "resolve":
            got.append(i)
    assert got == closed
    assert [s["metadata"]["tasks"] for s in fake.stores if s["metadata"]["measure"] == "goals_not_met"][0] == [1, 2, 3]
    assert "goals_not_met" not in sync(fake, rows, cfg)[1] if closed else \
        sync(fake, rows, cfg)[1]["goals_not_met"] == "keep"


@pytest.mark.parametrize("dead_tokens", [9_000, 2_000_000])
@pytest.mark.parametrize("tasks, closed", [
    ("bgbbgb DDgDDDD bb", []), ("bgbbgb ggggggg", [10]), ("bgbbgb DgDgDgDggg", [16])])
def test_cheap_dead_tasks_do_not_close_the_cost_finding(tasks, closed, dead_tokens):
    """b: 10 M tokens per proven goal, g: 1 M, D: dead after ``dead_tokens``. The shipped config."""
    cfg, fake, rows, got = S.load_config(CONFIG_DIR / "scorecard.toml"), Loci(), [], []
    kinds = {"b": (0, (100_000_000, 10)), "g": (0, (10_000_000, 10)), "D": (1, (dead_tokens, 0))}
    for i, c in enumerate(tasks.replace(" ", ""), start=1):
        dead, cost = kinds[c]
        rows.append(row(i, tasks_dead=(dead, 1), tokens_per_proven_goal=cost))
        if sync(fake, rows, cfg)[1].get(S.COST) == "resolve":
            got.append(i)
    assert got == closed
    assert S.COST in [s["metadata"]["measure"] for s in fake.stores]


def test_a_failing_tool_in_a_dead_task_still_counts():
    rows = [row(i, tasks_dead=(1, 1), tools={"Read": [9, 9]}) for i in (1, 2)]
    assert sync(Loci(), rows)[1] == {"tasks_dead": "open", "tool_errors.Read": "open"}


def test_a_measure_other_than_cost_closes_on_real_calls_of_dead_tasks():
    fake, rows = Loci(), [row(i, tools={"Read": [9, 9]}) for i in (1, 2, 3)]
    assert sync(fake, rows)[1] == {"tool_errors.Read": "open"}
    rows += [row(i, tasks_dead=(1, 1), tools={"Read": [0, 9]}) for i in range(4, 10)]
    assert sync(fake, rows)[1] == {"tasks_dead": "open", "tool_errors.Read": "resolve"}


def test_too_few_windows_resolve_nothing():
    fake = Loci()
    sync(fake, repeat_rows(8, 8, 8))
    cfg = dict(CFG, window_min_tasks=1)
    assert sync(fake, [], cfg) == (NOTHING, {"intents_repeat": "keep"})
    assert sync(fake, repeat_rows(0, start=4), cfg) == (NOTHING, {"intents_repeat": "keep"})
    assert sync(fake, repeat_rows(0, 0, start=4), cfg) == (dict(NOTHING, resolve=1), {"intents_repeat": "resolve"})


def test_a_rarely_used_failing_tool_stays_open():
    fake = Loci()
    rows = [row(i, tools={"Read": [9, 9]}) for i in (1, 2, 3)]
    sync(fake, rows)
    rows += [row(i, tools={"Read": [1, 1]}) for i in (4, 5, 6, 7)]             # 3 of 3: too few to say it is fixed
    assert sync(fake, rows) == (NOTHING, {"tool_errors.Read": "keep"})


def test_a_finding_of_a_tool_the_data_no_longer_knows_is_closed():
    fake = Loci()
    sync(fake, [row(i, tools={"Read": [9, 9]}) for i in (1, 2, 3)])

    def did(*tasks):
        return [row(i, tool_errors=(0, 9)) for i in tasks]
    assert sync(fake, did(4, 5, 6))[1] == {"tool_errors.Read": "keep"}      # one full window of two
    assert sync(fake, did(4, 5, 6, 7))[1] == {"tool_errors.Read": "resolve"}


@pytest.mark.parametrize("how", ["wontfix", "intentional", "superseded", "retracted"])
def test_a_closed_measure_is_never_stored_again(how):
    fake = Loci()
    sync(fake, repeat_rows(6, 6, 6))
    fake.person("fid-001", how)
    fake.reset_calls()
    assert sync(fake, repeat_rows(9, 9, 9, start=2)) == (NOTHING, {"intents_repeat": "closed_by_a_person"})
    assert (fake.stores, fake.resolves) == ([], [])
    fake.person("fid-001", "open")
    if how == "retracted":
        fake.retractions.append({"finding_id": "fid-001", "active": False})
    assert sync(fake, repeat_rows(9, 9, 9, start=2))[0] == dict(NOTHING, supersede=1)


def test_a_measure_a_person_superseded_with_another_finding_stays_closed():
    fake = Loci()
    fake.findings.append({"id": "p-1", "ts": "2026-12-20T00:00:00+00:00", "tags": ["artex"], "metadata": {}})
    sync(fake, repeat_rows(6, 6, 6))
    fake.resolve(INV, "fid-002", "superseded", "p-1")        # p-1 is the first of the two
    fake.reset_calls()
    for start in (2, 3):
        assert sync(fake, repeat_rows(9, 9, 9, start=start)) == (NOTHING, {"intents_repeat": "closed_by_a_person"})
    # our own replacement, by contrast, is no closure: see test_no_churn_until_the_value_moves_materially


def test_an_open_finding_is_resolved_even_when_a_person_closed_another_of_the_measure():
    fake, rows = Loci(), repeat_rows(6, 6, 6)
    sync(fake, rows)
    rows += repeat_rows(9, 9, start=4)
    assert sync(fake, rows)[1] == {"intents_repeat": "supersede"}
    fake.person("fid-001", "wontfix")
    assert sync(fake, rows) == (NOTHING, {"intents_repeat": "closed_by_a_person"})
    rows += repeat_rows(0, 0, 0, 0, start=6)
    assert sync(fake, rows) == (dict(NOTHING, resolve=1), {"intents_repeat": "resolve"})


def test_a_person_fixed_it_so_only_later_tasks_count():
    at = S._epoch(Loci.clock)
    fake = Loci()
    rows = [row(i, finished=at - 10 + i, intents_repeat=(8, 10)) for i in (1, 2, 3)]
    sync(fake, rows)
    fake.person("fid-001", "fixed")
    rows.append(row(4, finished=at + 1, intents_repeat=(8, 10)))
    assert sync(fake, rows) == (NOTHING, {})                                   # one task since the fix, two needed
    rows.append(row(5, finished=at + 2, intents_repeat=(8, 10)))
    assert sync(fake, rows)[0] == dict(NOTHING, open=1)
    assert fake.stores[1]["metadata"]["tasks"] == [4, 5]


def test_cut_short_supersede_is_finished():
    fake = Loci()
    sync(fake, repeat_rows(6, 6, 6))
    fake.drop_resolves = True
    sync(fake, repeat_rows(9, 9, 9, start=2))
    fake.drop_resolves = False
    fake.reset_calls()
    assert sync(fake, repeat_rows(9, 9, 9, start=2)) == (dict(NOTHING, reconcile=1), {"intents_repeat": "keep"})
    assert fake.resolves == [("fid-001", "superseded", "fid-002")]


def test_one_failed_store_does_not_block_the_rest():
    fake = Loci()
    rows = [row(i, facts_unrecorded=(9, 10), intents_repeat=(8, 10)) for i in (1, 2)]
    fake.down = ("facts_unrecorded",)
    assert sync(fake, rows)[0] == dict(NOTHING, open=1, failed=1)
    fake.down = ()
    assert sync(fake, rows)[0] == dict(NOTHING, open=1)
    assert [s["metadata"]["measure"] for s in fake.stores] == ["intents_repeat", "facts_unrecorded"]


def test_hand_written_findings_are_left_alone():
    fake = Loci()
    odd = {"id": "h-1", "ts": 5, "tags": ["scorecard-v1"], "source": "claude", "resolution": "wontfix",
           "metadata": {"measure": "intents_repeat", "value": 0.1}}
    fake.findings += [odd, dict(odd, id="h-2", tags=7), dict(odd, id="h-3", metadata="x"), "not an object", {"tags": None},
                      dict(odd, id="h-4", source=S.SOURCE, tags=None), dict(odd, id="h-5", source=S.SOURCE, metadata=None),
                      dict(odd, id="h-6", source=S.SOURCE, metadata={"measure": ["x"]})]
    fake.updates.append("not an object")
    assert sync(fake, repeat_rows(9, 9, 9)) == (dict(NOTHING, open=1), {"intents_repeat": "open"})
    assert sync(fake, repeat_rows(9, 9, 9)) == (NOTHING, {"intents_repeat": "keep"})
    # one of ours whose value was edited into text is neither replaced nor a crash
    fake.findings[-1]["metadata"]["value"] = "high"
    assert sync(fake, repeat_rows(9, 9, 9, start=2)) == (NOTHING, {"intents_repeat": "keep"})


def test_findings_of_the_recall_lane_are_left_alone():
    fake = Loci()
    fake.findings.append({"id": "r-1", "ts": "2026-12-21T00:00:00+00:00", "tags": ["artex", "recall-v1"],
                          "source": S.SOURCE,
                          "metadata": {"kind": "goal", "measure": "intents_repeat"}, "resolution": "wontfix"})
    assert sync(fake, repeat_rows(9, 9, 9))[0] == dict(NOTHING, open=1)
    assert fake.resolves == []


# ------------------------------------------------------------------ config

def test_shipped_config_loads_and_explains_every_threshold():
    cfg = S.load_config(CONFIG_DIR / "scorecard.toml")
    assert {m: r["threshold"] for m, r in cfg["measures"].items()} == {
        "tasks_dead": 0.2,
        "goals_not_met": 0.15, "goals_weak_proof": 0.10, "facts_unrecorded": 0.50, "intents_repeat": 0.50,
        "tool_errors": 0.10, "tool_errors_one_tool": 0.50, "prove_goal_refused": 0.25, "planning_wait_refused": 0.50,
        "llm_failed": 0.10, "tokens_per_proven_goal": 5000000, "guard_denied": 0.02}
    assert (cfg["tasks_per_build"], cfg["looks"], cfg["alpha"], cfg["outage"], cfg["window_tasks"], cfg["resolve_after"],
            cfg["material_change"]) == (8, 4, 0.05, 0.2, 5, 3, 0.2)


@pytest.mark.parametrize("old, new, message", [
    ("tasks_per_build = 8", "tasks_per_build = 1", r"\[compare\]: tasks_per_build must be a whole number from 2"),
    ("alpha = 0.05", "alpha = 5", r"\[compare\]: alpha must be a number from 0 to 1"),
    ("window_min_tasks = 3", "window_min_tasks = 9", r"window_min_tasks must be a whole number from 1 to 5"),
    ("[measure.guard_denied]", "[measure.guard_dennied]", r"\[measure\.\*\] must be exactly"),
    ('reason = "Above one half ARTEX', 'why = "Above one half ARTEX', r"\[measure\.intents_repeat\]: reason is required")])
def test_config_errors(tmp_path, old, new, message):
    text = (CONFIG_DIR / "scorecard.toml").read_text(encoding="utf-8")
    p = tmp_path / "scorecard.toml"
    p.write_text(text, encoding="utf-8")
    assert S.load_config(p)["tasks_per_build"] == 8
    assert text.count(old) == 1
    p.write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ArtexDistillError, match=message):
        S.load_config(p)


@pytest.mark.parametrize("body, message", [
    ('at = 2026-12-21T01:08:49\nimage = "sha256:1f7de0bdebfd"\nevidence = "x"', r"at \(a time with an offset\)"),
    ('at = 2026-12-21T01:08:49Z\nimage = "sha256:1f7de0bdebfd"', "evidence are required"),
    ('at = 2026-12-21T01:08:49Z\nimage = "1f7de0bdebfd"\nevidence = "x"', "image must be sha256:")])
def test_builds_errors(tmp_path, body, message):
    p = tmp_path / "b.toml"
    p.write_text("[[start]]\n" + body, encoding="utf-8")
    with pytest.raises(ArtexDistillError, match=message):
        S.load_builds(p)


CHANGE = """[images]
"sha256:1f7de0bdebfd" = "x"
[[change]]
build = "x"
measure = "intents_repeat"
expect = "lower"
registered = 1970-01-01T00:01:00Z
source = "why"
"""


@pytest.mark.parametrize("old, new, message", [
    ('build = "x"', 'build = "y"', r"change 1: build must be a name from \[images\]"),
    ('"intents_repeat"', '"speed"', "measure must be a scorecard measure"), ('"lower"', '"helped"', "expect lower or higher"),
    ("00:01:00Z", "00:01:00", r"registered \(a time with an offset\)"), ('source = "why"', "", "source are required")])
def test_change_errors(tmp_path, old, new, message):
    p = tmp_path / "b.toml"
    p.write_text(CHANGE, encoding="utf-8")
    assert S.load_changes(p) == [{"build": "sha256:1f7de0bdebfd", "measure": "intents_repeat", "expect": "lower",
                                  "source": "why", "registered": 60.0}]
    p.write_text(CHANGE.replace(old, new), encoding="utf-8")
    with pytest.raises(ArtexDistillError, match=message):
        S.load_changes(p)


# ------------------------------------------------------------------ command

def _cli(monkeypatch, tmp_path, fake, *args, panel=True, edit=None, extra=""):
    tb = tables()
    # two more finished tasks like task 7, so the window has enough of them
    for n in (1, 2):
        for name in ("scorecard_tasks", "scorecard_nodes", "scorecard_tools"):
            tb[name] += [dict(r, exploration_id=70 + n, id=r.get("id", 0) + 1000 * n)
                         for r in tables()[name] if r["exploration_id"] == 70]
    if edit:
        edit(tb)

    def run(argv, stdin, timeout_s):
        if "image" in argv:
            return RunResult(0, f"{B}{'0' * 52}\n".encode(), b"")
        if "inspect" in argv and not panel:
            return RunResult(1, b"", b"No such object")
        if "inspect" in argv:
            return RunResult(0, f"1970-01-01T00:00:50Z {A}{'0' * 52}\n".encode(), b"")
        name = stdin.decode("utf-8").split("\n", 1)[0].removeprefix("-- extract: ")
        return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
    monkeypatch.setattr(cli, "subprocess_runner", run)
    monkeypatch.setattr(cli, "make_loci_client", lambda: fake)
    builds = tmp_path / "builds.toml"
    builds.write_text(f'[images]\n"{A}" = "alpha"\n{extra}', encoding="utf-8")
    return cli.main(["scorecard", "--data-dir", str(tmp_path / "d"), "--builds", str(builds),
                     "--investigation", INV, *args])


def test_cli_counts_what_became_of_a_rewrite(monkeypatch, tmp_path, capsys):
    """The rewrite of goal 1 (task 7), asked again later in the same task and proven; and the staging manifests in
    <data-dir>/inputs/staging, which next-slate and recall read too, decide whether it is taken at all."""
    written = tmp_path / "d" / "inputs" / "rewrites"
    written.mkdir(parents=True)
    (written / "a.jsonl").write_text(json.dumps({
        "original": 1, "question": "Which N fills the ring?", "path": "src/ring.c:N",
        "acceptance": "Quote the line of N. Negative: N is not defined."}) + "\n", encoding="utf-8")
    proof = [_node(1000, "goal", "met", "Which N fills the ring?"), _fact(1500, "verified", "recorded_activity")]
    edges = [{"src_id": 1500, "dst_id": 1000, "rel": "proves"}]

    def run():
        assert _cli(monkeypatch, tmp_path, Loci(), edit=lambda tb: (tb["scorecard_nodes"].extend(proof),
                                                                    tb["exploration_edges"].extend(edges))) == 0
        got = json.loads(capsys.readouterr().out)["rewrites"]
        return got["proven"], got["returned"], got["originals_proven"]
    assert run() == (1, 0, 1)
    staging = tmp_path / "d" / "inputs" / "staging"
    staging.mkdir()
    row = {"path": "src/other.c", "sha256": "0" * 64, "size": 1, "source": "x"}
    lane = S._task_lanes().get(7, "task-7")                     # the lane the shipped config gives task 7
    (staging / f"{lane}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert run() == (0, 1, 0)                                   # src/ring.c is not staged: returned


def test_cli_dry_run_writes_nothing(monkeypatch, tmp_path, capsys):
    fake, folder = Loci(), tmp_path / "d" / "scorecard"
    written = tmp_path / "d" / "inputs" / "rewrites"
    written.mkdir(parents=True)
    line = json.dumps({"original": 1, "question": "Which N fills the ring?", "path": "src/ring.c:N",
                       "acceptance": "Quote the line of N. Negative: N is not defined."})
    (written / "a.jsonl").write_text(line + "\n{\n", encoding="utf-8")
    assert _cli(monkeypatch, tmp_path, fake) == 0
    text = capsys.readouterr().out
    out = json.loads(text)
    assert (fake.calls, folder.exists()) == ([("export", INV)], False)
    assert (out["mode"], out["history"]) == ("dry_run", {"rows": 0, "append": 3})
    assert out["tasks"] == {"finished": 3, "never_ran": 1, "not_finished": 1, "settling": 1}
    assert out["by_build"]["alpha"]["task_ids"] == [7, 1007, 2007]
    assert (out["builds"]["panel_now"], out["builds"]["worker_now"], out["builds"]["workers_seen"]) == (
        "alpha", B, {"alpha": [B]})
    assert (out["warnings"], out["verdicts"]) == ([], {"rows": 0, "append": 0})
    assert out["all"]["measures"]["prove_goal_refused"] == {"bad": 9, "of": 15, "value": 0.6}
    assert out["refused"] == {"prove_goal": {"evidence_not_quoted": 9}, "report_planning_wait": {"not_a_prerequisite": 3}}
    assert out["rewrites"] == {"rewrites": 1, "returned": 0, "not_asked": 1, "not_met": 0, "inconclusive": 0,
                               "weak_proof": 0, "proven": 0, "originals": 1, "originals_proven": 0, "bad_lines": 1}
    assert out["loci"] == {"plan": {"open": 1, "supersede": 0, "resolve": 0, "reconcile": 0},
                           "measures": {"prove_goal_refused": "open"}}
    assert SECRET not in text

    assert _cli(monkeypatch, tmp_path, fake, "--write") == 0
    assert json.loads(capsys.readouterr().out)["loci"]["write"] == dict(NOTHING, open=1)
    assert _cli(monkeypatch, tmp_path, fake, "--write") == 0
    assert json.loads(capsys.readouterr().out)["history"] == {"rows": 3, "append": 0}
    assert len((folder / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert (folder / "build_starts.jsonl").read_text(encoding="utf-8") == \
        f'{{"at": 50.0, "image": "{A}", "schema": "{S.SCHEMA}", "worker": "{B}"}}\n'
    assert len(fake.stores) == 1
    assert SECRET not in json.dumps(fake.stores) + (folder / "history.jsonl").read_text(encoding="utf-8")


def test_cli_exit_code_reports_loci_failures(monkeypatch, tmp_path, capsys):
    fake = Loci()
    fake.down = ("prove_goal_refused",)
    assert _cli(monkeypatch, tmp_path, fake, "--write") == 2
    assert json.loads(capsys.readouterr().out)["loci"]["write"] == dict(NOTHING, failed=1)
    fake.down = ()
    assert _cli(monkeypatch, tmp_path, fake, "--write") == 0
    capsys.readouterr()

    class Down(Loci):
        def export(self, inv):
            raise LociError("loci investigation_export: ConnectError")
    (tmp_path / "x").mkdir()
    assert _cli(monkeypatch, tmp_path / "x", Down(), "--write") == 2
    got = capsys.readouterr()
    assert json.loads(got.out)["loci"] == "unreachable"
    assert got.err == "artex_distill: loci investigation_export: ConnectError; no finding was planned or written\n"
    assert len((tmp_path / "x" / "d" / "scorecard" / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert _cli(monkeypatch, tmp_path / "x", Down()) == 0                      # a dry run still reports


def test_cli_stores_in_the_investigation_of_the_artex_work():
    ap = __import__("argparse").ArgumentParser()
    S.add_parser(ap.add_subparsers())
    assert ap.parse_args(["scorecard", "--data-dir", "x"]).investigation == "artex-purple-team-2026-12"


def test_cli_warns_when_the_panel_is_gone_and_uses_the_start_it_remembers(monkeypatch, tmp_path, capsys):
    assert _cli(monkeypatch, tmp_path, Loci(), panel=False) == 0
    got = capsys.readouterr()
    warning = "panel container artex-artex-1 cannot be read: tasks of a new build get no build"
    assert json.loads(got.out)["warnings"] == [warning]
    assert got.err == f"artex_distill: warning: {warning}\n"
    assert list(json.loads(got.out)["by_build"]) == ["unattributed"]
    assert _cli(monkeypatch, tmp_path, Loci(), "--write") == 0
    capsys.readouterr()
    (tmp_path / "d" / "scorecard" / "history.jsonl").unlink()   # so the build can only come from build_starts.jsonl
    assert _cli(monkeypatch, tmp_path, Loci(), panel=False) == 0
    assert list(json.loads(capsys.readouterr().out)["by_build"]) == ["alpha"]


def test_cli_credits_no_build_before_the_oldest_log_row(monkeypatch, tmp_path, capsys):
    def pruned(at):
        return lambda tb: tb["scorecard_starts"][0].update(at=at)
    assert _cli(monkeypatch, tmp_path, Loci(), edit=pruned(100.0)) == 0
    assert list(json.loads(capsys.readouterr().out)["by_build"]) == ["alpha"]
    assert _cli(monkeypatch, tmp_path, Loci(), edit=pruned(100.5)) == 0
    assert list(json.loads(capsys.readouterr().out)["by_build"]) == ["unattributed"]


def test_cli_skips_and_reports_damaged_state_files(monkeypatch, tmp_path, capsys):
    folder = tmp_path / "d" / "scorecard"
    assert _cli(monkeypatch, tmp_path, Loci(), "--write") == 0
    capsys.readouterr()
    for name, line in (("build_starts.jsonl", {"at": "x", "image": A}), ("history.jsonl", {"m": 3}), ("verdicts.jsonl", {})):
        with open(folder / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(line, schema=S.SCHEMA)) + "\nnot json\n")
    assert _cli(monkeypatch, tmp_path, Loci(), "--write") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["warnings"] == [f"2 damaged line(s) skipped in {n}" for n in
                               ("build_starts.jsonl", "history.jsonl", "verdicts.jsonl")]
    assert (out["history"], list(out["by_build"])) == ({"rows": 3, "append": 0}, ["alpha"])


def test_cli_keeps_a_verdict_and_never_tests_again(monkeypatch, tmp_path, capsys):
    folder = tmp_path / "d" / "scorecard"
    S._append_jsonl(folder / "history.jsonl", _sides(15, 2))
    assert _cli(monkeypatch, tmp_path, Loci()) == 0             # the shipped config asks for 8 tasks a side
    assert json.loads(capsys.readouterr().out)["verdicts"] == {"rows": 0, "append": 0}
    text = (CONFIG_DIR / "scorecard.toml").read_text(encoding="utf-8")
    small = tmp_path / "small.toml"
    small.write_text(text.replace("tasks_per_build = 8", "tasks_per_build = 6"), encoding="utf-8")
    args = ("--config", str(small))
    assert _cli(monkeypatch, tmp_path, Loci(), *args) == 0
    assert json.loads(capsys.readouterr().out)["verdicts"] == {"rows": 0, "append": 2}      # all kinds, and this kind
    assert not (folder / "verdicts.jsonl").exists()
    assert _cli(monkeypatch, tmp_path, Loci(), "--write", *args) == 0
    capsys.readouterr()
    with open(folder / "history.jsonl", "a", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in _sides(15, 20, of=21)[6:])
    assert _cli(monkeypatch, tmp_path, Loci(), "--write", *args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdicts"] == {"rows": 2, "append": 0}
    got = [c for c in out["compare"]["results"] if c["kind"] == KIND and c["state"] == "judged"]
    # no start of B is known, so it is the older one
    assert [(c["old"], c["new"], c["recorded"], c["measures"]["tool_errors"]["old"]) for c in got] == [
        (B, "alpha", True, 0.125)]


def _small(tmp_path):
    """The shipped config with 6 tasks a side."""
    text = (CONFIG_DIR / "scorecard.toml").read_text(encoding="utf-8")
    small = tmp_path / "small.toml"
    small.write_text(text.replace("tasks_per_build = 8", "tasks_per_build = 6"), encoding="utf-8")
    return "--config", str(small)


def test_cli_lists_an_unanswered_worse_verdict_and_holds_its_gap(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(S.SKIP_ENV, raising=False)
    S._append_jsonl(tmp_path / "d" / "scorecard" / "history.jsonl", _sides(15, 2))     # alpha is worse than B
    args, fake = _small(tmp_path), Loci()

    def run(*more, **kw):
        assert _cli(monkeypatch, tmp_path, fake, *args, *more, **kw) == 0
        return json.loads(capsys.readouterr().out)
    want = [_worse("alpha", B, 6.0)]
    dry = run()
    assert (dry["unanswered_worse"], "worse_gaps" in dry) == (want, False)
    assert [c for c in fake.calls if c[0] == "start"] == []
    out = run("--write")
    assert (out["unanswered_worse"], out["worse_gaps"]) == (want, _held(open=1))
    assert [s["investigation_id"] for s in fake.stores if "gap_key" in s["metadata"]] == [GAPS]
    out = run("--write")
    assert (out["unanswered_worse"], out["worse_gaps"]) == (want, _held())
    answer = ('[[response]]\nbuild = "alpha"\nmeasure = "tool_errors"\nkind = "goal:source:plain"\n'
              'action = "fixed_forward"\nref = "PR 2"\nwhy = "w"\nat = 2026-12-26T00:00:00Z\n')
    out = run("--write", extra=answer)
    assert (out["unanswered_worse"], out["worse_gaps"]) == ([], _held(resolve=1))


def test_cli_exit_code_reports_a_gap_that_was_not_held(monkeypatch, tmp_path, capsys):
    S._append_jsonl(tmp_path / "d" / "scorecard" / "history.jsonl", _sides(15, 2))
    args, fake = _small(tmp_path), Loci()
    fake.down = ("tool_errors",)                                # refuses the gap; no finding is of this measure
    assert _cli(monkeypatch, tmp_path, fake, "--write", *args) == 2
    out = json.loads(capsys.readouterr().out)
    assert (out["worse_gaps"], out["loci"]["write"]) == (_held(failed=1), dict(NOTHING, open=1))


@pytest.mark.parametrize("env, against", [(None, B), ("1", B), ("0", C)])
def test_cli_environment_turns_the_skip_off(monkeypatch, tmp_path, capsys, env, against):
    monkeypatch.delenv(S.SKIP_ENV, raising=False)
    if env is not None:
        monkeypatch.setenv("LOCI_SCORECARD_SKIP_WORSE_BASELINE", env)
    # B and C have no known start, so both are older than alpha: B, C (worse than B), alpha (equal to C)
    rows = [row(100 * n + i, build, tool_errors=(bad + i % 2, 20))
            for n, (build, bad) in enumerate(((B, 2), (C, 15), (A, 15))) for i in range(1, 7)]
    S._append_jsonl(tmp_path / "d" / "scorecard" / "history.jsonl", rows)
    assert _cli(monkeypatch, tmp_path, Loci(), *_small(tmp_path)) == 0
    out = json.loads(capsys.readouterr().out)
    assert [c["old"] for c in out["compare"]["results"] if c["new"] == "alpha" and c["kind"] == KIND] == [against]
