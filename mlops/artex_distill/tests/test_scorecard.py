"""scorecard.py on a synthetic extract and a recording fake Loci that keeps the server's provenance rule.

Proving mutations (each run, each turned the named test red, each reverted):
  * compute: strong proof ignores the outcome                    -> test_task_row_counts
  * compute: drop the settle check                               -> test_only_finished_quiet_tasks_get_a_row
  * repeats: drop the shared-goal / finished-before / file check -> test_repeat_rule
  * repeats: count intents that produced nothing                 -> test_repeat_rule
  * repeats: do not normalize hyphens                            -> test_repeat_rule
  * refusal_class: constant                                      -> test_refusal_classes
  * attribute: first known image wins                            -> test_attribution
  * attribute: ignore unknown starts / the pruned log            -> test_attribution
  * timeline: drop labels that have no log line                  -> test_timeline_matches_labels_to_log_lines
  * timeline: a line takes the first label in reach              -> test_timeline_matches_labels_to_log_lines
  * compare: ignore min_tasks / min_samples / Holm               -> the three test_compare_* tests
  * compare: swap helped and hurt                                -> test_compare_calls_a_large_change
  * merge: ignore the history / append every row                 -> test_history_*
  * _append_jsonl: do not repair a torn line                     -> test_history_survives_a_torn_line
  * plan: drop the material-change / same-window check           -> test_no_churn_*
  * plan: ignore a person's closure or retraction                -> test_a_closed_measure_is_never_stored_again
  * plan: resolve on the newest window alone                     -> test_resolved_after_enough_tasks_under_the_threshold
  * plan: a person's "fixed" does not move the window            -> test_a_person_fixed_it_so_only_later_tasks_count
  * plan: no reconcile                                           -> test_cut_short_supersede_is_finished
  * store_args: tier deterministic_derived                       -> test_opens_one_finding_per_measure_over_its_threshold
  * write: stop at the first failure                             -> test_one_failed_store_does_not_block_the_rest
  * run: write files in a dry run / exit 0 on a failed store     -> the two test_cli_* tests
"""
import copy
import json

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
CFG = {"settle_seconds": 900, "statuses": ["done", "failed"], "min_tasks": 6, "alpha": 0.05, "window_tasks": 3,
       "window_min_tasks": 2, "resolve_after": 2, "material_change": 0.2,
       "measures": {m: {"threshold": 0.5, "min_samples": 10, "reason": f"why {m}"}
                    for m in (*S.MEASURES, "tool_errors_one_tool")}}


# ------------------------------------------------------------------ fixture

def _node(i, kind, state="done", title=None, at=100.0, done=None, **kw):
    return {"id": i, "exploration_id": 70, "kind": kind, "state": state, "created_epoch": at, "completed_epoch": done,
            "title": title, "outcome": None, "provenance": None, **kw}


def _fact(i, outcome, provenance):
    return _node(i, "fact", "confirmed", outcome=outcome, provenance=provenance)


def _task(i, x, status="done", **kw):
    return {"id": i, "exploration_id": x, "status": status, "task_mode": "goal", "coverage_enabled": False,
            "removed": False, "created_epoch": 90, "completed_epoch": 200.0, "first_epoch": 100.0, "last_epoch": 210.5,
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
            {"src_id": 22, "dst_id": 2, "rel": "spawns"}, {"src_id": 10, "dst_id": 20, "rel": "yields"}],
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


def row(task, build=A, finished=None, kind="goal:source:plain", state="attributed", tools=None, **m):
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
        known = {f["id"] for f in self.findings}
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
        "goals_not_met": [1, 3], "goals_weak_proof": [1, 2], "facts_unrecorded": [2, 4], "intents_repeat": [2, 9],
        "tool_errors": [6, 14], "prove_goal_refused": [3, 5], "planning_wait_refused": [1, 1],
        "llm_failed": [3, 20], "tokens_per_proven_goal": [700, 1], "guard_denied": [2, 14]}
    assert r["tools"] == {"Bash": [1, 7], "other": [1, 1], "prove_goal": [3, 5], "report_planning_wait": [1, 1]}
    assert r["refused"] == {"prove_goal": {"evidence_not_quoted": 3}, "report_planning_wait": {"not_a_prerequisite": 1}}
    assert (r["kind"], r["finished"], r["build_state"], r["build"]) == ("goal:source:plain", 210.5, "attributed", A)
    assert SECRET not in json.dumps(rows)


def test_only_finished_quiet_tasks_get_a_row():
    tb = tables()
    rows, states = S.compute(tb, CFG, [], 10.0)
    assert [r["task"] for r in rows] == [7]                    # task 10 was last active 899.5 s ago
    assert states == {"finished": 1, "not_finished": 1, "never_ran": 1, "settling": 1}
    tb["scorecard_tasks"][3]["now_epoch"] = 1110.5
    assert [r["task"] for r in S.compute(tb, CFG, [], 10.0)[0]] == [7, 10]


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


@pytest.mark.parametrize("goals, want", [
    (["a in x/y.c", "b in z.py", "c"], "goal:source:plain"), (["q of heb.bin", "FUN_1c", "z.py"], "goal:binary:plain"),
    (["a", "b.c"], "goal:varied:plain"), (["what", "why"], "goal:free:plain"), ([], "goal:no-goals:plain")])
def test_task_kind(goals, want):
    assert S.task_kind({"task_mode": "goal", "coverage_enabled": False}, goals) == want


def test_task_kind_keeps_modes_apart():
    assert S.task_kind({"task_mode": "goal", "coverage_enabled": True}, ["x.c"]) == "goal:source:coverage"
    assert S.task_kind({"task_mode": f"a {SECRET}", "coverage_enabled": False}, ["x.c"]) == "other:source:plain"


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
    # 2026-12-21T01:08:49Z, the move to batch 96f3c0c, and the start before it
    assert by_start[1797815329.0] == "sha256:1f7de0bdebfd"
    assert by_start[1797814414.0] == "sha256:6eb9b68ce019"
    assert (names["sha256:1f7de0bdebfd"], names["sha256:6eb9b68ce019"]) == ("batch-96f3c0c", "pre-batch")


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


# ------------------------------------------------------------------ comparison

def _sides(old, new, n_old=6, n_new=6, of=20, measure="tool_errors", **kw):
    return [row(i, A, **{measure: (old + i % 2, of)}, **kw) for i in range(1, n_old + 1)] + \
           [row(100 + i, B, **{measure: (new + i % 2, of)}, **kw) for i in range(1, n_new + 1)]


def _verdict(rows, cfg=CFG, measure="tool_errors"):
    (c,) = S.compare(rows, cfg, [A, B])
    return c["measures"][measure]


@pytest.mark.parametrize("old, new, verdict", [(15, 2, "helped"), (2, 15, "hurt"), (8, 8, "no_difference_shown")])
def test_compare_calls_a_large_change(old, new, verdict):
    got = _verdict(_sides(old, new))
    assert (got["verdict"], got["old"], got["new"]) == (verdict, (old + .5) / 20, (new + .5) / 20)
    assert got["p"] == (1.0 if old == new else round(2 / 924, 5))


def test_compare_needs_enough_tasks():
    assert _verdict(_sides(15, 2, n_new=5)) == {"verdict": "not_enough_data", "tasks": [6, 5], "samples": [120, 100]}
    assert _verdict(_sides(15, 2, n_old=5)) == {"verdict": "not_enough_data", "tasks": [5, 6], "samples": [100, 120]}


def test_compare_needs_enough_samples():
    cfg = copy.deepcopy(CFG)
    cfg["measures"]["tool_errors"]["min_samples"] = 121
    assert _verdict(_sides(15, 2), cfg) == {"verdict": "not_enough_data", "tasks": [6, 6], "samples": [120, 120]}
    cfg["measures"]["tool_errors"]["min_samples"] = 120
    assert _verdict(_sides(15, 2), cfg)["verdict"] == "helped"


def test_compare_corrects_for_the_number_of_measures():
    pairs_old, pairs_new = [9, 9, 9, 9, 9, 3], [2, 2, 2, 2, 2, 9]        # p between 0.05 / 2 and 0.05
    one = [row(i, A, tool_errors=(b, 20)) for i, b in enumerate(pairs_old)] + \
          [row(10 + i, B, tool_errors=(b, 20)) for i, b in enumerate(pairs_new)]
    p = _verdict(one)["p"]
    cfg = dict(CFG, alpha=p)
    assert _verdict(one, cfg)["verdict"] == "helped"
    two = copy.deepcopy(one)
    for i, r in enumerate(two):
        r["m"]["llm_failed"] = [5 + i % 2, 20]
    assert _verdict(two, cfg)["verdict"] == "no_difference_shown"
    assert _verdict(two, dict(cfg, alpha=2 * p))["verdict"] == "helped"


def test_compare_leaves_out_other_kinds_and_mixed_tasks():
    rows = _sides(15, 2, n_new=5)
    assert _verdict([*rows, row(200, B, tool_errors=(2, 20))])["verdict"] == "helped"
    assert _verdict([*rows, row(200, state="mixed", tool_errors=(2, 20))])["verdict"] == "not_enough_data"
    got = S.compare([*rows, row(200, B, kind="goal:binary:plain", tool_errors=(2, 20))], CFG, [A, B])
    assert [(c["kind"], c["tasks"], c["measures"]["tool_errors"]["verdict"]) for c in got] == [
        ("goal:binary:plain", [0, 1], "not_enough_data"), ("goal:source:plain", [6, 5], "not_enough_data")]


def test_permutation_p_is_deterministic_past_the_exact_limit():
    a, b = [(9, 20)] * 12, [(2, 20)] * 12                      # 2.7 million splits: sampled, not enumerated
    assert S.permutation_p(a, b) == 1 / (1 + S.MAX_SPLITS)
    assert S.permutation_p(a, a) == 1.0


# ------------------------------------------------------------------ history

def test_history_is_appended_once_and_outlives_the_task(tmp_path):
    path, tb = tmp_path / "h.jsonl", tables()
    rows, _ = S.compute(tb, CFG, [(50.0, A)], 10.0)
    _, fresh = S.merge(rows, tb["scorecard_tasks"], [])
    S._append_jsonl(path, fresh)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    history, bad = S._read_jsonl(path)
    assert (history, bad) == (rows, 0)
    assert S.merge(rows, tb["scorecard_tasks"], history) == (rows, [])
    assert S.merge([], [], history) == (rows, [])                              # deleted from ARTEX
    assert S.merge([], tb["scorecard_tasks"], history) == ([], [])             # running again: not finished
    purged = [dict(rows[0], m={m: [0, 0] for m in S.MEASURES})]
    archived = [dict(tb["scorecard_tasks"][0], removed=True)]
    assert S.merge(purged, archived, history) == (rows, [])                    # archived: activity purged
    assert S.merge(purged, tb["scorecard_tasks"], history) == (purged, [])     # still held: the database wins
    assert S.merge([], [], [dict(rows[0], schema="artex-scorecard/v0")]) == ([], [])


def test_history_keeps_a_build_whose_start_left_the_log():
    known, lost = row(7), row(7, state="unattributed")
    live = [{"id": 7, "created_epoch": 90, "removed": False}]
    assert S.merge([lost], live, [known])[0] == [known]
    assert S.merge([known], live, [lost])[0] == [known]                        # labelled later


def test_history_survives_a_torn_line(tmp_path):
    path = tmp_path / "h.jsonl"
    path.write_text('{"task": 1}\n{"task": 2, "cre', encoding="utf-8")
    S._append_jsonl(path, [{"task": 3}])
    assert S._read_jsonl(path) == ([{"task": 1}, {"task": 3}], 1)


# ------------------------------------------------------------------ Loci

def test_opens_one_finding_per_measure_over_its_threshold():
    fake = Loci()
    rows = [row(i, intents_repeat=(8, 10), llm_failed=(1, 10), tools={"Read": [9, 9], "Bash": [1, 9], "other": [9, 9],
                                                                      "prove_goal": [9, 9]}) for i in (1, 2, 3)]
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
    assert fake.stores[1]["derived_from"] == ["fid-001"]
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


@pytest.mark.parametrize("how", ["wontfix", "intentional", "retracted"])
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


def test_findings_of_the_recall_lane_are_left_alone():
    fake = Loci()
    fake.findings.append({"id": "r-1", "ts": "2026-12-21T00:00:00+00:00", "tags": ["artex", "recall-v1"],
                          "metadata": {"kind": "goal", "measure": "intents_repeat"}, "resolution": "wontfix"})
    assert sync(fake, repeat_rows(9, 9, 9))[0] == dict(NOTHING, open=1)
    assert fake.resolves == []


# ------------------------------------------------------------------ config

def test_shipped_config_loads_and_explains_every_threshold():
    cfg = S.load_config(CONFIG_DIR / "scorecard.toml")
    assert {m: r["threshold"] for m, r in cfg["measures"].items()} == {
        "goals_not_met": 0.15, "goals_weak_proof": 0.10, "facts_unrecorded": 0.50, "intents_repeat": 0.50,
        "tool_errors": 0.10, "tool_errors_one_tool": 0.50, "prove_goal_refused": 0.25, "planning_wait_refused": 0.50,
        "llm_failed": 0.10, "tokens_per_proven_goal": 5000000, "guard_denied": 0.02}
    assert (cfg["min_tasks"], cfg["alpha"], cfg["window_tasks"], cfg["resolve_after"], cfg["material_change"]) == (
        6, 0.05, 5, 3, 0.2)


@pytest.mark.parametrize("old, new, message", [
    ("min_tasks = 6", "min_tasks = 1", r"\[compare\]: min_tasks must be a whole number from 2"),
    ("alpha = 0.05", "alpha = 5", r"\[compare\]: alpha must be a number from 0 to 1"),
    ("window_min_tasks = 3", "window_min_tasks = 9", r"window_min_tasks must be a whole number from 1 to 5"),
    ("[measure.guard_denied]", "[measure.guard_dennied]", r"\[measure\.\*\] must be exactly"),
    ('reason = "Above one half ARTEX', 'why = "Above one half ARTEX', r"\[measure\.intents_repeat\]: reason is required")])
def test_config_errors(tmp_path, old, new, message):
    text = (CONFIG_DIR / "scorecard.toml").read_text(encoding="utf-8")
    p = tmp_path / "scorecard.toml"
    p.write_text(text, encoding="utf-8")
    assert S.load_config(p)["min_tasks"] == 6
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


# ------------------------------------------------------------------ command

def _cli(monkeypatch, tmp_path, fake, *args):
    tb = tables()
    # two more finished tasks like task 7, so the window has enough of them
    for n in (1, 2):
        for name in ("scorecard_tasks", "scorecard_nodes", "scorecard_tools"):
            tb[name] += [dict(r, exploration_id=70 + n, id=r.get("id", 0) + 1000 * n)
                         for r in tables()[name] if r["exploration_id"] == 70]
    argvs = []

    def run(argv, stdin, timeout_s):
        argvs.append(argv)
        if "inspect" in argv:
            return RunResult(0, f"1970-01-01T00:00:50Z {A}{'0' * 52}\n".encode(), b"")
        name = stdin.decode("utf-8").split("\n", 1)[0].removeprefix("-- extract: ")
        return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
    monkeypatch.setattr(cli, "subprocess_runner", run)
    monkeypatch.setattr(cli, "make_loci_client", lambda: fake)
    builds = tmp_path / "builds.toml"
    builds.write_text(f'[images]\n"{A}" = "alpha"\n', encoding="utf-8")
    return cli.main(["scorecard", "--data-dir", str(tmp_path / "d"), "--builds", str(builds),
                     "--investigation", INV, *args])


def test_cli_dry_run_writes_nothing(monkeypatch, tmp_path, capsys):
    fake, folder = Loci(), tmp_path / "d" / "scorecard"
    assert _cli(monkeypatch, tmp_path, fake) == 0
    text = capsys.readouterr().out
    out = json.loads(text)
    assert (fake.calls, folder.exists()) == ([("export", INV)], False)
    assert (out["mode"], out["history"]) == ("dry_run", {"rows": 0, "append": 3, "bad_lines": 0})
    assert out["tasks"] == {"finished": 3, "never_ran": 1, "not_finished": 1, "settling": 1}
    assert out["by_build"]["alpha"]["task_ids"] == [7, 1007, 2007]
    assert out["all"]["measures"]["prove_goal_refused"] == {"bad": 9, "of": 15, "value": 0.6}
    assert out["refused"] == {"prove_goal": {"evidence_not_quoted": 9}, "report_planning_wait": {"not_a_prerequisite": 3}}
    assert out["loci"] == {"plan": {"open": 1, "supersede": 0, "resolve": 0, "reconcile": 0},
                           "measures": {"prove_goal_refused": "open"}}
    assert SECRET not in text

    assert _cli(monkeypatch, tmp_path, fake, "--write") == 0
    assert json.loads(capsys.readouterr().out)["loci"]["write"] == dict(NOTHING, open=1)
    assert _cli(monkeypatch, tmp_path, fake, "--write") == 0
    assert json.loads(capsys.readouterr().out)["history"] == {"rows": 3, "append": 0, "bad_lines": 0}
    assert len((folder / "history.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    assert (folder / "build_starts.jsonl").read_text(encoding="utf-8") == f'{{"at": 50.0, "image": "{A}"}}\n'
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
