"""next_slate.py: open and weakly proven goals -> a reviewable slate, on small synthetic extracts.

Proving mutations (each run on its own, each turned the test above it red, each reverted):
  test_candidates_are_quiet_open_goals_and_weak_ones
      weak dropped; settled ignored.
  test_only_a_later_proven_goal_answers
      later = any; weak counts as answered; merged before answered; first answer chosen; first merge chosen.
  test_uncertain_pairs_are_listed_and_kept
      no lane check; similar -> same; identifiers -> same; no place check; place: file only; a goal with no
      place matches every place; no acceptance check; no qualifier check; any capital label stripped; pair not
      marked in the slate.
  test_a_persons_verdict_settles_a_pair
      verdict ignored.
  test_unrelated_and_same_task_goals_are_not_paired
      same-task goals paired.
  test_reason_classes
      blocked always decides; provenance ignored; blocker tie: last wins.
  test_repo_present_is_not_a_goal
      not_a_goal ignored.
  test_blocked_goal_is_held_until_a_change
      blocker does not hold; changes ignored; change lanes ignored; change class ignored.
  test_repeat_failures_are_capped_until_a_change
      no cap.
  test_missing_anchor_is_marked_not_invented
      last source line wins; unmarked; other lane supplies the anchor; slate of no lane used; empty rest matches
      any line; any remaining text; half words match; source file check.
  test_known_facts_are_recorded_ones_only
      unverified facts let in; no known limit; pre-close eligible; known oldest first.
  test_artex_text_is_redacted_flattened_and_bounded
      no cut; control chars kept.
  test_bad_config_is_an_error
      lane dup unchecked; same as a string; pair without why; future change; verdict value unchecked; verdict
      without why; pair twice.
  test_slate_line_format_and_claim_key
      acceptance cut at Source; no how to work; slate: anchors note missing; manifest: anchors note missing.
  test_dismissed_facts_are_gone
      dismissed facts kept.
  test_an_intent_that_numbers_its_goals_serves_all_of_them
      goal numbers with labels not read.
  test_unlabelled_recorded_proof_goes_to_a_person / test_label_comes_before_the_cap_and_blockers_and_a_verdict_decides
      no label.
  test_label_comes_before_the_cap_and_blockers_and_a_verdict_decides
      rerun verdict ignored by label; rerun verdict ignored by the cap; label after the cap; answered verdict
      ignored; unknown verdict goal.
  test_unlabelled_recorded_proof_goes_to_a_person
      unrecorded proof goes to label; partly labelled proof goes to label; label row: other goals left out;
      label row: unrecorded shown; label row: negatives not first.
  test_a_question_still_being_worked_on_is_not_proposed
      running question proposed; running weak goal proposed; running: exact question only.
  test_only_certain_repeats_count_toward_the_cap
      uncertain repeats counted.
  test_common_names_do_not_pair_goals
      RARE off; RARE 3.
  test_a_secret_split_by_an_invisible_character_is_redacted
      strip after redaction; blank letters kept.
  test_a_secret_joined_by_a_removed_marker_is_redacted
      no second redaction.
  test_held_dropped_and_pairs_are_bounded
      unbounded question in held and dropped; unbounded question in pairs; unbounded acceptance in dropped.
  test_held_dropped_pairs_and_label_files_are_cleaned_too
      raw text in facts.
  test_dropped_goal_shows_what_answered_it
      dropped without proof; dropped without the other acceptance.
  test_a_goals_own_words_win_over_the_authored_line
      source symbol check; authored acceptance wins.
  test_render_runs_the_self_check
      self check not called.
  test_unchanged_content_writes_nothing
      8 digits are enough; always write.
  test_cli_prints_aggregates_and_only_selects
      default slates: every file; default slates: none.
  test_a_listed_pair_says_when_the_other_goal_waits_for_a_label
      label state not shown.
"""
import json
import shutil
from datetime import datetime, timezone

import pytest

from mlops.artex_distill import cli, next_slate as S
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.extract_artex import RunResult

from .test_recall import _node, _task

CONFIG = """
max_failures = 2
pair_overlap = 0.5
max_known_per_goal = 3
how_to_work = ["Quote one raw line."]
not_a_goal = ['^is the repo present']
[[blocker]]
class = "target_unreachable"
pattern = 'connection refused'
needs = "a route to the target"
[[blocker]]
class = "emulator_unsupported_operation"
pattern = 'UnimplementedCallOther'
needs = "an emulator operation"
[[lane]]
name = "repo"
tasks = [1, 2, 3]
source_slates = ["old-rendered.txt"]
title = "Repo goals"
target = "[targetless] audit of the fixture"
repo = "fixture-fw"
commit = "65e11051"
[[lane]]
name = "web"
tasks = [4]
source_slates = ["web-rendered.txt"]
title = "Web goals"
target = "http://fixture only"
"""


class Artex:
    """Builds the three recall extracts. Task n is exploration n; its nodes are numbered by the test."""

    def __init__(self):
        self.tasks, self.nodes, self.edges, self.n = {}, [], [], 9000

    def goal(self, i, task, title, state="open", settled=True, status="done"):
        self.tasks.setdefault(task, dict(_task(task, task, settled=settled), status=status))
        self.nodes.append(_node(i, "goal", state, x=task, title=title))
        return self

    def fact(self, i, goal, outcome, title="a fact", recorded=True, proves=False, epoch=None, detail=None):
        x = next(n["exploration_id"] for n in self.nodes if n["id"] == goal)
        self.n += 1
        self.nodes += [_node(self.n, "intent", "done", x=x, title=f"serves goal #{goal}: look"),
                       _node(i, "fact", x=x, title=title, outcome=outcome, detail=detail,
                             provenance="recorded_activity" if recorded else "unverified")]
        if epoch is not None:
            self.nodes[-1]["created_epoch"] = epoch
        self.edges.append({"src_id": self.n, "dst_id": i, "rel": "yields"})
        if proves:
            self.edges.append({"src_id": i, "dst_id": goal, "rel": "proves"})
        return self

    def proven(self, i, task, title):
        return self.goal(i, task, title, "met").fact(i + 5000, i, "verified", proves=True)

    def tables(self):
        return {"recall_tasks": list(self.tasks.values()), "recall_nodes": self.nodes, "exploration_edges": self.edges}


def policy(tmp_path, extra=""):
    p = tmp_path / "next_slate.toml"
    p.write_text(CONFIG + extra, encoding="utf-8")
    return S.load_policy(p, now=datetime(2027, 1, 1, tzinfo=timezone.utc))


def verdict(goal, said):
    return f'\n[[verdict]]\ngoal = {goal}\nis = "{said}"\nwhy = "read by hand"\n'


def decided(ax, pol):
    """({goal id: Item}, [(a, b, why)])"""
    items, pairs = S.decide(S.read_graph(ax.tables(), pol), pol)
    return {it.goal.id: it for it in items}, [(p["a"], p["b"], p["why"]) for p in pairs]


def rendered(ax, pol, sources=()):
    graph = S.read_graph(ax.tables(), pol)
    return S.render(*S.decide(graph, pol), graph, pol, S.source_index(sources, pol))


def goal_lines(files, name="slate_repo.txt"):
    return [ln for ln in files[name].decode("utf-8").splitlines() if ln.startswith("G")]


def rows(files, name):
    return [json.loads(ln) for ln in files[name].decode("utf-8").splitlines()]


# ------------------------------------------------------------------ selection

def test_candidates_are_quiet_open_goals_and_weak_ones(tmp_path):
    ax = (Artex().goal(10, 1, "Is the lane mapped?")
          .goal(11, 1, "Is the clock right?", "met").fact(21, 11, "incomplete", proves=True)
          .goal(12, 1, "Does the fan spin?", "met").fact(22, 12, None, proves=True)
          .goal(14, 1, "Is there a proof at all?", "met")
          .proven(13, 1, "Is the ring full?")
          .goal(30, 3, "Is this task still running?", settled=False))
    ax.goal(15, 1, "Is negative an answer?", "met").fact(25, 15, "negative", proves=True)
    got, _ = decided(ax, policy(tmp_path))
    assert {i: it.cls for i, it in got.items()} == {
        10: "unknown", 11: "incomplete_proof", 12: "proof_without_outcome", 14: "no_proving_fact"}
    assert {i: it.disposition for i, it in got.items()} == {10: "run", 11: "run", 12: "label", 14: "run"}


def test_repo_present_is_not_a_goal(tmp_path):
    ax = Artex().goal(10, 1, "G0: Is the repo present in the sandbox?").goal(11, 1, "Is the repo map present?")
    got, _ = decided(ax, policy(tmp_path))
    assert {i: it.disposition for i, it in got.items()} == {10: "not_a_goal", 11: "run"}


# ------------------------------------------------------------------ the same question asked again

def test_only_a_later_proven_goal_answers(tmp_path):
    full = "Is the ring full when both pointers match? Path: core/ring.c:full. Acceptance: quote it."
    ax = (Artex().goal(10, 1, "F1: " + full)
          .goal(11, 1, "Does the clock tick at 48 kHz?")
          .proven(12, 1, "Which slot holds the marker?")
          .goal(13, 1, "Who drives the bus?")
          .proven(20, 2, "[ck:0011aabb] is the ring  full when both pointers match? Path: core/ring.c:full. Acceptance: Quote it")
          .goal(21, 2, "Does the clock tick at 48 kHz?", "met").fact(31, 21, "incomplete", proves=True)
          .goal(22, 2, "Which slot holds the marker?")
          .proven(23, 2, "Who drives the bus?").goal(24, 2, "Who feeds the dog?")
          .goal(33, 3, "Who drives the bus?").proven(34, 3, "F1: " + full))
    ax.goal(35, 3, "Does the clock tick at 48 kHz?")
    got, pairs = decided(ax, policy(tmp_path))
    assert {i: (it.disposition, it.by) for i, it in got.items()} == {
        10: ("answered", 34),             # two later answers: the latest one
        11: ("merged", 35),               # two later candidates: the latest one carries all attempts
        13: ("answered", 23),             # answered wins over the later goal that is open again
        21: ("merged", 35),
        22: ("run", None),                # proven earlier, asked again later: kept, and listed for a person
        24: ("run", None), 33: ("held", None), 35: ("held", None)}
    assert (got[35].attempts, got[35].failures, got[33].failures) == ([11, 21, 35], 3, 2)
    assert pairs == [(22, 12, "answered_earlier"), (33, 23, "answered_earlier")]


@pytest.mark.parametrize("a, b, task_b, why", [
    ("What edge launches data? Path: rtl/tx.v:EDGE", "What edge launches data? Path: rtl/rx.v:EDGE", 2,
     "same_question_other_place"),
    ("What edge launches data? Path: rtl/tx.v:EDGE", "What edge launches data? Path: rtl/tx.v:FALL", 2,
     "same_question_other_place"),
    ("What edge launches data?", "What edge launches data? Path: rtl/rx.v:EDGE", 2, "same_question_other_place"),
    ("What edge launches data? Source: rtl/.", "What edge launches data? Path: rtl/rx.v:EDGE", 2,
     "same_question_other_place"),
    ("What edge launches data? Acceptance: the RTL lines", "What edge launches data? Acceptance: a scope trace", 2,
     "same_question_other_acceptance"),
    ("What edge launches data? Check array B.", "What edge launches data? Check array C.", 2,
     "same_question_other_qualifier"),
    ("What edge launches data? (Trace array B only) on card C (rev 2)", "What edge launches data?", 2,
     "same_question_other_qualifier"),
    ("What edge launches data?", "What edge launches data?", 4, "same_question_other_target"),
    ("DSP3: What edge launches data?", "DSP4: What edge launches data?", 2, "similar_wording"),
    ("Which edge launches the serial data word?", "Which edge launches the serial frame word?", 2, "similar_wording"),
    ("List what 0x240a58 and FUN_1c063c do", "Emulate FUN_1c063c up to entry 0x240a58, then stop and report", 2,
     "shared_identifiers"),
])
def test_uncertain_pairs_are_listed_and_kept(tmp_path, a, b, task_b, why):
    ax, pol = Artex().goal(10, 1, a).proven(20, task_b, b), policy(tmp_path)
    got, pairs = decided(ax, pol)
    assert (got[10].disposition, pairs) == ("run", [(10, 20, why)])
    files, _ = rendered(ax, pol)
    assert f"# G1 CHECK FIRST: goal 20 (task {task_b}, proven) may be the same question: {why}" in         files["slate_repo.txt"].decode("utf-8").splitlines()


@pytest.mark.parametrize("a, b", [
    ("What edge launches data? Check array B.", "What edge launches data? check array B"),
    ("G3: What edge launches data? Path: a.v:E. Acceptance: Quote it.",
     "C12: what edge launches  data? Path: a.v:E. Acceptance: quote it"),
])
def test_certain_pairs_drop_the_earlier_goal(tmp_path, a, b):
    got, pairs = decided(Artex().goal(10, 1, a).proven(20, 2, b), policy(tmp_path))
    assert (got[10].disposition, got[10].by, pairs) == ("answered", 20, [])


def test_a_listed_pair_says_when_the_other_goal_waits_for_a_label(tmp_path):
    ax = (Artex().goal(10, 1, "Is it on?").goal(20, 2, "Is it on? Path: a.c:b", "met").fact(50, 20, None, proves=True)
          .goal(11, 1, "Is it off?").goal(21, 2, "Is it off? Path: a.c:b"))
    text = rendered(ax, policy(tmp_path))[0]["slate_repo.txt"].decode("utf-8")
    assert [ln.split(" may ")[0] for ln in text.splitlines() if "CHECK FIRST" in ln] == [
        "# G1 CHECK FIRST: goal 20 (task 2, see label.jsonl)", "# G2 CHECK FIRST: goal 21 (task 2, not proven)",
        "# G3 CHECK FIRST: goal 11 (task 1, not proven)"]


def test_dropped_goal_shows_what_answered_it(tmp_path):
    ax = (Artex().goal(10, 1, "Confirm the fill. Acceptance: 192 entries.")
          .goal(20, 2, "Is the fill long? Acceptance: the loop count.", "met")
          .fact(50, 20, "verified", "it loops 23 times", detail="a.c:4", proves=True)
          .fact(51, 20, "verified", "served, did not prove"))
    said = '\n[[pair]]\na = 10\nb = 20\nsame = true\nwhy = "x"\n'
    row, = rows(rendered(ax, policy(tmp_path, said))[0], "dropped.jsonl")
    assert {k: row[k] for k in ("artex_goal", "by", "acceptance", "by_acceptance", "by_proof")} == {
        "artex_goal": 10, "by": 20, "acceptance": "192 entries.", "by_acceptance": "the loop count.",
        "by_proof": [{"fact": 50, "outcome": "verified", "text": "it loops 23 times | a.c:4 |"}]}


def test_common_names_do_not_pair_goals(tmp_path):
    ax = Artex().goal(10, 1, "Who writes reg_a and reg_b first?").proven(20, 2, "Can reg_b ever outlive its reg_a owner?")
    assert decided(ax, policy(tmp_path))[1] == [(10, 20, "shared_identifiers")]
    for i, q in enumerate(("Is reg_a red?", "Where is reg_a kept?", "Has reg_a a twin?")):     # now 5 goals name it
        ax.proven(30 + i, 3, q)
    assert decided(ax, policy(tmp_path))[1] == []


def test_unrelated_and_same_task_goals_are_not_paired(tmp_path):
    ax = (Artex().goal(10, 1, "What does fs_a.tar contain, names and sizes?")
          .goal(11, 1, "What does fs_b.tar contain, names and sizes?")
          .proven(20, 2, "Who feeds the watchdog?"))
    got, pairs = decided(ax, policy(tmp_path))
    assert ([it.disposition for it in got.values()], pairs) == (["run", "run"], [])


def test_a_persons_verdict_settles_a_pair(tmp_path):
    ax = (Artex().goal(10, 1, "Confirm the table has 192 entries").goal(11, 1, "What edge launches data?")
          .proven(20, 2, "Is the fill 192 long?").proven(21, 2, "What edge launches data?"))
    said = "".join(f'\n[[pair]]\na = {a}\nb = {b}\nsame = {s}\nwhy = "checked by hand"\n'
                   for a, b, s in ((10, 20, "true"), (11, 21, "false")))
    got, pairs = decided(ax, policy(tmp_path))
    assert {i: it.disposition for i, it in got.items()} == {10: "run", 11: "answered"}
    got, pairs = decided(ax, policy(tmp_path, said))
    assert ({i: it.disposition for i, it in got.items()}, pairs) == ({10: "answered", 11: "run"}, [])
    with pytest.raises(ArtexDistillError, match=r"a \[\[pair\]\] or \[\[verdict\]\] names 1 unknown goal node\(s\): \[99\]"):
        decided(ax, policy(tmp_path, '\n[[pair]]\na = 10\nb = 99\nsame = true\nwhy = "x"\n'))


# ------------------------------------------------------------------ still running

def test_a_question_still_being_worked_on_is_not_proposed(tmp_path):
    ax = (Artex().goal(10, 1, "Do lane_map and hook_asm agree on the frame size?")
          .goal(11, 1, "Is the fan on?").goal(12, 1, "Is the lid shut?").goal(13, 1, "Is it dark?")
          .goal(30, 3, "Does lane_map match hook_asm? Is the frame size 0x54 in both?", settled=False)    # reworded
          .goal(31, 3, "Is the fan on?", "met").fact(41, 31, None, proves=True)
          .proven(32, 3, "Is the lid shut?"))
    got, pairs = decided(ax, policy(tmp_path))
    assert {i: (it.disposition, it.by) for i, it in got.items()} == {
        10: ("running", 30), 11: ("running", 31), 12: ("answered", 32), 13: ("run", None), 31: ("running", 31)}
    assert got[10].held_for == "task 3 to finish: it still works on this question"
    assert pairs == [(10, 30, "shared_identifiers")]
    files, _ = rendered(ax, policy(tmp_path))
    assert [r["artex_goal"] for r in rows(files, "held.jsonl")] == [10, 11, 31]
    for t in ax.tasks.values():
        t["settled"] = True
    got, _ = decided(ax, policy(tmp_path))
    assert {i: it.disposition for i, it in got.items()} == {
        10: "run", 11: "merged", 12: "answered", 13: "run", 30: "run", 31: "label"}


# ------------------------------------------------------------------ answered, but nobody labelled it

def test_unlabelled_recorded_proof_goes_to_a_person(tmp_path):
    q = "Does any consumer parse the event?"
    ax = (Artex().goal(10, 1, q).fact(50, 10, "negative", "grep finds none").fact(51, 10, "verified", "guess", recorded=False)
          .goal(20, 2, q + " Path: hub/a.py:on_ev. Acceptance: name each consumer.", "met")
          .fact(52, 20, None, "one consumer", detail="a.py:9", proves=True)
          .fact(53, 20, "verified", "it is stored").fact(54, 20, "incomplete", "half")
          .goal(21, 2, "Is the proof only a guess?", "met").fact(55, 21, None, recorded=False, proves=True)
          .goal(22, 2, "Was one proof labelled?", "met").fact(56, 22, None, proves=True)
          .fact(57, 22, "incomplete", proves=True))
    got, _ = decided(ax, policy(tmp_path))
    assert {i: it.disposition for i, it in got.items()} == {10: "run", 20: "label", 21: "run", 22: "run"}
    files, agg = rendered(ax, policy(tmp_path))
    row, = rows(files, "label.jsonl")
    assert row == {
        "artex_goal": 20, "artex_task": 2, "question": q, "acceptance": "name each consumer.",
        "proving_facts": [{"fact": 52, "outcome": None, "text": "one consumer | a.py:9 |"}],
        "other_recorded_facts": [
            {"fact": 50, "outcome": "negative", "text": "grep finds none | |", "artex_goal": 10},     # contradicts
            {"fact": 53, "outcome": "verified", "text": "it is stored | |", "artex_goal": 20}],
        "verdict": 'add [[verdict]] goal = 20, is = "answered" or "rerun", why = ... to next_slate.toml'}
    assert (agg["dispositions"]["label"], [g["artex_goal"] for g in rows(files, "goals.jsonl")]) == (1, [10, 21, 22])


def test_label_comes_before_the_cap_and_blockers_and_a_verdict_decides(tmp_path):
    q = "Is the clock right?"
    ax = Artex().goal(10, 1, q, "met").fact(50, 10, None, proves=True)
    ax.goal(11, 1, "Is the ring full?", "met").fact(53, 11, None, proves=True)
    ax.goal(20, 2, q, "met").fact(51, 20, None, proves=True).fact(52, 20, "blocked", "connection refused")
    ax.goal(23, 2, "Is the ring full?", "met").fact(54, 23, None, proves=True)

    def state(extra=""):
        return {i: it.disposition for i, it in decided(ax, policy(tmp_path, extra))[0].items()}
    assert state() == {10: "merged", 11: "merged", 20: "label", 23: "label"}
    assert state(verdict(20, "answered") + verdict(11, "answered")) == {
        10: "merged", 11: "answered", 20: "answered", 23: "label"}
    assert state(verdict(23, "rerun")) == {10: "merged", 11: "merged", 20: "label", 23: "run"}      # asked for: no cap
    assert state(verdict(20, "rerun"))[20] == "held"                                               # still blocked
    with pytest.raises(ArtexDistillError, match=r"unknown goal node\(s\): \[99\]"):
        state(verdict(99, "rerun"))


def test_an_intent_that_numbers_its_goals_serves_all_of_them(tmp_path):
    ax = Artex().goal(10, 1, "Is it on?").goal(11, 1, "Is it off?").goal(12, 1, "Is it dark?").fact(50, 10, "verified", "seen")
    intent, = (n for n in ax.nodes if n["kind"] == "intent")
    intent["title"] = "serves goal #10 (G6) and #11 (G7): look at #12"
    graph = S.read_graph(ax.tables(), policy(tmp_path))
    assert {i: [f["id"] for f in fs] for i, fs in graph.facts.items()} == {10: [50], 11: [50], 12: []}


def test_dismissed_facts_are_gone(tmp_path):
    def build(state):
        ax = (Artex().goal(10, 1, "Is it on?", "met").fact(50, 10, "verified", "it is on", proves=True)
              .goal(11, 1, "Is it off?").fact(51, 11, "blocked", "connection refused").fact(52, 11, "incomplete", "half"))
        for n in ax.nodes:
            if n["id"] in (50, 51):
                n["state"] = state
        got, _ = decided(ax, policy(tmp_path))
        files = rendered(ax, policy(tmp_path))[0]
        known = [k["finding_id"] for k in rows(files, "known_repo.jsonl")] if "known_repo.jsonl" in files else None
        return {i: (it.disposition, it.cls) for i, it in got.items()}, known
    assert build("confirmed") == ({11: ("held", "target_unreachable")}, None)
    assert build("dismissed") == ({10: ("run", "no_proving_fact"), 11: ("run", "unknown")}, ["artex-t1-fact-52"])


# ------------------------------------------------------------------ why it failed, and may it run again

def test_reason_classes(tmp_path):
    ax = (Artex().goal(10, 1, "Alpha?", status="timeout").goal(11, 1, "Bravo?").goal(12, 1, "Charlie?")
          .goal(13, 1, "Delta?").goal(14, 1, "Echo?")
          .fact(40, 11, "verified", recorded=False).fact(41, 11, "blocked", "connection refused")
          .fact(42, 12, "verified", recorded=False).fact(43, 12, "negative")
          .fact(44, 13, "blocked", "connection refused").fact(45, 13, "blocked", "x", detail="connection refused")
          .fact(46, 13, "verified", recorded=False)
          .fact(47, 14, "blocked", "the moon is in the way"))
    ax.goal(20, 2, "Foxtrot?", "met").fact(48, 20, "incomplete", "UnimplementedCallOther at 0x40", proves=True)
    ax.fact(49, 20, "verified", recorded=False)
    ax.goal(21, 2, "Golf?")
    ax.goal(22, 2, "Hotel?").fact(58, 22, "blocked", "UnimplementedCallOther").fact(59, 22, "blocked", "connection refused")
    ax.goal(23, 2, "India?").fact(60, 23, "blocked", "UnimplementedCallOther").fact(61, 23, "blocked", "connection refused")
    ax.fact(62, 23, "blocked", "UnimplementedCallOther")
    got, _ = decided(ax, policy(tmp_path))
    assert {i: it.cls for i, it in got.items()} == {
        10: "ran_out_of_time",
        11: "evidence_refused",                    # one blocked fact does not outvote an equal number of answers
        12: "ran_out_of_time",                     # an answer was tied to a recording: not refused
        13: "target_unreachable",
        14: "ran_out_of_time",                     # blocked, by nothing the config names
        20: "emulator_unsupported_operation",      # closed on a fact that says it did not get there
        21: "unknown",
        22: "target_unreachable",                  # one vote each: the class the config lists first
        23: "emulator_unsupported_operation"}      # two votes to one


CHANGE = '\n[[change]]\nclasses = ["{}"]\nlanes = ["{}"]\nat = {}\nwhat = "fixed"\n'


def test_blocked_goal_is_held_until_a_change(tmp_path):
    ax = Artex().goal(40, 4, "Is /admin open?").fact(50, 40, "blocked", "connection refused", epoch=5000)
    ax.goal(41, 4, "Is /ftp open?")

    def state(extra=""):
        it = decided(ax, policy(tmp_path, extra))[0]
        return {i: (x.disposition, x.failures, x.held_for) for i, x in it.items()}
    held = {40: ("held", 1, "a route to the target"), 41: ("run", 1, "")}
    assert state() == held
    assert state(CHANGE.format("target_unreachable", "web", "1970-01-01T01:23:21Z"))[40] == ("run", 0, "")   # 5001
    assert state(CHANGE.format("any", "web", "1970-01-01T01:23:21Z"))[40] == ("run", 0, "")
    assert state(CHANGE.format("target_unreachable", "web", "1970-01-01T01:23:20Z")) == held                 # 5000
    assert state(CHANGE.format("target_unreachable", "repo", "1970-01-01T01:23:21Z")) == held
    assert state(CHANGE.format("emulator_unsupported_operation", "web", "1970-01-01T01:23:21Z")) == held


def test_repeat_failures_are_capped_until_a_change(tmp_path):
    q = "Does any consumer parse the event?"
    ax = Artex().goal(10, 1, q).fact(50, 10, "verified", recorded=False, epoch=5000).goal(11, 1, "Who is alone?")
    ax.goal(20, 2, q).fact(51, 20, "verified", recorded=False, epoch=7000)
    got, _ = decided(ax, policy(tmp_path))
    assert [(got[i].disposition, got[i].failures, got[i].capped) for i in (10, 11, 20)] == [
        ("merged", 0, False), ("run", 1, False), ("held", 2, True)]
    assert got[20].held_for == "a new question, a [[change]] or a [[verdict]]: unproven in 2 tasks"
    # a change between the two attempts: only the second one still counts
    got, _ = decided(ax, policy(tmp_path, CHANGE.format("any", "repo", "1970-01-01T01:40:00Z")))
    assert (got[20].disposition, got[20].failures) == ("run", 1)


def test_only_certain_repeats_count_toward_the_cap(tmp_path):
    q = "Does any consumer parse the event?"
    ax = Artex().goal(10, 1, q).goal(20, 2, q + " Acceptance: name it.").goal(30, 3, q + " Acceptance: name it.")
    got, pairs = decided(ax, policy(tmp_path))
    assert {i: (it.disposition, it.failures, it.attempts) for i, it in got.items() if i != 20} == {
        10: ("run", 1, [10]), 30: ("held", 2, [20, 30])}
    assert pairs == [(10, 20, "same_question_other_acceptance"), (10, 30, "same_question_other_acceptance")]


@pytest.mark.parametrize("extra, match", [
    (CHANGE.format("nonsense", "web", "1970-01-01T00:00:00Z"), "names an unknown class or lane"),
    (CHANGE.format("any", "nowhere", "1970-01-01T00:00:00Z"), "names an unknown class or lane"),
    (CHANGE.format("any", "web", "1970-01-01T00:00:00"), "needs `at` with a UTC offset"),
    (CHANGE.format("any", "web", "2027-01-01T00:00:01Z"), "dated in the future"),
    ('\n[[pair]]\na = 1\nb = 2\nsame = "false"\nwhy = "x"\n', "needs same = true or false, and a `why`"),
    ('\n[[pair]]\na = 1\nb = 2\nsame = false\nwhy = " "\n', "needs same = true or false, and a `why`"),
    ('\n[[pair]]\na = 1\nb = 2\nsame = true\nwhy = "x"\n[[pair]]\na = 2\nb = 1\nsame = false\nwhy = "x"\n',
     r"a \[\[pair\]\] or \[\[verdict\]\] is listed twice"),
    ('\n[[verdict]]\ngoal = 1\nis = "yes"\nwhy = "x"\n', "needs is = "),
    ('\n[[verdict]]\ngoal = 1\nis = "rerun"\nwhy = ""\n', "needs is = "),
    ('\n[[lane]]\nname = "b"\ntasks = [4]\n', "a lane or a task is listed twice"),
    ('\n[[blocker]]\nclass = "x"\npattern = "("\nneeds = "y"\n', "bad or missing value"),
])
def test_bad_config_is_an_error(tmp_path, extra, match):
    assert policy(tmp_path).lane_of == {1: "repo", 2: "repo", 3: "repo", 4: "web"}
    good = policy(tmp_path, CHANGE.format("any", "web", "2027-01-01T00:00:00Z")
                  + '\n[[pair]]\na = 1\nb = 2\nsame = false\nwhy = "x"\n' + verdict(1, "rerun"))
    assert (len(good.changes), good.pairs, good.verdicts) == (1, {frozenset((1, 2)): False}, {1: "rerun"})
    with pytest.raises(ArtexDistillError, match=match):
        policy(tmp_path, extra)


def test_shipped_config_loads():
    pol = S.load_policy(S.CONFIG_DIR / "next_slate.toml")
    assert (pol.max_failures, len(pol.how_to_work)) == (2, 6)
    assert [b[0] for b in pol.blockers] == ["target_unreachable", "emulator_unsupported_operation", "tool_blocked",
                                            "input_missing"]


# ------------------------------------------------------------------ the slate

def test_slate_line_format_and_claim_key(tmp_path):
    # question and claim key as in SLATE_TEMPLATE_v1's rendered T-FW-D G1
    ax = Artex().goal(10, 1, "G7: What establishes the PL TX ring record layout and the per-word byte stride? "
                             "Path: core/ring.h:rec. Acceptance: quote Source: and stride (core/ring.h:1-2).")
    files, agg = rendered(ax, policy(tmp_path))
    text = files["slate_repo.txt"].decode("utf-8")
    assert text.startswith("TITLE: Repo goals\n[targetless] audit of the fixture\nSUBSYSTEM: repo\n"
                           "HOW TO WORK:\n- Quote one raw line.\nRULES for every goal:\n- ")
    assert text.split("\n\n")[0].endswith("\n# Anchors below are not checked against the pinned tree.")
    assert goal_lines(files) == [
        "G1 | [ck:2f342816] What establishes the PL TX ring record layout and the per-word byte stride? | "
        "Path: core/ring.h:rec | Acceptance: quote Source: and stride (core/ring.h:1-2)."]
    assert "NEEDS" not in text
    assert (agg["slate"]["ready"], agg["slate"]["needs_anchor"]) == (1, 0)
    assert agg["anchors"] == "not checked against the pinned tree"


def test_missing_anchor_is_marked_not_invented(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("TITLE: x\n"
                     "G1 | [ck:00000000] Is the gap 76500 long? | Path: flow/img.py:GAP | Acceptance: Quote GAP.\n"
                     "V2 | [ck:00000001] What does a.tar hold? | Path: a.tar:list | Acceptance: Tools only. Quote 'tar -tvf' (a.tar:image).\n"
                     "G3 | [ck:00000002] Is bit 1 set? | Path: a.c:one | Acceptance: Quote it.\n"
                     "G4 | [ck:00000003] Is bit 1 set? | Path: b.c:two | Acceptance: Quote it.\n"
                     "G5 | [ck:00000004] Is the pad 0xFF? | Path: flow/img.py:PAD | Acceptance: Quote PAD.\n"
                     "G6 | [ck:00000005] Who pets the dog? Name every pet. | Path: dog.c:pet | Acceptance: Quote 'it'.\n"
                     "G7 | [ck:00000006] Who mows? | Path: lawn.c:mow | Acceptance: Quote mow and mower.\n", encoding="utf-8")
    ax = (Artex().goal(10, 1, "Is the gap 76500 long?")
          .goal(11, 1, "What does a.tar hold? Quote 'tar -tvf'.")
          .goal(12, 1, "Is bit 1 set?")
          .goal(13, 1, "Which unit is used? Path: hub/frames.py. Acceptance: quote the units."))
    ax.goal(20, 2, "Is the pad 0xFF? Path: other/img.py. Acceptance: quote it.")
    ax.goal(21, 2, "What does a.tar hold? Only count the links.")
    ax.goal(22, 2, "Who pets the dog?").goal(23, 2, "Who mows? Quote mow and").goal(24, 2, "Who mows? mow and mow")
    web, stray = tmp_path / "web-rendered.txt", tmp_path / "stray-rendered.txt"
    web.write_text("G1 | Which unit is used? | Path: hub/frames.py:UNIT | Acceptance: Quote it.\n", encoding="utf-8")
    stray.write_text("G1 | Who paints? | Path: other.c:paint | Acceptance: Quote it.\n", encoding="utf-8")
    ax.goal(40, 4, "Which unit is used?")
    files, agg = rendered(ax, policy(tmp_path), [slate, web])
    assert S.source_index([stray], policy(tmp_path)) == {}            # no lane lists this slate
    ck = {q: S.claim_key(q) for q in ("Is the gap 76500 long?", "What does a.tar hold?", "Is bit 1 set?", "Is the pad 0xFF?",
                                      "Which unit is used?", "What does a.tar hold? Only count the links.",
                                      "Who pets the dog?", "Who mows?", "Who mows? mow and mow")}
    # the web lane has an authored line for this question; goal 13 of the repo lane must not take it (G4 below)
    assert goal_lines(files, "slate_web.txt") == [
        f"G1 | [ck:{ck['Which unit is used?']}] Which unit is used? | Path: hub/frames.py:UNIT | Acceptance: Quote it."]
    assert [ln for ln in files["slate_repo.txt"].decode("utf-8").split("\n\n", 1)[1].splitlines()
            if "CHECK FIRST" not in ln] == [
        f"G1 | [ck:{ck['Is the gap 76500 long?']}] Is the gap 76500 long? | Path: flow/img.py:GAP | Acceptance: Quote GAP.",
        f"G2 | [ck:{ck['What does a.tar hold?']}] What does a.tar hold? | Path: a.tar:list | "
        "Acceptance: Tools only. Quote 'tar -tvf' (a.tar:image).",
        "# G3 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # two authored lines disagree
        f"G3 | [ck:{ck['Is bit 1 set?']}] Is bit 1 set? | Path:  | Acceptance: ",
        "# G4 NEEDS ANCHOR before submitting (the goal names only hub/frames.py)",
        f"G4 | [ck:{ck['Which unit is used?']}] Which unit is used? | Path:  | Acceptance: quote the units.",
        "# G5 NEEDS ANCHOR before submitting (the goal names only other/img.py)",      # the authored file differs
        f"G5 | [ck:{ck['Is the pad 0xFF?']}] Is the pad 0xFF? | Path:  | Acceptance: quote it.",
        "# G6 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # asks something the authored line does not
        f"G6 | [ck:{ck['What does a.tar hold? Only count the links.']}] What does a.tar hold? Only count the links. | "
        "Path:  | Acceptance: ",
        "# G7 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # the authored line asks for more
        f"G7 | [ck:{ck['Who pets the dog?']}] Who pets the dog? | Path:  | Acceptance: ",
        f"G8 | [ck:{ck['Who mows?']}] Who mows? | Path: lawn.c:mow | Acceptance: Quote mow and mower.",
        "# G9 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # half a word is not the same words
        f"G9 | [ck:{ck['Who mows? mow and mow']}] Who mows? mow and mow | Path:  | Acceptance: "]
    assert [r["anchor_from"] for r in rows(files, "goals.jsonl") if r["slate"] == "slate_repo.txt"] == [
        "source_slate", "source_slate", "", "", "", "", "", "source_slate", ""]
    assert {k: agg["slate"][k] for k in ("ready", "needs_anchor", "needs_acceptance")} == {
        "ready": 4, "needs_anchor": 6, "needs_acceptance": 4}
    # the gate leaves an unanchored goal live and never matches it
    p = tmp_path / "out.txt"
    p.write_bytes(files["slate_repo.txt"])
    assert [g["malformed"] for g in S.load_gate().parse_slate(p)] == [
        False, False, True, True, True, True, True, False, True]


def test_a_goals_own_words_win_over_the_authored_line(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("G1 | Is it on? | Path: a.c:on | Acceptance: Authored.\n"
                     "G2 | Is it off? | Path: a.c:off | Acceptance: Authored.\n", encoding="utf-8")
    ax = (Artex().goal(10, 1, "Is it on? Path: a.c:on. Acceptance: its own.")
          .goal(11, 1, "Is it off? Path: a.c:other. Acceptance: its own.").goal(12, 1, "Is it off? Path: a.c.")
          .goal(13, 1, "Is it off? Path: a.c:other."))
    files, _ = rendered(ax, policy(tmp_path), [slate])
    assert [ln.split("? | ")[1] for ln in goal_lines(files)] == [
        "Path: a.c:on | Acceptance: its own.", "Path: a.c:other | Acceptance: its own.",
        "Path: a.c:off | Acceptance: Authored.", "Path: a.c:other | Acceptance: "]
    assert [r["anchor_from"] for r in rows(files, "goals.jsonl")] == ["goal", "goal", "source_slate", "goal"]


def test_render_runs_the_self_check(tmp_path):
    ax, pol = Artex().goal(10, 1, "Is it on?"), policy(tmp_path)
    assert len(goal_lines(rendered(ax, pol)[0])) == 1
    pol.lanes["repo"]["target"] = "G9 | a header line the gate would read as a goal"
    with pytest.raises(ArtexDistillError, match=r"does not read back through slate_gate \(2 of 1 goals\)"):
        rendered(ax, pol)


def test_self_check_refuses_a_line_the_gate_reads_differently():
    line = b"G1 | [ck:0011aabb] Why? | Path: a.c:b | Acceptance: quote\n"
    assert S._self_check(line, [("G1", "Why?", "a.c:b", "0011aabb")]) is None
    with pytest.raises(ArtexDistillError, match=r"does not read back through slate_gate \(1 of 1 goals\)"):
        S._self_check(line, [("G1", "Why?", "a.c:c", "0011aabb")])


def test_unknown_task_gets_its_own_lane_and_no_target(tmp_path):
    files, _ = rendered(Artex().goal(10, 77, "Who owns this?"), policy(tmp_path))
    assert files["slate_task-77.txt"].decode("utf-8").splitlines()[1] == \
        "# NEEDS TARGET LINE: state the target and the pinned commit"


# ------------------------------------------------------------------ known facts

def test_known_facts_are_recorded_ones_only(tmp_path):
    q = "Is the clock right?"
    ax = (Artex().goal(10, 1, q).fact(50, 10, "verified", "older reading").fact(51, 10, "verified", "clock is 48k", detail="a.c:4")
          .fact(52, 10, "verified", "guessed", recorded=False)
          .goal(20, 2, q).fact(53, 20, "incomplete", "half read").fact(54, 20, None, "seen, no outcome"))
    ax.goal(11, 1, "Unrelated?").fact(55, 11, "verified", "other goal's fact", recorded=False)
    files, agg = rendered(ax, policy(tmp_path, CHANGE.format("any", "repo", "2026-12-31T00:00:00Z")))
    known = rows(files, "known_repo.jsonl")
    assert [(k["gid"], k["finding_id"], k["prior_answer"]) for k in known] == [
        ("G2", "artex-t1-fact-51", "[verified] clock is 48k | a.c:4"),
        ("G2", "artex-t1-fact-50", "[verified] older reading |"),         # newest first within an outcome
        ("G2", "artex-t2-fact-54", "[no outcome] seen, no outcome |")]    # capped at 3: the incomplete one is out
    assert {k: v for k, v in known[0].items() if k not in ("gid", "finding_id", "prior_answer")} == {
        "anchor": "", "claim": q, "pre_close_eligible": False, "span_shas": [], "commit": "65e11051",
        "repo": "fixture-fw", "subsystem": "repo", "artex_task": 1, "artex_goal": 10}
    assert set(S.KNOWN_KEYS) | {"gid"} == set(known[0])
    assert (agg["slate"]["known_facts"], agg["slate"]["goals_with_known_facts"]) == (3, 1)


# ------------------------------------------------------------------ ARTEX text is data

def test_artex_text_is_redacted_flattened_and_bounded(tmp_path):
    key = "sk-" + "a" * 40
    ax = (Artex().goal(10, 1, f"Is\x1b[31m the\nG9 | [ck:00000000] injected | key {key}\u202e safe? "
                             "Path: a.c:b. Acceptance: " + "y" * 3000)
          .fact(50, 10, "verified", "z" * 5000, detail=key))
    ax.fact(51, 10, "verified", "short", detail=f"password={'q' * 12}")
    files, agg = rendered(ax, policy(tmp_path))
    line, = goal_lines(files)
    head, acc = line.split(" | Acceptance: ")
    assert head == ("G1 | [ck:" + S.claim_key("Is[31m the G9 | [ck:00000000] injected | key [REDACTED:api_key] safe?")
                    + "] Is[31m the G9 | [ck:00000000] injected | key [REDACTED:api_key] safe? | Path: a.c:b")
    assert acc == "y" * (S.ACCEPTANCE_CHARS - 6) + " [cut]"
    got = {k["finding_id"]: k["prior_answer"] for k in rows(files, "known_repo.jsonl")}
    assert got["artex-t1-fact-51"] == "[verified] short | [REDACTED:credential]"
    assert got["artex-t1-fact-50"] == "[verified] " + "z" * (S.FACT_CHARS - 17) + " [cut]"
    assert b"sk-a" not in b"".join(files.values())
    assert agg["redactions"] == {"api_key": 3, "credential": 1}          # slate line and the claim of two facts


@pytest.mark.parametrize("hidden", ["\u200b", "\u00ad", "\x00", "\ufe0f", "\u034f", "\u3164"])
def test_a_secret_split_by_an_invisible_character_is_redacted(hidden):
    key = "sk-" + "a" * 8 + hidden + "a" * 8
    assert S.clean(f"key {key} end", 100) == "key [REDACTED:api_key] end"
    assert S.clean(f"plain{hidden} text", 100) == "plain text"


def test_a_secret_joined_by_a_removed_marker_is_redacted():
    assert S.clean("sk-aaaaaaaa| Path:x", 100) == "sk-aaaaaaaaPath:x"
    assert S.clean("sk-aaaaaaaaaa-| Acceptance:x", 100) == "[REDACTED:api_key]:x"


def test_held_dropped_pairs_and_label_files_are_cleaned_too(tmp_path):
    key = "sk-" + "a" * 20
    ax = (Artex().goal(40, 4, f"Is {key} open?").fact(50, 40, "blocked", "connection refused")
          .goal(10, 1, f"Is {key} old? Acceptance: {key}").proven(20, 2, f"Is {key} old? Acceptance: {key}")
          .goal(11, 1, f"Is {key} odd?").proven(21, 2, f"Is {key} odd? Path: {key}/x:y")
          .goal(12, 1, f"Is {key} read?", "met").fact(51, 12, None, key, proves=True))
    ax.nodes[-1]["evidence"] = "y" * 9000 + key
    files, _ = rendered(ax, policy(tmp_path))
    assert rows(files, "held.jsonl")[0]["question"] == "Is [REDACTED:api_key] open?"
    d, lab = (rows(files, f)[0] for f in ("dropped.jsonl", "label.jsonl"))
    assert (d["question"], d["acceptance"], d["by_acceptance"]) == (
        "Is [REDACTED:api_key] old?", "[REDACTED:api_key]", "[REDACTED:api_key]")
    p, = (p for p in rows(files, "pairs.jsonl") if (p["a"], p["b"]) == (11, 21))
    assert (p["a_question"], p["b_place"]) == ("Is [REDACTED:api_key] odd?", "[REDACTED:api_key]/x:y")
    text = lab["proving_facts"][0]["text"]
    assert text == "[REDACTED:api_key] | | " + "y" * (S.LABEL_CHARS - 29) + " [cut]"
    assert b"sk-a" not in b"".join(files.values())


def test_held_dropped_and_pairs_are_bounded(tmp_path):
    q, acc = "Is it " + "x" * 1500 + " here?", " Acceptance: " + "y" * 1500
    ax = (Artex().goal(40, 4, q).fact(50, 40, "blocked", "connection refused")
          .goal(10, 1, q + acc).proven(20, 2, q + acc).goal(11, 1, "Is it on?" + acc).goal(21, 2, "Is it on?"))
    files, _ = rendered(ax, policy(tmp_path))
    short_q, short_acc = ("Is it " + "x" * 988 + " [cut]"), ("y" * 994 + " [cut]")
    held, dropped = rows(files, "held.jsonl")[0], rows(files, "dropped.jsonl")[0]
    assert (held["question"], dropped["question"]) == (short_q, short_q)
    assert (dropped["acceptance"], dropped["by_acceptance"]) == (short_acc, short_acc)
    got = {(p["a"], p["b"]): p for p in rows(files, "pairs.jsonl")}
    assert (got[40, 10]["a_question"], got[11, 21]["a_acceptance"], got[11, 21]["b_acceptance"]) == (short_q, short_acc, "")


# ------------------------------------------------------------------ files and CLI

def test_unchanged_content_writes_nothing(tmp_path):
    day1, day2 = (datetime(2026, 12, d, tzinfo=timezone.utc) for d in (21, 22))
    out = tmp_path / "next_slate"
    a = S.publish(out, {"x.txt": b"one"}, {"n": 1}, day1)
    assert a["written"] is True and a["dir"] == f"20261221_{a['content_sha256'][:8]}"
    assert sorted(p.name for p in (out / a["dir"]).iterdir()) == ["manifest.json", "x.txt"]
    assert json.loads((out / a["dir"] / "manifest.json").read_text(encoding="utf-8")) == {
        "schema": "artex-next-slate/v1", "n": 1, "content_sha256": a["content_sha256"],
        "files": {"x.txt": {"bytes": 3, "sha256": "7692c3ad3540bb803c020b3aee66cd8887123234ea0c6e7143c0add73ff431ed"}}}
    b = S.publish(out, {"x.txt": b"one"}, {"n": 1}, day2)
    assert (b["written"], b["dir"]) == (False, a["dir"])
    assert [p.name for p in out.iterdir()] == [a["dir"]]
    # the same first 8 digits with other content behind them is not the same content
    man = out / a["dir"] / "manifest.json"
    man.write_text(man.read_text(encoding="utf-8").replace(a["content_sha256"], a["content_sha256"][:8] + "0" * 56),
                   encoding="utf-8")
    d = S.publish(out, {"x.txt": b"one"}, {"n": 1}, day2)
    assert (d["written"], d["dir"]) == (True, f"20261222_{a['content_sha256'][:8]}")
    shutil.rmtree(out / d["dir"])
    c = S.publish(out, {"x.txt": b"two"}, {"n": 1}, day2)
    assert c["written"] is True and c["dir"].startswith("20261222_")
    assert sorted(p.name for p in out.iterdir()) == sorted([a["dir"], c["dir"]])


def test_cli_prints_aggregates_and_only_selects(tmp_path, monkeypatch, capsys):
    ax = Artex().goal(10, 1, "Is the zebra crossing lit?").goal(40, 4, "Is /admin open?")
    ax.fact(50, 40, "blocked", "connection refused").goal(770, 77, "Who owns the kiosk?")
    slates = tmp_path / "d" / "inputs" / "slates"
    slates.mkdir(parents=True)
    for name in ("old-rendered.txt", "stray-rendered.txt", "old-notes.txt"):
        (slates / name).write_text("G1 | Is the zebra crossing lit? | Path: road.c:lamp | Acceptance: Quote it.\n",
                                   encoding="utf-8")
    tb, sent = ax.tables(), []

    def runner(argv, stdin, timeout_s):
        sent.append((stdin.decode("utf-8"), timeout_s))
        name = sent[-1][0].split("\n", 1)[0].removeprefix("-- extract: ")
        return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
    loci = []
    monkeypatch.setattr(cli, "subprocess_runner", runner)
    monkeypatch.setattr(cli, "make_loci_client", lambda: loci.append("client"))
    policy(tmp_path)
    args = ["next-slate", "--data-dir", str(tmp_path / "d"), "--config", str(tmp_path / "next_slate.toml"),
            "--timeout", "7"]
    assert cli.main(args) == 0
    out, err = capsys.readouterr()
    man = json.loads(out)
    assert err == "" and "zebra" not in out and "admin" not in out
    assert man["candidates"] == {"open": 3, "weak_proof": 0}
    assert man["dispositions"] == {"answered": 0, "merged": 0, "not_a_goal": 0, "running": 0, "label": 0,
                                   "held": 1, "run": 2}
    assert (man["source_slates"], man["tasks_without_lane"]) == ({"read": 2, "no_lane": 1}, [77])
    assert (man["run_by_reason"], man["held_by_reason"]) == ({"unknown": 2}, {"target_unreachable": 1})
    assert [s.split("\n", 1)[0] for s, _ in sent] == ["-- extract: recall_nodes", "-- extract: exploration_edges",
                                                     "-- extract: recall_tasks"]
    assert {t for _, t in sent} == {7.0} and loci == []
    d = tmp_path / "d" / "next_slate" / man["dir"]
    assert "zebra crossing lit? | Path: road.c:lamp |" in (d / "slate_repo.txt").read_text(encoding="utf-8")
    assert [r["artex_goal"] for r in rows({"h": (d / "held.jsonl").read_bytes()}, "h")] == [40]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["written"] is False
    assert cli.main([*args[:3], "--config", str(tmp_path / "none.toml")]) == 2
    assert capsys.readouterr().err == "artex_distill: config none.toml: cannot read (No such file or directory)\n"
