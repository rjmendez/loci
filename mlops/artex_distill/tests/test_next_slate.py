"""next_slate.py: open and weakly proven goals -> a reviewable slate, on small synthetic extracts.

Proving mutations (each run on its own, each turned the test above it red, each reverted):
  test_only_a_later_proven_goal_answers
      later = any; weak counts as answered; merged before answered; first merge chosen; first answer chosen.
  test_uncertain_pairs_are_listed_and_kept
      no lane check; similar -> same; identifiers -> same; any capital label stripped; pair not marked in the
      slate; check: reworded too.
  test_unrelated_and_same_task_goals_are_not_paired
      same-task goals paired.
  test_reason_classes
      blocked always decides; provenance ignored; blocker tie: last wins.
  test_repo_present_is_not_a_goal
      not_a_goal ignored.
  test_blocked_goal_is_held_until_a_change
      blocker does not hold; change lanes ignored; change class ignored; changes ignored.
  test_missing_anchor_is_marked_not_invented
      last source line wins; unmarked; other lane supplies the anchor; slate of no lane used; any remaining
      text; empty rest matches any line; half words match; source file check; repo line in every lane.
  test_known_facts_are_recorded_ones_only
      unverified facts let in; no known limit; pre-close eligible; known oldest first; blocked facts not last.
  test_artex_text_is_redacted_flattened_and_bounded
      no cut.
  test_bad_config_is_an_error
      lane dup unchecked; same as a string; pair without why; future change; verdict value unchecked; verdict
      without why; pair twice.
  test_slate_line_format_and_claim_key
      acceptance cut at Source; slate: anchors note missing; manifest: anchors note missing; no how to work;
      repo line in no lane.
  test_a_later_proven_goal_with_the_same_sentence_is_checked_first
      no place check; place: file only; a goal with no place matches every place; no acceptance check; no
      qualifier check; no check; check ignores a rerun verdict.
  test_dismissed_facts_are_gone
      dismissed facts kept.
  test_unlabelled_recorded_proof_goes_to_a_person
      unrecorded proof goes to label; partly labelled proof goes to label; label row: other goals left out.
  test_only_certain_repeats_count_toward_the_cap
      uncertain repeats counted.
  test_common_names_do_not_pair_goals
      RARE off; RARE 3.
  test_a_secret_joined_by_a_removed_marker_is_redacted
      no second redaction.
  test_held_dropped_and_pairs_are_bounded
      unbounded question in held and dropped; unbounded acceptance in dropped; unbounded question in pairs.
  test_dropped_goal_shows_what_answered_it
      dropped without the other acceptance; dropped without proof; dropped: facts that did not prove.
  test_render_runs_the_self_check
      self check not called.
  test_unchanged_content_writes_nothing
      8 digits are enough; always write.
  test_existing_drafts_are_never_touched
      trust a broken manifest; reuse a taken name.
  test_a_leftover_of_a_killed_write_is_ignored
      delete it.
  test_a_draft_carries_the_local_date
      UTC date.
  test_a_goal_of_a_task_that_never_started_says_so
      not marked; ended tasks marked; only the newest attempt looked at.
  test_cli_prints_aggregates_and_only_selects
      default slates: every file; default slates: none.
  test_a_listed_pair_says_when_the_other_goal_waits_for_a_label
      label state not shown.
  test_candidates_are_quiet_open_goals_and_weak_ones
      weak dropped; open goals of running tasks not listed.
  test_a_task_that_never_started_is_not_running
      unsettled is enough to be running; model calls are no start; unstarted task counts as a failure.
  test_repeat_failures_are_capped_until_a_change
      no cap.
  test_a_persons_verdict_settles_a_pair
      person pair ignored; person pair answers only later goals.
  test_check_row_holds_both_sides
      check: goals waiting for a label ignored.
  test_only_later_answers_in_the_same_lane_are_checked
      check: unproven goals too; check: earlier goals too; check: other lanes too.
  test_goals_are_compared_with_their_authored_line_filled_in
      compared without the authored line.
  test_a_listed_pair_says_when_the_other_goal_waits_for_a_label /
  test_an_answered_verdict_answers_the_same_question
      answered verdict does not answer.
  test_an_answered_verdict_answers_the_same_question
      verdict on an earlier goal does not answer a later one; check ignores a verdict on an earlier goal;
      answered verdict ignored while the task runs; answered verdict ignored.
  test_a_rerun_verdict_on_an_earlier_proof_does_not_answer_a_later_goal
      any verdict on an earlier goal answers a later one.
  test_pairs_of_a_labelled_goal_are_listed
      pairs of a labelled goal not listed.
  test_unlabelled_recorded_proof_goes_to_a_person /
  test_label_comes_before_the_cap_and_blockers_and_a_verdict_decides
      no label.
  test_label_comes_before_the_cap_and_blockers_and_a_verdict_decides
      rerun verdict ignored by label; rerun verdict ignored by the cap; label after the cap; unknown verdict
      goal.
  test_a_verdict_without_effect_is_reported
      verdicts without effect not reported; rerun of a merged goal not reported; answer to a proven goal not
      reported.
  test_a_question_still_being_worked_on_is_not_proposed
      running question proposed; running weak goal proposed; running: exact question only.
  test_label_row_shows_what_the_proving_intent_recorded_and_nothing_about_other_goals
      label row: facts from another lane; label row: unlabelled facts left out; label row: incomplete facts
      shown; label row: the proving intent ignored; label row: facts about other goals shown; label row: facts
      naming this goal too left out; label row: unknown numbers count as other goals; label row: node ids not
      read; label row: left out silently; label row: negatives not first.
  test_unlabelled_recorded_proof_goes_to_a_person /
  test_label_row_shows_what_the_proving_intent_recorded_and_nothing_about_other_goals
      label row: unrecorded shown.
  test_label_row_takes_the_authored_acceptance_and_says_what_was_cut
      label row: authored acceptance lost; cut not stated; label limit 3000.
  test_a_secret_split_by_an_escape_sequence_is_redacted
      escape sequences kept; written-out escapes kept; invisible characters inside an escape.
  test_a_secret_split_by_an_invisible_character_is_redacted
      blank letters kept.
  test_artex_text_is_redacted_flattened_and_bounded / test_a_secret_split_by_an_invisible_character_is_redacted
      invisible characters kept.
  test_held_dropped_pairs_and_label_files_are_cleaned_too
      raw text in facts.
  test_a_goals_own_words_win_over_the_authored_line
      source symbol check; authored acceptance wins.
  test_an_intent_that_numbers_its_goals_serves_all_of_them
      goal numbers with labels not read.
  test_a_goal_that_is_not_ready_is_a_rewrite_request_and_in_no_slate
      not-ready goal rendered into the slate; worker scratch paths kept as candidate files; unrecorded facts
      read for candidate files; staging manifest ignored for candidate files.
  test_rewrites_replace_the_original_for_good
      rewrites ignored; one proven rewrite answers the original; asked rewrites proposed again.
  test_a_rewrite_that_is_not_ready_is_returned
      redacted or marker-carrying text accepted.
  test_a_goal_and_its_rewrites_are_different_questions
      parent and siblings paired; one rewrite asked twice not the same question.
  test_an_inconclusive_goal_is_held_until_a_change_lifts_its_reason
      ending ignored; change lanes ignored; change time ignored; change class ignored; only the newest attempt
      looked at.
  test_a_blocker_may_not_take_the_name_of_an_ending
      name clash accepted.
  test_plain_lookups_are_marked_and_still_proposed
      plain-lookup mark dropped.
  test_cli_reads_rewrites_and_the_staging_manifest
      --stage-manifest not read; <data-dir>/inputs/staging not read.
  test_rewrites_lift_the_repeat_cap_but_not_a_blocker
      a merged rewrite takes the id of the goal it merged into; returned rewrites lose their original; the
      returned template names the merged goal; with two merged originals, each template names the merged goal.
  test_a_proof_elsewhere_never_closes_a_rewrite
      an unlinked match found by relation() only; "check" not counted.
  test_a_proof_where_the_rewrite_asks_closes_it
      any goal with the same question counts as asked; links blind to lanes.
  test_a_claim_marker_in_the_prose_links_nothing / test_an_authored_anchor_elsewhere_keeps_the_goal_unlinked
      authored anchor not given to Links.
  test_a_literal_cut_mark_is_no_cut
      a text ending in " [cut]" counted as cut.
  test_all_three_consumers_resolve_the_authored_anchor_alike
      authored anchor not given to Links; ambiguous authored lines read as none; recall and scorecard read no
      authored slates.
  test_linking_applies_the_staging_manifest_in_the_graph
      read_graph links without the staging manifest.
  test_a_negative_only_acceptance_is_in_no_slate
      the nouns of the negative clause counted as asked-for evidence.
  test_only_what_is_rendered_is_judged_ready
      judged on the goal's own place and uncut text; no too_long; no no_question; Path: without a symbol judged
      as no file; an empty rendered Path: allowed.
  test_the_self_check_refuses_a_malformed_goal
      malformed goals accepted.
  test_stdout_names_only_the_known_redactions
      any [REDACTED:name] counted under its own name.
  test_review_top_is_labels_then_one_file_requests_fewest_reasons_first
      two-file requests let in; sorted by goal id only; no cap; requests before labels.
  test_review_top_counts_returned_reasons_and_lists_a_goal_once
      returned reasons not counted; a goal listed twice.
  test_history_counts_answered_labels_and_unanswered_worse_verdicts
      labels_answered from said alone; responses ignored; every look counted, not the first of (build, kind).
"""
import json
import shutil
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from mlops.artex_distill import cli, next_slate as S, scorecard
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.extract_artex import RunResult
from mlops.artex_distill.rewrites import Rewrite

from .test_recall import _node, _task

CONFIG = """
max_failures = 2
pair_overlap = 0.5
max_known_per_goal = 3
how_to_work = ["Quote one raw line."]
how_to_work_repo_tree = ["Read the commit once."]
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
repo_tree = true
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


READY = "Who sets the lamp? Path: road.c:lamp. Acceptance: Quote the line that sets it. Negative: no line sets it."


def policy(tmp_path, extra=""):
    p = tmp_path / "next_slate.toml"
    p.write_text(CONFIG + extra, encoding="utf-8")
    return S.load_policy(p, now=datetime(2027, 1, 1, tzinfo=timezone.utc))


def pair(a, b, same):
    return f'\n[[pair]]\na = {a}\nb = {b}\nsame = {str(same).lower()}\nwhy = "read by hand"\n'


def verdict(goal, said):
    return f'\n[[verdict]]\ngoal = {goal}\nis = "{said}"\nwhy = "read by hand"\n'


def decided(ax, pol, sources=()):
    """({goal id: Item}, [(a, b, why)])"""
    items, pairs = S.decide(S.read_graph(ax.tables(), pol, S.source_index(sources, pol)), pol)
    return {it.goal.id: it for it in items}, [(p["a"], p["b"], p["why"]) for p in pairs]


def rendered(ax, pol, sources=()):
    graph = S.read_graph(ax.tables(), pol, S.source_index(sources, pol))
    return S.render(*S.decide(graph, pol), graph, pol)


def goal_lines(files, name="slate_repo.txt"):
    """The goal lines of a slate, or of a not_ready file (N1, N2 ...)."""
    return [ln for ln in files[name].decode("utf-8").splitlines() if ln[:1] in "GN" and ln[1:2].isdigit()]


def broad(files, lane="repo"):
    return files[f"not_ready_{lane}.txt"].decode("utf-8")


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
        10: "unknown", 11: "incomplete_proof", 12: "proof_without_outcome", 14: "no_proving_fact", 30: "unknown"}
    assert {i: it.disposition for i, it in got.items()} == {10: "run", 11: "run", 12: "label", 14: "run", 30: "running"}


def test_a_task_that_never_started_is_not_running(tmp_path):
    ax = (Artex().goal(10, 1, "Is the lane mapped?").goal(30, 3, "Is the lane mapped?", settled=False)
          .goal(31, 3, "Is the fan on?", settled=False))
    got, _ = decided(ax, policy(tmp_path))
    assert {i: (it.disposition, it.by, it.cls) for i, it in got.items()} == {
        10: ("running", 30, "unknown"), 30: ("running", 30, "unknown"), 31: ("running", 31, "unknown")}
    files, agg = rendered(ax, policy(tmp_path))
    assert [(r["artex_goal"], r["disposition"]) for r in rows(files, "held.jsonl")] == [
        (10, "running"), (30, "running"), (31, "running")]
    assert (agg["dispositions"]["running"], agg["candidates"]["open"]) == (3, 3)
    ax.tasks[3].update(tool_calls=0, llm_calls=0)                 # created, nothing ever ran
    got, _ = decided(ax, policy(tmp_path))
    assert {i: (it.disposition, it.by, it.cls, it.failures) for i, it in got.items()} == {
        10: ("merged", 30, "unknown", 0), 30: ("run", None, "not_started", 1), 31: ("run", None, "not_started", 0)}
    ax.tasks[3].update(llm_calls=1)                               # one model call is a start
    assert decided(ax, policy(tmp_path))[0][31].disposition == "running"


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


@pytest.mark.parametrize("a, b, why", [
    ("What edge launches data? Path: rtl/tx.v:EDGE", "What edge launches data? Path: rtl/rx.v:EDGE",
     "same_question_other_place"),
    ("What edge launches data? Path: rtl/tx.v:EDGE", "What edge launches data? Path: rtl/tx.v:FALL",
     "same_question_other_place"),
    ("What edge launches data?", "What edge launches data? Path: rtl/rx.v:EDGE", "same_question_other_place"),
    ("What edge launches data? Source: rtl/.", "What edge launches data? Path: rtl/rx.v:EDGE",
     "same_question_other_place"),
    ("What edge launches data? Acceptance: the RTL lines", "What edge launches data? Acceptance: a scope trace",
     "same_question_other_acceptance"),
    ("What edge launches data? Check array B.", "What edge launches data? Check array C.",
     "same_question_other_qualifier"),
    ("What edge launches data? (Trace array B only) on card C (rev 2)", "What edge launches data?",
     "same_question_other_qualifier"),
])
def test_a_later_proven_goal_with_the_same_sentence_is_checked_first(tmp_path, a, b, why):
    ax = Artex().goal(10, 1, a).proven(20, 2, b).goal(11, 1, "Who feeds the dog?")
    got, pairs = decided(ax, policy(tmp_path))
    assert (got[10].disposition, got[10].checks, pairs) == ("check", [(20, why)], [(10, 20, why)])
    files, agg = rendered(ax, policy(tmp_path))
    assert [g["artex_goal"] for g in rows(files, "goals.jsonl")] == [11]                 # not in the slate
    assert "launches" not in broad(files) and "slate_repo.txt" not in files
    assert (agg["dispositions"]["check"], agg["dispositions"]["run"]) == (1, 1)
    got, _ = decided(ax, policy(tmp_path, pair(10, 20, True)))
    assert (got[10].disposition, got[10].by) == ("answered", 20)
    got, pairs = decided(ax, policy(tmp_path, pair(10, 20, False)))
    assert (got[10].disposition, pairs) == ("run", [])
    assert decided(ax, policy(tmp_path, verdict(10, "rerun")))[0][10].disposition == "run"


def test_check_row_holds_both_sides(tmp_path):
    ax = (Artex().goal(10, 1, "Is it on? Path: a.c:b. Acceptance: quote b.")
          .proven(20, 2, "Is it on? Path: a.c:d. Acceptance: quote d.")
          .goal(30, 3, "Is it on? now", "met").fact(50, 30, None, "it is", detail="a.c:4", proves=True))
    files, agg = rendered(ax, policy(tmp_path))
    row, = rows(files, "check.jsonl")
    assert row == {
        "artex_goal": 10, "artex_task": 1, "reason": "unknown",
        "question": "Is it on?", "place": "a.c:b", "acceptance": "quote b.",
        "compare": [
            {"artex_goal": 20, "artex_task": 2, "why": "same_question_other_place", "state": "proven",
             "question": "Is it on?", "place": "a.c:d", "acceptance": "quote d.",
             "proof": [{"fact": 5020, "outcome": "verified", "text": "a fact | |"}]},
            {"artex_goal": 30, "artex_task": 3, "why": "same_question_other_qualifier", "state": "see label.jsonl",
             "question": "Is it on? now", "place": "", "acceptance": "",
             "proof": [{"fact": 50, "outcome": None, "text": "it is | a.c:4 |"}]}],
        "verdict": "add [[pair]] a = 10, b = <compared goal>, same = true (drop this goal) or false (run it), why = ... "
                   "to next_slate.toml"}
    assert agg["slate"]["ready"] == 0
    got, _ = decided(ax, policy(tmp_path, pair(10, 20, False)))
    assert got[10].checks == [(30, "same_question_other_qualifier")]              # each compared goal is settled
    got, _ = decided(ax, policy(tmp_path, pair(10, 30, True)))
    assert (got[10].disposition, got[10].by) == ("merged", 30)


def test_only_later_answers_in_the_same_lane_are_checked(tmp_path):
    ax = (Artex().proven(10, 1, "Is it on?").goal(20, 2, "Is it on? Path: a.c:b").goal(30, 3, "Is it on? Path: a.c:d")
          .goal(40, 1, "Is it off?").proven(41, 4, "Is it off?")
          .goal(50, 1, "Is it dark?").goal(51, 2, "Is it dark? now"))
    got, _ = decided(ax, policy(tmp_path, pair(20, 30, False)))
    assert {i: (it.disposition, it.checks) for i, it in got.items()} == {
        20: ("run", []), 30: ("run", []), 40: ("run", []),
        50: ("run", []), 51: ("run", [])}             # asked again, but not answered either


def test_goals_are_compared_with_their_authored_line_filled_in(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("G1 | Is it on? | Path: a.c:on | Acceptance: Quote it.\n", encoding="utf-8")
    ax = Artex().goal(10, 1, "Is it on?").proven(20, 2, "Is it on? Path: a.c:on. Acceptance: quote it")
    assert decided(ax, policy(tmp_path))[0][10].disposition == "check"
    got, pairs = decided(ax, policy(tmp_path), [slate])
    assert (got[10].disposition, got[10].by, pairs) == ("answered", 20, [])
    row, = rows(rendered(ax, policy(tmp_path), [slate])[0], "dropped.jsonl")
    assert (row["acceptance"], row["by_acceptance"]) == ("Quote it.", "quote it")


@pytest.mark.parametrize("a, b, task_b, why", [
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
    text = broad(rendered(ax, pol)[0])
    assert [ln for ln in text.splitlines() if "CHECK FIRST" in ln] == [
        f"# N1 CHECK FIRST: goal 20 (task {task_b}, proven) may be the same question: {why}"]


@pytest.mark.parametrize("a, b", [
    ("What edge launches data? Check array B.", "What edge launches data? check array B"),
    ("G3: What edge launches data? Path: a.v:E. Acceptance: Quote it.",
     "C12: what edge launches  data? Path: a.v:E. Acceptance: quote it"),
])
def test_certain_pairs_drop_the_earlier_goal(tmp_path, a, b):
    got, pairs = decided(Artex().goal(10, 1, a).proven(20, 2, b), policy(tmp_path))
    assert (got[10].disposition, got[10].by, pairs) == ("answered", 20, [])


def test_a_listed_pair_says_when_the_other_goal_waits_for_a_label(tmp_path):
    ax = (Artex().goal(10, 1, "Who first writes reg_a or reg_b?")
          .goal(20, 2, "Can reg_a outlive reg_b?", "met").fact(50, 20, None, proves=True)
          .goal(11, 1, "Is it off?").goal(21, 2, "Is it off? Path: a.c:b"))

    def marks(extra=""):
        text = broad(rendered(ax, policy(tmp_path, extra))[0])
        return [ln.split(" may ")[0] for ln in text.splitlines() if "CHECK FIRST" in ln]
    tail = ["# N2 CHECK FIRST: goal 21 (task 2, not proven)", "# N3 CHECK FIRST: goal 11 (task 1, not proven)"]
    assert marks() == ["# N1 CHECK FIRST: goal 20 (task 2, see label.jsonl)", *tail]
    assert marks(verdict(20, "answered")) == ["# N1 CHECK FIRST: goal 20 (task 2, proven)", *tail]


def test_pairs_of_a_labelled_goal_are_listed(tmp_path):
    ax = (Artex().goal(10, 1, "Is it on? Path: a.c:b", "met").fact(50, 10, None, proves=True)
          .proven(20, 2, "Is it on? Path: a.c:d"))
    got, pairs = decided(ax, policy(tmp_path))
    assert (got[10].disposition, pairs) == ("label", [(10, 20, "same_question_other_place")])


def test_an_answered_verdict_answers_the_same_question(tmp_path):
    ax = (Artex().goal(10, 1, "Is it on?").goal(20, 2, "Is it on? Path: a.c:b", "met").fact(50, 20, None, proves=True)
          .goal(11, 1, "Is it off?").goal(21, 2, "Is it off?").goal(12, 1, "Is it dark?").goal(22, 2, "Is it dark? now"))

    def state(extra):
        return {i: (it.disposition, it.by) for i, it in decided(ax, policy(tmp_path, extra))[0].items()}
    assert state("") == {10: ("check", None), 11: ("merged", 21), 12: ("run", None),
                         20: ("label", None), 21: ("held", None), 22: ("run", None)}
    assert state(verdict(20, "answered") + pair(10, 20, True)) == {
        10: ("answered", 20), 11: ("merged", 21), 12: ("run", None),
        20: ("answered", 20), 21: ("held", None), 22: ("run", None)}
    # the verdict settles the question, so it also answers the later goal
    assert state(verdict(11, "answered") + verdict(12, "answered")) == {
        10: ("check", None), 11: ("answered", 11), 12: ("answered", 12),
        20: ("label", None), 21: ("answered", 11), 22: ("check", None)}
    ax.tasks[2]["settled"] = False                                # a verdict holds while the task still runs
    got = state(verdict(20, "answered") + pair(10, 20, True))
    assert (got[20], got[10], got[21]) == (("answered", 20), ("answered", 20), ("running", 21))


def test_a_rerun_verdict_on_an_earlier_proof_does_not_answer_a_later_goal(tmp_path):
    ax = Artex().proven(10, 1, "Is it on?").goal(20, 2, "Is it on?")

    def later(extra):
        it = decided(ax, policy(tmp_path, extra))[0][20]
        return it.disposition, it.by
    assert later("") == ("run", None)
    assert later(verdict(10, "rerun")) == ("run", None)           # the person distrusts the proof
    assert later(verdict(10, "answered")) == ("answered", 10)


def test_a_verdict_without_effect_is_reported(tmp_path):
    ax = (Artex().goal(10, 1, "Is it on?").goal(20, 2, "Is it on?").proven(11, 1, "Is it off?")
          .goal(12, 1, "Is it dark?", "met").fact(50, 12, None, proves=True))
    assert rendered(ax, policy(tmp_path, verdict(10, "rerun") + verdict(11, "answered")))[1][
        "verdicts_without_effect"] == [10, 11]
    assert rendered(ax, policy(tmp_path, verdict(20, "rerun") + verdict(12, "answered")))[1][
        "verdicts_without_effect"] == []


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
    ax = Artex().proven(30, 1, "Is it on?").goal(31, 2, "Is the lamp lit?")          # the answer came first
    assert decided(ax, policy(tmp_path, pair(30, 31, True)))[0][31].by == 30


# ------------------------------------------------------------------ still running

def test_a_question_still_being_worked_on_is_not_proposed(tmp_path):
    ax = (Artex().goal(10, 1, "Do lane_map and hook_asm agree on the frame size?")
          .goal(11, 1, "Is the fan on?").goal(12, 1, "Is the lid shut?").goal(13, 1, "Is it dark?")
          .goal(30, 3, "Does lane_map match hook_asm? Is the frame size 0x54 in both?", settled=False)    # reworded
          .goal(31, 3, "Is the fan on?", "met").fact(41, 31, None, proves=True)
          .proven(32, 3, "Is the lid shut?"))
    got, pairs = decided(ax, policy(tmp_path))
    assert {i: (it.disposition, it.by) for i, it in got.items()} == {
        10: ("running", 30), 11: ("running", 31), 12: ("answered", 32), 13: ("run", None),
        30: ("running", 30), 31: ("running", 31)}
    assert got[10].held_for == "task 3 to finish: it still works on this question"
    assert pairs == [(10, 30, "shared_identifiers")]
    files, _ = rendered(ax, policy(tmp_path))
    assert [r["artex_goal"] for r in rows(files, "held.jsonl")] == [10, 11, 30, 31]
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
    assert {i: it.disposition for i, it in got.items()} == {10: "check", 20: "label", 21: "run", 22: "run"}
    files, agg = rendered(ax, policy(tmp_path))
    row, = rows(files, "label.jsonl")
    assert row == {
        "artex_goal": 20, "artex_task": 2, "question": q, "place": "hub/a.py:on_ev",
        "acceptance": "name each consumer.",
        "proving_facts": [{"fact": 52, "outcome": None, "text": "one consumer | a.py:9 |"}],
        "other_recorded_facts": [
            {"fact": 50, "outcome": "negative", "text": "grep finds none | |", "artex_goal": 10},     # contradicts
            {"fact": 53, "outcome": "verified", "text": "it is stored | |", "artex_goal": 20}],
        "left_out_as_about_other_goals": [],
        "verdict": 'add [[verdict]] goal = 20, is = "answered" or "rerun", why = ... to next_slate.toml'}
    assert (agg["dispositions"]["label"], [g["artex_goal"] for g in rows(files, "goals.jsonl")]) == (1, [21, 22])


def test_label_row_shows_what_the_proving_intent_recorded_and_nothing_about_other_goals(tmp_path):
    ax = (Artex().goal(10, 1, "G3: Do the two tables agree?", "met").fact(50, 10, None, "raw rtl lines 8-19 (G3 input)", proves=True)
          .goal(11, 1, "G4: Is the pad 0xFF?").goal(12, 1, "Is the fan on?"))
    beside = {51: (None, "raw doc lines 45-53 (G3 input)"), 52: (None, "raw pad line (G4 input)"),
              53: ("verified", "G4: pad is 0xFF"), 54: ("verified", "G3/G4: both read at the pin"),
              55: ("negative", "correction to fact 50"), 56: ("verified", "goal 12: fan is on"),
              57: ("verified", "raw lines of block G9"), 58: ("incomplete", "half")}
    intent = next(n for n in ax.nodes if n["kind"] == "intent")
    intent["title"] = "one pass over the pinned tree"             # names no goal: only the proof leads to it
    for i, (outcome, title) in beside.items():
        ax.nodes.append(_node(i, "fact", x=1, title=title, outcome=outcome, provenance="recorded_activity"))
        ax.edges.append({"src_id": intent["id"], "dst_id": i, "rel": "yields"})
    ax.nodes.append(_node(59, "fact", x=1, title="not tied to an output", provenance="unverified"))
    ax.edges.append({"src_id": intent["id"], "dst_id": 59, "rel": "yields"})
    ax.goal(40, 4, "Do the two tables agree?").fact(60, 40, "negative", "another target")
    row, = rows(rendered(ax, policy(tmp_path))[0], "label.jsonl")
    assert [f["fact"] for f in row["proving_facts"]] == [50]
    assert [(f["fact"], f["outcome"]) for f in row["other_recorded_facts"]] == [
        (55, "negative"), (57, "verified"), (54, "verified"), (51, None)]
    assert row["left_out_as_about_other_goals"] == [52, 53, 56]


def test_label_row_takes_the_authored_acceptance_and_says_what_was_cut(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("G1 | Is it on? | Path: a.c:on | Acceptance: Quote it.\n", encoding="utf-8")
    ax = Artex().goal(10, 1, "Is it on?", "met").fact(50, 10, None, "x" * 11990, proves=True)
    ax.goal(11, 1, "Is it off?", "met").fact(51, 11, None, "x" * 13000, proves=True)
    a, b = rows(rendered(ax, policy(tmp_path), [slate])[0], "label.jsonl")
    assert (a["place"], a["acceptance"], b["acceptance"]) == ("a.c:on", "Quote it.", "")
    assert a["proving_facts"] == [{"fact": 50, "outcome": None, "text": "x" * 11990 + " | |"}]
    assert b["proving_facts"] == [{"fact": 51, "outcome": None, "text": "x" * 11994 + " [cut]", "cut_chars": 1010}]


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
        10: "answered", 11: "answered", 20: "answered", 23: "answered"}
    assert state(verdict(23, "rerun")) == {10: "merged", 11: "merged", 20: "label", 23: "run"}      # asked for: no cap
    assert state(verdict(20, "rerun"))[20] == "held"                                               # still blocked
    with pytest.raises(ArtexDistillError, match=r"unknown goal node\(s\): \[99\]"):
        state(verdict(99, "rerun"))


def test_an_intent_that_numbers_its_goals_serves_all_of_them(tmp_path):
    ax = Artex().goal(10, 1, "Is it on?").goal(11, 1, "Is it off?").goal(12, 1, "Is it dark?").fact(50, 10, "verified", "seen")
    intent, = (n for n in ax.nodes if n["kind"] == "intent")
    intent["title"] = "serves goal #10 (G6) and #11 (G7): look at #12"
    graph = S.read_graph(ax.tables(), policy(tmp_path), {})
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
        known = {r["original"]: [k["finding_id"] for k in r["known_facts"]] for r in rows(files, "rewrite.jsonl")}
        return {i: (it.disposition, it.cls) for i, it in got.items()}, known
    assert build("confirmed") == ({11: ("held", "target_unreachable")}, {})
    assert build("dismissed") == ({10: ("run", "no_proving_fact"), 11: ("run", "unknown")},
                                  {10: [], 11: ["artex-t1-fact-52"]})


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
    assert (pol.max_failures, len(pol.how_to_work), len(pol.how_to_work_repo)) == (2, 6, 1)
    assert "Give every proving fact an outcome and a verdict." in pol.how_to_work
    assert "SOURCE_COMMIT.txt" in pol.how_to_work_repo[0]
    assert sorted(n for n, x in pol.lanes.items() if x.get("repo_tree")) == ["fw-repo", "own-firmware-gap"]
    assert [b[0] for b in pol.blockers] == ["target_unreachable", "emulator_unsupported_operation", "tool_blocked",
                                            "input_missing"]


# ------------------------------------------------------------------ the slate

def test_slate_line_format_and_claim_key(tmp_path):
    # question and claim key as in SLATE_TEMPLATE_v1's rendered T-FW-D G1
    ax = Artex().goal(10, 1, "G7: What establishes the PL TX ring record layout and the per-word byte stride? "
                             "Path: core/ring.h:rec. Acceptance: quote Source: and stride (core/ring.h:1-2). Negative: no stride.")
    files, agg = rendered(ax, policy(tmp_path))
    text = files["slate_repo.txt"].decode("utf-8")
    assert text.startswith("TITLE: Repo goals\n[targetless] audit of the fixture\nSUBSYSTEM: repo\n"
                           "HOW TO WORK:\n- Quote one raw line.\n- Read the commit once.\nRULES for every goal:\n- ")
    assert text.split("\n\n")[0].endswith("\n# Anchors below are not checked against the pinned tree.")
    assert goal_lines(files) == [
        "G1 | [ck:2f342816] What establishes the PL TX ring record layout and the per-word byte stride? | "
        "Path: core/ring.h:rec | Acceptance: quote Source: and stride (core/ring.h:1-2). Negative: no stride."]
    assert "NEEDS" not in text
    assert (agg["slate"]["ready"], agg["slate"]["needs_anchor"]) == (1, 0)
    assert agg["anchors"] == "not checked against the pinned tree"


def test_missing_anchor_is_marked_not_invented(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("TITLE: x\n"
                     "G1 | [ck:00000000] Is the gap 76500 long? | Path: flow/img.py:GAP | Acceptance: Quote the GAP line. Negative: GAP differs.\n"
                     "V2 | [ck:00000001] What does a.tar hold? | Path: a.tar:list | Acceptance: Tools only. Quote 'tar -tvf' (a.tar:image).\n"
                     "G3 | [ck:00000002] Is bit 1 set? | Path: a.c:one | Acceptance: Quote it.\n"
                     "G4 | [ck:00000003] Is bit 1 set? | Path: b.c:two | Acceptance: Quote it.\n"
                     "G5 | [ck:00000004] Is the pad 0xFF? | Path: flow/img.py:PAD | Acceptance: Quote PAD.\n"
                     "G6 | [ck:00000005] Who pets the dog? Name every pet. | Path: dog.c:pet | Acceptance: Quote 'it'.\n"
                     "G7 | [ck:00000006] Who mows? | Path: lawn.c:mow | Acceptance: Quote mow and mower. Negative: neither is defined.\n", encoding="utf-8")
    ax = (Artex().goal(10, 1, "Is the gap 76500 long?")
          .goal(11, 1, "What does a.tar hold? Quote 'tar -tvf'.")
          .goal(12, 1, "Is bit 1 set?")
          .goal(13, 1, "Which unit is used? Path: hub/frames.py. Acceptance: quote the units."))
    ax.goal(20, 2, "Is the pad 0xFF? Path: other/img.py. Acceptance: quote it.")
    ax.goal(21, 2, "What does a.tar hold? Only count the links.")
    ax.goal(22, 2, "Who pets the dog?").goal(23, 2, "Who mows? Quote mow and").goal(24, 2, "Who mows? mow and mow")
    web, stray = tmp_path / "web-rendered.txt", tmp_path / "stray-rendered.txt"
    web.write_text("G1 | Which unit is used? | Path: hub/frames.py:UNIT | Acceptance: Quote the line of UNIT. Negative: UNIT is not defined.\n", encoding="utf-8")
    stray.write_text("G1 | Who paints? | Path: other.c:paint | Acceptance: Quote it.\n", encoding="utf-8")
    ax.goal(40, 4, "Which unit is used?")
    files, agg = rendered(ax, policy(tmp_path), [slate, web])
    assert S.source_index([stray], policy(tmp_path)) == {}            # no lane lists this slate
    ck = {q: S.claim_key(q) for q in ("Is the gap 76500 long?", "What does a.tar hold?", "Is bit 1 set?", "Is the pad 0xFF?",
                                      "Which unit is used?", "What does a.tar hold? Only count the links.",
                                      "Who pets the dog?", "Who mows?", "Who mows? mow and mow")}
    assert ["Read the commit once." in files[f"slate_{n}.txt"].decode("utf-8") for n in ("repo", "web")] == [True, False]
    assert goal_lines(files) == [
        f"G1 | [ck:{ck['Is the gap 76500 long?']}] Is the gap 76500 long? | Path: flow/img.py:GAP | "
        "Acceptance: Quote the GAP line. Negative: GAP differs.",
        f"G2 | [ck:{ck['Who mows?']}] Who mows? | Path: lawn.c:mow | "
        "Acceptance: Quote mow and mower. Negative: neither is defined."]
    # the web lane has an authored line for this question; goal 13 of the repo lane must not take it (N3 below)
    assert goal_lines(files, "slate_web.txt") == [
        f"G1 | [ck:{ck['Which unit is used?']}] Which unit is used? | Path: hub/frames.py:UNIT | "
        "Acceptance: Quote the line of UNIT. Negative: UNIT is not defined."]
    assert [ln for ln in broad(files).splitlines()[1:] if "CHECK FIRST" not in ln and "NOT READY" not in ln] == [
        f"N1 | [ck:{ck['What does a.tar hold?']}] What does a.tar hold? | Path: a.tar:list | "
        "Acceptance: Tools only. Quote 'tar -tvf' (a.tar:image).",
        "# N2 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # two authored lines disagree
        f"N2 | [ck:{ck['Is bit 1 set?']}] Is bit 1 set? | Path:  | Acceptance: ",
        "# N3 NEEDS ANCHOR before submitting (the goal names only hub/frames.py)",
        f"N3 | [ck:{ck['Which unit is used?']}] Which unit is used? | Path:  | Acceptance: quote the units.",
        "# N4 NEEDS ANCHOR before submitting (the goal names only other/img.py)",      # the authored file differs
        f"N4 | [ck:{ck['Is the pad 0xFF?']}] Is the pad 0xFF? | Path:  | Acceptance: quote it.",
        "# N5 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # asks something the authored line does not
        f"N5 | [ck:{ck['What does a.tar hold? Only count the links.']}] What does a.tar hold? Only count the links. | "
        "Path:  | Acceptance: ",
        "# N6 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # the authored line asks for more
        f"N6 | [ck:{ck['Who pets the dog?']}] Who pets the dog? | Path:  | Acceptance: ",
        "# N7 NEEDS ANCHOR AND ACCEPTANCE before submitting",         # half a word is not the same words
        f"N7 | [ck:{ck['Who mows? mow and mow']}] Who mows? mow and mow | Path:  | Acceptance: "]
    assert [(r["gid"], r["anchor_from"]) for r in rows(files, "goals.jsonl") if r["slate"].endswith("_repo.txt")] == [
        ("G1", "source_slate"), ("N1", "source_slate"), ("N2", ""), ("N3", ""), ("N4", ""), ("N5", ""), ("N6", ""),
        ("G2", "source_slate"), ("N7", "")]
    assert {k: agg["slate"][k] for k in ("ready", "needs_rewrite", "needs_anchor", "needs_acceptance")} == {
        "ready": 3, "needs_rewrite": 7, "needs_anchor": 6, "needs_acceptance": 4}
    # the gate takes no goal from a not_ready file, and the ready ones are well formed
    p = tmp_path / "out.txt"
    p.write_bytes(files["not_ready_repo.txt"])
    assert S.load_gate().parse_slate(p) == []
    p.write_bytes(files["slate_repo.txt"])
    assert [g["malformed"] for g in S.load_gate().parse_slate(p)] == [False, False]


def test_a_goals_own_words_win_over_the_authored_line(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("G1 | Is it on? | Path: a.c:on | Acceptance: Authored.\n"
                     "G2 | Is it off? | Path: a.c:off | Acceptance: Authored.\n", encoding="utf-8")
    ax = (Artex().goal(10, 1, "Is it on? Path: a.c:on. Acceptance: its own.")
          .goal(11, 1, "Is it off? Path: a.c:other. Acceptance: its own.").goal(12, 1, "Is it off? Path: a.c.")
          .goal(13, 1, "Is it off? Path: a.c:other."))
    files, _ = rendered(ax, policy(tmp_path), [slate])
    assert [ln.split("? | ")[1] for ln in goal_lines(files, "not_ready_repo.txt")] == [
        "Path: a.c:on | Acceptance: its own.", "Path: a.c:other | Acceptance: its own.",
        "Path: a.c:off | Acceptance: Authored.", "Path: a.c:other | Acceptance: "]
    assert [r["anchor_from"] for r in rows(files, "goals.jsonl")] == ["goal", "goal", "source_slate", "goal"]


def test_render_runs_the_self_check(tmp_path):
    ax, pol = Artex().goal(10, 1, READY), policy(tmp_path)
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
    files, _ = rendered(Artex().goal(10, 77, READY), policy(tmp_path))
    assert files["slate_task-77.txt"].decode("utf-8").splitlines()[1] == \
        "# NEEDS TARGET LINE: state the target and the pinned commit"


# ------------------------------------------------------------------ not ready, rewritten, inconclusive

BROAD = "Analyze the lamp, and who feeds it?"


def rewrite(original, question, path="road.c:lamp", acceptance="Quote the line. Negative: no line sets it.",
            duplicate=False):
    return Rewrite(original, question, path, acceptance, duplicate)


def with_rewrites(ax, pol, *rws, staged=None):
    """(items by goal, files, aggregates)"""
    graph = S.read_graph(ax.tables(), pol, {}, rws)
    items, pairs = S.decide(graph, pol, staged or {})
    return ({it.goal.id: it for it in items}, *S.render(items, pairs, graph, pol, staged or {}))


@pytest.mark.parametrize("acceptance, ready", [
    ("No assignment exists.", False),
    ("Quote the assignment. Negative: no assignment exists.", True),
])
def test_a_negative_only_acceptance_is_in_no_slate(tmp_path, acceptance, ready):
    title = "Who sets the lamp? Path: road.c:lamp. Acceptance: " + acceptance
    _, files, agg = with_rewrites(Artex().goal(11, 1, title), policy(tmp_path))
    lines = goal_lines(files) if "slate_repo.txt" in files else []
    assert (len(lines), agg["slate"]["ready"], agg["not_ready_by_reason"]) == (
        (1, 1, {}) if ready else (0, 0, {"acceptance_no_evidence": 1}))


def test_a_goal_that_is_not_ready_is_a_rewrite_request_and_in_no_slate(tmp_path):
    ax = (Artex().goal(10, 1, BROAD).fact(50, 10, "incomplete", "read /workspace/main/fixture-fw/src/road.c and side.c",
                                          detail="src/road.c:4, /workspace/i7/dump.py; also src/side.c")
          .fact(51, 10, "verified", "guess in other.c", recorded=False).goal(11, 1, READY))
    _, files, agg = with_rewrites(ax, policy(tmp_path))
    assert [ln.split("] ")[1].split(" |")[0] for ln in goal_lines(files)] == ["Who sets the lamp?"]
    assert "N1 | [ck:" + S.claim_key(BROAD) + "] " + BROAD in broad(files)
    row, = rows(files, "rewrite.jsonl")
    known = row.pop("known_facts")
    assert [k["finding_id"] for k in known] == ["artex-t1-fact-50"]
    assert row == {
        "original": 10, "artex_task": 1, "lane": "repo", "gid": "N1", "claim_key": S.claim_key(BROAD),
        "attempts": [10], "reason_unproven": "evidence_refused", "question": BROAD, "place": "", "acceptance": "",
        "not_ready": [{"code": "no_staged_file", "why": "Path names no single file"},
                      {"code": "several_questions", "why": 'a second request: "and who"'},
                      {"code": "no_acceptance", "why": "none"},
                      {"code": "open_ended_verb", "why": '"analyze" of something with no name or address'}],
        "candidate_files": [{"file": "src/road.c", "facts": [50]}, {"file": "src/side.c", "facts": [50]}],
        "returned": [], "write": {
            "to": "<data-dir>/inputs/rewrites/<name>.jsonl, one line per narrow goal",
            "line": {"original": 10, "question": "", "path": "", "acceptance": ""},
            "rules": row["write"]["rules"]}}
    assert (agg["slate"]["ready"], agg["slate"]["needs_rewrite"]) == (1, 1)
    assert agg["not_ready_by_reason"] == {"no_acceptance": 1, "no_staged_file": 1, "open_ended_verb": 1,
                                          "several_questions": 1}
    # a staging manifest limits both the goals and the candidate files
    _, files, _ = with_rewrites(ax, policy(tmp_path), staged={"repo": frozenset(["src/side.c"])})
    assert [(r["original"], [c["file"] for c in r["candidate_files"]], r["not_ready"][0]["code"])
            for r in rows(files, "rewrite.jsonl")] == [(10, ["src/side.c"], "no_staged_file"),
                                                       (11, [], "file_not_staged")]


def test_rewrites_replace_the_original_for_good(tmp_path):
    ax, pol = Artex().goal(10, 1, BROAD), policy(tmp_path)
    parts = rewrite(10, "Who sets the lamp?"), rewrite(10, "Who feeds the lamp?", path="power.c:feed")
    got, files, agg = with_rewrites(ax, pol, *parts)
    assert (got[10].disposition, [p.state for p in got[10].parts]) == ("split", ["new", "new"])
    assert [ln.split("] ")[1] for ln in goal_lines(files)] == [
        "Who sets the lamp? | Path: road.c:lamp | Acceptance: Quote the line. Negative: no line sets it.",
        "Who feeds the lamp? | Path: power.c:feed | Acceptance: Quote the line. Negative: no line sets it."]
    assert "# G2 is a rewrite of goal 10" in files["slate_repo.txt"].decode("utf-8")
    assert [(g["artex_goal"], g["rewrite_of"], g["ready"], g["anchor_from"]) for g in rows(files, "goals.jsonl")] == [
        (10, 10, True, "rewrite")] * 2
    assert "not_ready_repo.txt" not in files and rows(files, "rewrite.jsonl") == []
    assert agg["rewrites"] == {"read": 2, "new": 2, "check": 0, "returned": 0, "asked": 0, "answered": 0, "waiting": 0}

    # asked in ARTEX: one proven, one open. The broad goal stays away; the open one is a candidate of its own.
    ax.proven(20, 2, f"G1: [ck:{parts[0].claim_key}] Who sets the lamp?").goal(21, 2, "G2: Who feeds the lamp?")
    got, files, _ = with_rewrites(ax, pol, *parts)
    assert {i: it.disposition for i, it in got.items()} == {10: "split", 21: "run"}
    assert [(p.state, p.by) for p in got[10].parts] == [("answered", 20), ("asked", 21)]
    assert [ln.split("] ")[1].split(" | Acc")[0] for ln in goal_lines(files)] == [
        "Who feeds the lamp? | Path: power.c:feed"]
    assert [g["rewrite_of"] for g in rows(files, "goals.jsonl")] == [10]          # read back from the rewrite

    # all proven: the original is answered
    ax.proven(30, 3, "Who feeds the lamp?")
    got, files, _ = with_rewrites(ax, pol, *parts)
    assert (got[10].disposition, got[10].by, "slate_repo.txt" in files) == ("answered", 30, False)
    assert got[21].disposition == "answered"


def test_a_rewrite_that_is_not_ready_is_returned(tmp_path):
    ax, pol = Artex().goal(10, 1, BROAD), policy(tmp_path)
    bad = [rewrite(10, "Who sets the lamp?", path=""), rewrite(10, "Who feeds it?", duplicate=True),
           rewrite(10, "Who dims it?", acceptance="Quote the line. Negative: none. sk-" + "a" * 40)]
    got, files, agg = with_rewrites(ax, pol, *bad)
    assert got[10].disposition == "split" and "slate_repo.txt" not in files
    row, = rows(files, "rewrite.jsonl")
    assert (row["original"], row["not_ready"]) == (10, [])
    assert [(r["question"], [x["code"] for x in r["not_ready"]]) for r in row["returned"]] == [
        ("Who sets the lamp?", ["no_staged_file"]), ("Who feeds it?", ["duplicate_question"]),
        ("Who dims it?", ["not_plain_text"])]
    assert (agg["rewrites"]["returned"], agg["rewrites"]["new"]) == (3, 0)
    good = with_rewrites(ax, pol, rewrite(10, "Who sets the lamp?"))[1]
    assert len(goal_lines(good)) == 1 and rows(good, "rewrite.jsonl") == []


def test_a_goal_and_its_rewrites_are_different_questions(tmp_path):
    pol = policy(tmp_path)
    ax = (Artex().goal(10, 1, "Who first writes reg_a or reg_b?").goal(20, 2, "Who writes reg_a, reg_b?")
          .goal(21, 3, "Who reads reg_a, reg_b?"))
    assert [(p[0], p[1]) for p in decided(ax, pol)[1]] == [(10, 20), (10, 21), (20, 21)]
    parts = rewrite(10, "Who writes reg_a, reg_b?"), rewrite(10, "Who reads reg_a, reg_b?")
    graph = S.read_graph(ax.tables(), pol, {}, parts)
    assert S.decide(graph, pol)[1] == []
    # one rewrite asked twice is one question, whatever ARTEX made of its words
    ax.goal(30, 3, f"[ck:{parts[0].claim_key}] shorter now")
    graph = S.read_graph(ax.tables(), pol, {}, parts)
    assert S.relation(graph.goals[20], graph.goals[30], pol) == ("same", "rewrite")


def test_rewrites_lift_the_repeat_cap_but_not_a_blocker(tmp_path):
    ax = Artex().goal(10, 1, BROAD).goal(20, 2, BROAD)
    assert decided(ax, policy(tmp_path))[0][20].disposition == "held"
    part = rewrite(10, "Who sets the lamp?")                                 # written for the first attempt
    assert with_rewrites(ax, policy(tmp_path), part)[0][20].disposition == "split"
    _, files, _ = with_rewrites(ax, policy(tmp_path), part)
    # goal 20 stands for both attempts; the rewrite still came from goal 10
    assert "# G1 is a rewrite of goal 10" in files["slate_repo.txt"].decode("utf-8").splitlines()
    assert [(g["artex_goal"], g["rewrite_of"]) for g in rows(files, "goals.jsonl")] == [(20, 10)]
    returned = rows(with_rewrites(ax, policy(tmp_path), rewrite(10, "Who sets the lamp?", path=""))[1],
                    "rewrite.jsonl")
    assert [(r["original"], [x["original"] for x in r["returned"]], r["write"]["line"]["original"])
            for r in returned] == [(20, [10], 10)]          # written again for goal 10, not the goal it merged into
    # two originals merged into a third: each returned rewrite is written again for its own original
    ax3 = Artex().goal(10, 1, BROAD).goal(20, 2, BROAD).goal(30, 3, BROAD)
    back = [rewrite(10, "Who sets the lamp?", path=""), rewrite(20, "Who feeds the lamp?", path="")]
    request, = rows(with_rewrites(ax3, policy(tmp_path), *back)[1], "rewrite.jsonl")
    assert (request["original"], [(x["original"], x["write"]["original"]) for x in request["returned"]]) == (
        30, [(10, 10), (20, 20)])
    ax.fact(50, 20, "blocked", "connection refused")
    got, files, agg = with_rewrites(ax, policy(tmp_path), part)
    assert (got[20].disposition, "slate_repo.txt" in files, agg["rewrites"]["waiting"]) == ("held", False, 1)


@pytest.mark.parametrize("task, title", [
    (4, "Who sets the lamp? Path: other.c:foo."),                              # another lane, another place
    (4, "Who sets the lamp? Path: road.c:lamp."),                              # another lane
    (2, "Who sets the lamp? Path: other.c:foo."),                              # another place
    (2, "Who sets the lamp? Source: road.c:lamp. Path: other.c:foo."),         # two places
    (2, "Who sets the lamp? Path: road.c:lamp. Source: other.c:foo."),
])
def test_a_proof_elsewhere_never_closes_a_rewrite(tmp_path, task, title):
    """A same-question proof that is not linked goes to a person (CHECK FIRST); the original stays open."""
    part = rewrite(10, "Who sets the lamp?")
    ax = Artex().goal(10, 1, BROAD).proven(40, task, title)
    got, files, agg = with_rewrites(ax, policy(tmp_path), part)
    assert (got[10].disposition, [(p.state, p.by) for p in got[10].parts]) == ("split", [("check", 40)])
    text = files["slate_repo.txt"].decode("utf-8").splitlines()
    assert f"# G1 CHECK FIRST: goal 40 (task {task}, proven) asks the same question and is not linked to this " \
           "rewrite" in text
    assert (agg["rewrites"]["check"], agg["rewrites"]["answered"]) == (1, 0)


def test_a_claim_marker_in_the_prose_links_nothing(tmp_path):
    part = rewrite(10, "Who sets the lamp?")
    ax = Artex().goal(10, 1, BROAD).proven(40, 2, f"Who drives another circuit? Acceptance: Compare [ck:{part.claim_key}]")
    got, _, agg = with_rewrites(ax, policy(tmp_path), part)
    assert ([(p.state, p.by) for p in got[10].parts], agg["rewrites"]["answered"]) == ([("new", None)], 0)
    ax = Artex().goal(10, 1, BROAD).proven(40, 2, f"G1 | [ck:{part.claim_key}] Who drives another circuit?")
    assert with_rewrites(ax, policy(tmp_path), part)[0][10].disposition == "answered"   # where a slate puts it


def test_an_authored_anchor_elsewhere_keeps_the_goal_unlinked(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("G1 | Who sets the lamp? | Path: other.c:foo | Acceptance: Quote it.\n", encoding="utf-8")
    part = rewrite(10, "Who sets the lamp?")
    ax = Artex().goal(10, 1, BROAD).proven(40, 2, "Who sets the lamp?")
    pol = policy(tmp_path)
    graph = S.read_graph(ax.tables(), pol, S.source_index([slate], pol), [part])
    assert (graph.goals[40].anchor, graph.goals[40].origin) == ("other.c:foo", 0)
    slate.write_text("G1 | Who sets the lamp? | Path: road.c:lamp | Acceptance: Quote it.\n", encoding="utf-8")
    graph = S.read_graph(ax.tables(), pol, S.source_index([slate], pol), [part])
    assert (graph.goals[40].anchor, graph.goals[40].origin) == ("road.c:lamp", 10)


@pytest.mark.parametrize("lines, linked", [
    (["G1 | Who sets the lamp? | Path: other.c:foo | Acceptance: Quote it."], False),
    (["G1 | Who sets the lamp? | Path: other.c:foo | Acceptance: Quote it.",
      "G2 | Who sets the lamp? | Path: third.c:bar | Acceptance: Quote it."], False),        # ambiguous: refused
    (["G1 | Who sets the lamp? | Path: road.c:lamp | Acceptance: Quote it."], True),
])
def test_all_three_consumers_resolve_the_authored_anchor_alike(tmp_path, lines, linked):
    from mlops.artex_distill import recall, scorecard
    (tmp_path / "inputs" / "slates").mkdir(parents=True)
    (tmp_path / "inputs" / "slates" / "old-rendered.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    part, pol = rewrite(10, "Who sets the lamp?"), policy(tmp_path)
    ax = Artex().goal(10, 1, BROAD).proven(40, 2, "Who sets the lamp?")
    tb = ax.tables()
    graph = S.read_graph(tb, pol, S.source_index(sorted((tmp_path / "inputs" / "slates").glob("*")), pol), [part])
    links = S.shared_links([part], tb["recall_nodes"], tb["recall_tasks"], tmp_path / "inputs", pol)
    rec = {r["metadata"]["node"]: r["metadata"].get("rewrite_of") for r in recall.compute(tb, links)
           if r["metadata"]["kind"] == "goal"}
    card = scorecard.rewritten({"scorecard_nodes": tb["recall_nodes"], "exploration_edges": tb["exploration_edges"]},
                               [part], links=links)
    assert (graph.goals[40].origin, rec[40], card["originals_proven"]) == ((10, 10, 1) if linked else (0, None, 0))


def test_linking_applies_the_staging_manifest_in_the_graph(tmp_path):
    part, pol = rewrite(10, "Who sets the lamp?"), policy(tmp_path)
    tb = Artex().goal(10, 1, BROAD).proven(40, 2, "Who sets the lamp? Path: road.c:lamp.").tables()
    assert S.read_graph(tb, pol, {}, [part], {"repo": frozenset({"road.c"})}).goals[40].origin == 10
    assert S.read_graph(tb, pol, {}, [part], {"repo": frozenset({"other.c"})}).goals[40].origin == 0


def test_a_proof_where_the_rewrite_asks_closes_it(tmp_path):
    part = rewrite(10, "Who sets the lamp?")
    # asked after the rewrite, in its lane, at its place: linked and credited
    ax = Artex().goal(10, 1, BROAD).proven(20, 2, "Who sets the lamp? Path: road.c:lamp.")
    got, _, agg = with_rewrites(ax, policy(tmp_path), part)
    assert (got[10].disposition, got[10].by, agg["rewrites"]["check"]) == ("answered", 20, 0)
    # proven before the rewrite was written: a person checks it first
    for older in ("Who sets the lamp? Path: road.c:lamp.",
                  "Who sets the lamp? Path: road.c:lamp. Acceptance: Quote the line. Negative: no line sets it."):
        ax = Artex().proven(8, 2, older).goal(10, 1, BROAD)
        got, files, _ = with_rewrites(ax, policy(tmp_path), part)
        assert (got[10].disposition, [(p.state, p.by) for p in got[10].parts]) == ("split", [("check", 8)])


@pytest.mark.parametrize("text, codes", [
    ("Who sets the lamp? Source: road.c:lamp. Acceptance: Quote the line. Negative: no line sets it.",
     ["no_staged_file"]),
    ("Who sets the lamp? Path: road.c: lamp. Acceptance: Quote the line. Negative: no line sets it.",
     ["no_staged_file"]),
    ("Path: road.c:lamp. Acceptance: Quote the line. Negative: no line sets it.", ["no_question"]),
    ("(Quote the assignment. Negative: no assignment.) Path: road.c:lamp.", ["no_question"]),
    ("Who sets the lamp? Path: road.c. Acceptance: Quote the line. Negative: no line sets it.", ["no_symbol"]),
    ("Who sets the lamp? Path: road.c:lamp. Acceptance: Quote the line. " + "y" * 1100 + " Negative: no line sets it.",
     ["acceptance_no_negative", "too_long"]),
])
def test_only_what_is_rendered_is_judged_ready(tmp_path, text, codes):
    files, agg = rendered(Artex().goal(10, 1, text).goal(11, 1, READY), policy(tmp_path))
    assert [ln.split("] ")[1].split(" |")[0] for ln in goal_lines(files)] == ["Who sets the lamp?"]     # goal 11
    assert [x["code"] for x in rows(files, "rewrite.jsonl")[0]["not_ready"]] == codes
    assert agg["slate"]["ready"] == 1


def test_a_literal_cut_mark_is_no_cut(tmp_path):
    ax = Artex().goal(10, 1, "Which value is the lamp set to [cut] Path: road.c:lamp. Acceptance: Quote the "
                             "line that sets it. Negative: no line sets it.")
    files, agg = rendered(ax, policy(tmp_path))
    assert (len(goal_lines(files)), agg["slate"]["ready"]) == (1, 1)


def test_the_self_check_refuses_a_malformed_goal(tmp_path):
    with pytest.raises(ArtexDistillError, match="read back"):
        S._self_check(b"G1 | [ck:00000000] Who? | Path:  | Acceptance: x\n", [("G1", "Who?", "", "00000000")])
    S._self_check(b"G1 | [ck:00000000] Who? | Path: a.c:b | Acceptance: x\n", [("G1", "Who?", "a.c:b", "00000000")])


def test_stdout_names_only_the_known_redactions(tmp_path):
    ax = Artex().goal(40, 4, "Who? Path: a.c:b. Acceptance: Quote it. Negative: no line.", "inconclusive")
    ax.nodes[0].update(ending_reason="tooling_gap", ending_needs="a decoder [REDACTED:TARGET_CANARY] sk-" + "a" * 40)
    assert rendered(ax, policy(tmp_path))[1]["redactions"] == {"api_key": 1, "other": 1}


def test_an_inconclusive_goal_is_held_until_a_change_lifts_its_reason(tmp_path):
    ax = Artex().goal(40, 4, READY, "inconclusive").goal(41, 4, "Is /ftp open?")
    ax.nodes[0].update(ending_reason="tooling_gap", ending_needs="a decoder for it", ended_epoch=5000)

    def state(extra=""):
        it = decided(ax, policy(tmp_path, extra))[0]
        return {i: (x.disposition, x.cls, x.held_for) for i, x in it.items()}
    held = {40: ("held", "tooling_gap", "a decoder for it"), 41: ("run", "unknown", "")}
    assert state() == held
    assert state(verdict(40, "rerun")) == held                               # a verdict is no change of the target
    assert state(CHANGE.format("tooling_gap", "web", "1970-01-01T01:23:21Z"))[40][0] == "run"               # 5001
    assert state(CHANGE.format("any", "web", "1970-01-01T01:23:21Z"))[40][0] == "run"
    assert state(CHANGE.format("tooling_gap", "web", "1970-01-01T01:23:20Z")) == held                       # 5000
    assert state(CHANGE.format("tooling_gap", "repo", "1970-01-01T01:23:21Z")) == held
    assert state(CHANGE.format("data_absent", "web", "1970-01-01T01:23:21Z")) == held
    files, agg = rendered(ax, policy(tmp_path))
    assert [(r["artex_goal"], r["reason"], r["fix_first"]) for r in rows(files, "held.jsonl")] == [
        (40, "tooling_gap", "a decoder for it")]
    assert agg["candidates"] == {"open": 1, "weak_proof": 0, "inconclusive": 1}
    # asked again later and left open: the ending of the first attempt still holds it
    ax.goal(42, 4, READY)
    assert state()[42] == held[40]
    # ARTEX gives none of the fields
    ax.nodes[0].update(ending_reason=None, ending_needs=None, ended_epoch=None)
    assert state()[42] == ("held", "inconclusive_unstated", "a precondition the goal did not name")
    assert state(CHANGE.format("inconclusive_unstated", "web", "1970-01-01T01:23:21Z"))[42][0] == "run"


def test_a_blocker_may_not_take_the_name_of_an_ending(tmp_path):
    with pytest.raises(ArtexDistillError, match=r"has the name of an inconclusive reason class"):
        policy(tmp_path, '\n[[blocker]]\nclass = "data_absent"\npattern = "x"\nneeds = "y"\n')


def test_plain_lookups_are_marked_and_still_proposed(tmp_path):
    ax = (Artex().goal(10, 1, "What is the default lamp level? Path: road.c:LEVEL. Acceptance: Quote it. "
                              "Negative: LEVEL is not defined.")
          .goal(11, 1, READY))
    _, files, agg = with_rewrites(ax, policy(tmp_path))
    text = files["slate_repo.txt"].decode("utf-8")
    assert [ln for ln in text.splitlines() if "LOOKUP" in ln] == [
        "# G1 PLAIN LOOKUP, a script may do (asks for a value or a presence in one text file). Advice only."]
    assert (len(goal_lines(files)), agg["slate"]["plain_lookup"]) == (2, 1)
    assert [g["plain_lookup"] for g in rows(files, "goals.jsonl")] == [True, False]


def test_cli_reads_rewrites_and_the_staging_manifest(tmp_path, monkeypatch, capsys):
    tb = Artex().goal(10, 1, BROAD).tables()

    def runner(argv, stdin, timeout_s):
        name = stdin.decode("utf-8").split("\n", 1)[0].removeprefix("-- extract: ")
        return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
    monkeypatch.setattr(cli, "subprocess_runner", runner)
    policy(tmp_path)
    folder = tmp_path / "d" / "inputs" / "rewrites"
    folder.mkdir(parents=True)
    (folder / "a.jsonl").write_text(json.dumps({"original": 10, "question": "Who sets the lamp?", "path": "road.c:lamp",
                                                "acceptance": "Quote the line. Negative: no line sets it."}) + "\nx\n",
                                    encoding="utf-8")
    listed = tmp_path / "m.jsonl"
    listed.write_text(json.dumps({"path": "other.c", "sha256": "0" * 64, "size": 1, "source": "x"}) + "\n",
                      encoding="utf-8")
    args = ["next-slate", "--data-dir", str(tmp_path / "d"), "--config", str(tmp_path / "next_slate.toml")]
    assert cli.main(args) == 0
    man = json.loads(capsys.readouterr().out)
    assert (man["slate"]["ready"], man["rewrites"]["read"], man["rewrites"]["bad_lines"]) == (1, 1, 1)
    assert cli.main([*args, "--stage-manifest", f"repo={listed}"]) == 0
    man = json.loads(capsys.readouterr().out)
    assert (man["slate"]["ready"], man["rewrites"]["returned"]) == (0, 1)
    assert cli.main([*args, "--stage-manifest", f"nowhere={listed}"]) == 2
    assert "--stage-manifest nowhere: give a lane of the config" in capsys.readouterr().err
    # <data-dir>/inputs/staging/<lane>.jsonl: the manifest recall and the scorecard read too
    (tmp_path / "d" / "inputs" / "staging").mkdir()
    shutil.copy(listed, tmp_path / "d" / "inputs" / "staging" / "repo.jsonl")
    assert cli.main(args) == 0
    man = json.loads(capsys.readouterr().out)
    assert (man["slate"]["ready"], man["rewrites"]["returned"]) == (0, 1)


# ------------------------------------------------------------------ known facts

def test_known_facts_are_recorded_ones_only(tmp_path):
    q = "Is the clock right?"
    end = " Path: a.c:CLK. Acceptance: Quote the line of CLK. Negative: CLK is not defined."
    ax = (Artex().goal(10, 1, q + end).fact(50, 10, "verified", "older reading").fact(51, 10, "verified", "clock is 48k", detail="a.c:4")
          .fact(52, 10, "verified", "guessed", recorded=False)
          .goal(20, 2, q + end).fact(53, 20, "incomplete", "half read").fact(54, 20, None, "seen, no outcome"))
    ax.goal(11, 1, "Unrelated?").fact(55, 11, "verified", "other goal's fact", recorded=False)
    files, agg = rendered(ax, policy(tmp_path, CHANGE.format("any", "repo", "2026-12-31T00:00:00Z")))
    # with room for all: blocked ranks last although it is the newest
    ax.fact(70, 20, "blocked", "stopped", epoch=1000)
    pol = policy(tmp_path, CHANGE.format("any", "repo", "2026-12-31T00:00:00Z"))
    assert [k["finding_id"][-2:] for k in rows(rendered(ax, replace(pol, max_known=9))[0], "known_repo.jsonl")] == [
        "51", "50", "54", "53", "70"]
    known = rows(files, "known_repo.jsonl")
    assert [(k["gid"], k["finding_id"], k["prior_answer"]) for k in known] == [
        ("G1", "artex-t1-fact-51", "[verified] clock is 48k | a.c:4"),
        ("G1", "artex-t1-fact-50", "[verified] older reading |"),         # newest first within an outcome
        ("G1", "artex-t2-fact-54", "[no outcome] seen, no outcome |")]    # capped at 3: the incomplete one is out
    assert {k: v for k, v in known[0].items() if k not in ("gid", "finding_id", "prior_answer")} == {
        "anchor": "a.c:CLK", "claim": q, "pre_close_eligible": False, "span_shas": [], "commit": "65e11051",
        "repo": "fixture-fw", "subsystem": "repo", "artex_task": 1, "artex_goal": 10}
    assert set(S.KNOWN_KEYS) | {"gid"} == set(known[0])
    assert (agg["slate"]["known_facts"], agg["slate"]["goals_with_known_facts"]) == (3, 1)


# ------------------------------------------------------------------ ARTEX text is data

def test_artex_text_is_redacted_flattened_and_bounded(tmp_path):
    key = "sk-" + "a" * 40
    ax = (Artex().goal(10, 1, f"Is\x1b[31m the\nG9 | [ck:00000000] injected | key {key}\u202e safe? "
                             "Path: a.c:b. Acceptance: Negative: no line. " + "y" * 3000)
          .fact(50, 10, "verified", "z" * 5000, detail=key))
    ax.fact(51, 10, "verified", "short", detail=f"password={'q' * 12}")
    files, agg = rendered(ax, policy(tmp_path))
    line, = goal_lines(files, "not_ready_repo.txt")                    # cut, so it is not ready
    head, acc = line.split(" | Acceptance: ")
    assert head == ("N1 | [ck:" + S.claim_key("Is the G9 | [ck:00000000] injected | key [REDACTED:api_key] safe?")
                    + "] Is the G9 | [ck:00000000] injected | key [REDACTED:api_key] safe? | Path: a.c:b")
    assert acc == "Negative: no line. " + "y" * (S.ACCEPTANCE_CHARS - 25) + " [cut]"
    request, = rows(files, "rewrite.jsonl")
    assert request["not_ready"][-1] == {"code": "too_long", "why": "cut to fit: acceptance; shorten it"}
    got = {k["finding_id"]: k["prior_answer"] for k in request["known_facts"]}
    assert got["artex-t1-fact-51"] == "[verified] short | [REDACTED:credential]"
    assert got["artex-t1-fact-50"] == "[verified] " + "z" * (S.FACT_CHARS - 17) + " [cut]"
    assert b"sk-a" not in b"".join(files.values())
    # the listed line, the request's question and the claim of its two known facts
    assert agg["redactions"] == {"api_key": 4, "credential": 1}


@pytest.mark.parametrize("hidden", ["\u200b", "\u00ad", "\x00", "\ufe0f", "\u034f", "\u3164"])
def test_a_secret_split_by_an_invisible_character_is_redacted(hidden):
    key = "sk-" + "a" * 8 + hidden + "a" * 8
    assert S.clean(f"key {key} end", 100) == "key [REDACTED:api_key] end"
    assert S.clean(f"plain{hidden} text", 100) == "plain text"


@pytest.mark.parametrize("seq", ["\x1b[0m", "\x1b[1;31m", "\x9b0m", "\x1b]0;title\x07", "\x1b]8;;http://a\x1b\\", "\x1b(B",
                                 "\x1b\u200b[0m", "\\x1b[0m", "\\u001b[31m", "\\033[K"])
def test_a_secret_split_by_an_escape_sequence_is_redacted(seq):
    assert S.clean(f"key ghp_{'a' * 10}{seq}{'b' * 30} end", 100) == "key [REDACTED:api_key] end"
    assert S.clean(f"a{seq}b [0m c[3] \\x1b", 100) == "ab [0m c[3] \\x1b"      # only whole sequences go


def test_a_secret_joined_by_a_removed_marker_is_redacted():
    assert S.clean("sk-aaaaaaaa| Path:x", 100) == "sk-aaaaaaaaPath:x"
    assert S.clean("sk-aaaaaaaaaa-| Acceptance:x", 100) == "[REDACTED:api_key]:x"


def test_held_dropped_pairs_and_label_files_are_cleaned_too(tmp_path):
    key = "sk-" + "a" * 20
    ax = (Artex().goal(40, 4, f"Is {key} open?").fact(50, 40, "blocked", "connection refused")
          .goal(10, 1, f"Is {key} old? Acceptance: {key}").proven(20, 2, f"Is {key} old? Acceptance: {key}")
          .goal(11, 1, f"Is {key} odd?").proven(21, 2, f"Is {key} odd? Path: {key}/x:y")
          .goal(12, 1, f"Is {key} read?", "met").fact(51, 12, None, key, proves=True))
    ax.nodes[-1]["evidence"] = "y" * 13000 + key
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


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


@pytest.mark.parametrize("manifest", [None, "my note, no JSON", "[1]", '{"note": "mine"}'])
def test_existing_drafts_are_never_touched(tmp_path, manifest):
    """A draft whose manifest is annotated, broken or gone keeps its folder; the content gets a folder of its own."""
    out, day = tmp_path / "next_slate", datetime(2026, 12, 21)
    first = S.publish(out, {"x.txt": b"one"}, {}, day)["dir"]
    (out / first / "manifest.json").unlink()
    if manifest is not None:
        (out / first / "manifest.json").write_text(manifest, encoding="utf-8")
    for d in range(1, 26):
        (out / f"202611{d:02d}_0123abcd").mkdir()
    before = _tree(out)
    got = S.publish(out, {"x.txt": b"one"}, {}, day)
    assert (got["written"], got["dir"]) == (True, f"{first}-2")
    again = S.publish(out, {"x.txt": b"one"}, {}, day)
    assert (again["written"], again["dir"]) == (False, f"{first}-2")
    after = _tree(out)
    assert {k: after[k] for k in before} == before
    assert sorted(set(after) - set(before)) == [f"{first}-2", f"{first}-2/manifest.json", f"{first}-2/x.txt"]


def test_an_annotated_manifest_still_names_its_content(tmp_path):
    out, day = tmp_path / "next_slate", datetime(2026, 12, 21)
    man = out / S.publish(out, {"x.txt": b"one"}, {}, day)["dir"] / "manifest.json"
    man.write_text(json.dumps(dict(json.loads(man.read_text(encoding="utf-8")), note="mine")), encoding="utf-8")
    before = _tree(out)
    assert S.publish(out, {"x.txt": b"one"}, {}, datetime(2026, 12, 22))["written"] is False
    assert _tree(out) == before


def test_a_leftover_of_a_killed_write_is_ignored(tmp_path):
    out = tmp_path / "next_slate"
    (out / ".tmp-abcd1234").mkdir(parents=True)
    (out / ".tmp-abcd1234" / "x.txt").write_bytes(b"on")
    (out / ".tmp-abcd1234" / "manifest.json").write_text("{", encoding="utf-8")
    before = _tree(out)
    got = S.publish(out, {"x.txt": b"one"}, {}, datetime(2026, 12, 21))
    assert got["written"] is True
    assert {k: v for k, v in _tree(out).items() if k.startswith(".tmp-")} == before


def test_a_draft_carries_the_local_date(tmp_path, monkeypatch):
    class Any(type):
        def __instancecheck__(cls, x):
            return isinstance(x, datetime)

    class Clock(datetime, metaclass=Any):
        @classmethod
        def now(cls, tz=None):                                  # 23:30 at UTC-6
            return datetime(2026, 12, 22, 5, 30, tzinfo=tz) if tz else datetime(2026, 12, 21, 23, 30)
    tb = Artex().goal(10, 1, "Is the zebra crossing lit?").tables()

    def runner(argv, stdin, timeout_s):
        name = stdin.decode("utf-8").split("\n", 1)[0].removeprefix("-- extract: ")
        return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
    policy(tmp_path)
    monkeypatch.setattr(cli, "subprocess_runner", runner)
    monkeypatch.setattr(S, "datetime", Clock)
    assert cli.main(["next-slate", "--data-dir", str(tmp_path), "--config", str(tmp_path / "next_slate.toml")]) == 0
    draft, history = sorted((tmp_path / "next_slate").iterdir())
    assert (draft.name[:9], history.name) == ("20261221_", "history.jsonl")


def test_a_goal_of_a_task_that_never_started_says_so(tmp_path):
    ax = (Artex().goal(10, 1, "Is the lane mapped?", settled=False, status="created")
          .goal(20, 2, "Is the lane mapped?").goal(21, 2, "Is the fan on?")
          .goal(30, 3, "Who feeds the dog?", settled=False, status="created"))
    for t in (1, 3):
        ax.tasks[t].update(tool_calls=0, llm_calls=0)
    ax.tasks[2]["status"] = "paused"                            # not over, but it did start

    def marks():
        return [ln for ln in broad(rendered(ax, policy(tmp_path))[0]).splitlines()
                if "never started" in ln]
    # N1 also carries the attempt of task 1; N2 has nothing to cancel
    assert marks() == ["# N1 task 1 exists but never started: cancel it first",
                       "# N3 task 3 exists but never started: cancel it first"]
    ax.tasks[1]["status"], ax.tasks[3]["status"] = "failed", "done"             # over, whatever it did
    assert marks() == []


def test_cli_prints_aggregates_and_only_selects(tmp_path, monkeypatch, capsys):
    ax = Artex().goal(10, 1, "Is the zebra crossing lit?").goal(40, 4, "Is /admin open?")
    ax.fact(50, 40, "blocked", "connection refused").goal(770, 77, "Who owns the kiosk?")
    slates = tmp_path / "d" / "inputs" / "slates"
    slates.mkdir(parents=True)
    for name in ("old-rendered.txt", "stray-rendered.txt", "old-notes.txt"):
        (slates / name).write_text("G1 | Is the zebra crossing lit? | Path: road.c:lamp | "
                                   "Acceptance: Quote the line. Negative: no line sets it.\n",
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
    assert man["candidates"] == {"open": 3, "weak_proof": 0, "inconclusive": 0}
    assert man["dispositions"] == {"answered": 0, "merged": 0, "not_a_goal": 0, "running": 0, "label": 0, "check": 0,
                                   "held": 1, "split": 0, "run": 2}
    assert (man["slate"]["ready"], man["slate"]["needs_rewrite"]) == (1, 1)
    assert man["not_ready_by_reason"] == {"no_acceptance": 1, "no_staged_file": 1}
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


# ------------------------------------------------------------------ the review list

END = " Quote the line. Negative: no line sets it."


def review_graph():
    """Twelve requests with one candidate file (1, 2 and 3 reasons, the most reasons on the lowest ids), one with two,
    one with none, and one goal waiting for a label."""
    ax = Artex()
    words = "alpha bravo carol delta eagle fargo golfo hotel india julia kilos limas".split()
    for i, w in enumerate(words):
        if i < 4:
            title = f"Who sets {w}, and who feeds {w}?"                       # no file, two asks, no acceptance
        elif i < 8:
            title = f"Who sets {w}?"                                          # no file, no acceptance
        else:
            title = f"Who sets {w}? Path: road.c:{w}"                         # no acceptance
        ax.goal(101 + i, 1, title).fact(501 + i, 101 + i, "incomplete", "read src/road.c")
    ax.goal(201, 1, "Who sets mikes?").fact(601, 201, "incomplete", "read src/road.c and src/side.c")
    ax.goal(202, 1, "Who sets novem?")
    ax.goal(10, 2, "Is the proof unlabelled? Path: hub/a.py:on_ev", "met").fact(52, 10, None, proves=True)
    return ax


def test_review_top_is_labels_then_one_file_requests_fewest_reasons_first(tmp_path):
    files, agg = rendered(review_graph(), policy(tmp_path))
    assert (agg["slate"]["needs_rewrite"], agg["dispositions"]["label"]) == (14, 1)
    top = rows(files, "review_top.jsonl")
    assert [(t["kind"], t["artex_goal"], len(t.get("reasons", []))) for t in top] == [
        ("label", 10, 0),
        ("rewrite", 109, 1), ("rewrite", 110, 1), ("rewrite", 111, 1), ("rewrite", 112, 1),
        ("rewrite", 105, 2), ("rewrite", 106, 2), ("rewrite", 107, 2), ("rewrite", 108, 2),
        ("rewrite", 101, 3)]
    assert top[0] == {
        "kind": "label", "artex_goal": 10, "artex_task": 2, "lane": "repo", "question": "Is the proof unlabelled?",
        "to": "next_slate.toml (the file --config names)",
        "paste": '[[verdict]]\ngoal = 10\nis = ""\nwhy = ""\n'}
    assert top[1] == {
        "kind": "rewrite", "artex_goal": 109, "artex_task": 1, "lane": "repo", "question": "Who sets india?",
        "candidate_file": "src/road.c", "reasons": ["no_acceptance"],
        "to": "<data-dir>/proposed/rewrites/<draft>.jsonl, <draft> being this folder's name",
        "paste": '{"original": 109, "question": "", "path": "src/road.c:", "acceptance": "", "proposed_by": ""}'}
    # pasted unfilled it decides nothing; filled in it is a verdict
    with pytest.raises(ArtexDistillError, match=r"\[\[verdict\]\] needs is"):
        policy(tmp_path, "\n" + top[0]["paste"])
    filled = top[0]["paste"].replace('is = ""', 'is = "answered"').replace('why = ""', 'why = "read"')
    assert policy(tmp_path, "\n" + filled).verdicts == {10: "answered"}


def test_review_top_counts_returned_reasons_and_lists_a_goal_once():
    def request(original, not_ready=(), returned=()):
        return {"artex_task": 1, "lane": "repo", "question": "q?", "candidate_files": [{"file": "a.c", "facts": [1]}],
                "not_ready": [{"code": c} for c in not_ready],
                "returned": [{"not_ready": [{"code": c} for c in r]} for r in returned],
                "write": {"line": {"original": original}}}
    top = S.review_top([], [request(1, returned=[["no_symbol", "too_long"], ["duplicate_question"]]),
                            request(2, ["no_symbol", "too_long"]), request(2, ["no_symbol"])])
    assert [(t["artex_goal"], t["reasons"]) for t in top] == [
        (2, ["no_symbol"]), (1, ["no_symbol", "too_long", "duplicate_question"])]


# ------------------------------------------------------------------ history

def _next_slate(tmp_path, monkeypatch, capsys, tb, *extra):
    def runner(argv, stdin, timeout_s):
        name = stdin.decode("utf-8").split("\n", 1)[0].removeprefix("-- extract: ")
        return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
    monkeypatch.setattr(cli, "subprocess_runner", runner)
    assert cli.main(["next-slate", "--data-dir", str(tmp_path / "d"), "--config", str(tmp_path / "next_slate.toml"),
                     *extra]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("answered, unanswered", [(False, 1), (True, 0)])
def test_history_counts_answered_labels_and_unanswered_worse_verdicts(tmp_path, monkeypatch, capsys, answered,
                                                                      unanswered):
    ax = (Artex().goal(10, 1, "Is the first proof labelled?", "met").fact(52, 10, None, proves=True)
          .goal(11, 1, "Does the second one wait?", "met").fact(53, 11, None, proves=True)
          .goal(12, 1, "Is the third one still open?"))                                   # a verdict, but no label
    policy(tmp_path, verdict(10, "answered") + verdict(12, "rerun"))
    builds = tmp_path / "builds.toml"
    builds.write_text('[images]\n"sha256:aaaaaaaaaaaa" = "one"\n"sha256:bbbbbbbbbbbb" = "two"\n' + (
        '[[response]]\nbuild = "two"\nmeasure = "llm_failed"\nkind = "all"\naction = "reverted"\nref = "r"\n'
        'why = "w"\nat = 2026-12-21T00:00:00Z\n' if answered else ""), encoding="utf-8")
    look = {"schema": scorecard.SCHEMA, "old": "sha256:aaaaaaaaaaaa", "new": "sha256:bbbbbbbbbbbb", "kind": "all",
            "filled": 1.0, "measures": {"llm_failed": {"verdict": "worse_with_new_build"}}}
    later = dict(look, measures={"tasks_dead": {"verdict": "worse_with_new_build"}})       # a second look: ignored
    (tmp_path / "d" / "scorecard").mkdir(parents=True)
    (tmp_path / "d" / "scorecard" / "verdicts.jsonl").write_text(
        json.dumps(look) + "\n" + json.dumps(later) + "\n", encoding="utf-8")
    man = _next_slate(tmp_path, monkeypatch, capsys, ax.tables(), "--builds", str(builds))
    history = (tmp_path / "d" / "next_slate" / "history.jsonl").read_text(encoding="utf-8")
    assert [json.loads(ln) for ln in history.splitlines()] == [
        {"draft": man["dir"], "ready": 0, "labels_open": 1, "labels_answered": 1, "rewrites_requested": 1,
         "eligible_one_file": 0, "lanes_with_manifest": 0, "proposed": 0, "accepted": 0, "rejected_by_readiness": 0,
         "unanswered_worse": unanswered}]
    # unchanged content writes no draft and no row
    assert _next_slate(tmp_path, monkeypatch, capsys, ax.tables(), "--builds", str(builds))["written"] is False
    assert (tmp_path / "d" / "next_slate" / "history.jsonl").read_text(encoding="utf-8") == history
