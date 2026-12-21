"""rewrites.py and what recall and the scorecard make of it: a narrow goal keeps its link to the goal it came from,
and only a rewrite next-slate would take links, only within its lane and at its place.

Proving mutations (each run on its own, each turned the named test red, each reverted):
  test_bad_lines_are_counted_and_the_rest_is_read      type check of original off; empty question kept; bad file raises.
  test_a_question_written_twice_links_to_neither       duplicates linked.
  test_a_goal_is_linked_by_its_key_or_its_question     key ignored; colon label not stripped; pipe label not stripped;
                                                       node > original dropped.
  test_only_a_rewrite_next_slate_would_take_links      problems() not applied in Links.
  test_a_rewrite_links_only_within_its_lane_and_file   lane check off; place check off; an unknown lane counts as
                                                       the same.
  test_contradicting_evidence_never_links              first place only; marker anywhere in the text; authored
                                                       anchor ignored; an ambiguous authored anchor taken as
                                                       none; the first of two label keys taken.
  test_a_rewrite_links_only_within_its_lane_and_file   an intent counted as an original.
  test_a_source_in_the_acceptance_is_acceptance_text   every "Source:" read as a place.
  test_only_a_rewrite_next_slate_would_take_links      staging manifest not given to problems().
  test_recall_names_the_goal_a_rewrite_came_from       rewrite_of never set; rewrite_of left out of the inconclusive
                                                       branch; rewrite_of on every goal.
  test_scorecard_says_what_became_of_the_rewrites      weak proof counted as proven; best result not kept; rewrites
                                                       of two originals counted as one; returned rewrites counted.
"""
import json

import pytest

from mlops.artex_distill import recall, rewrites as W, scorecard as S

from .test_recall import _node, by_node, tables as recall_tables

ACC = "Quote the assignment line. Negative: no line assigns it."
GOOD = {"original": 3, "question": "Which lane is read first?", "path": "lane.c:next", "acceptance": ACC}


def lane(node):
    """Every node of these fixtures is in one lane."""
    return "fw"


def rw(original, question, path="lane.c:next", acceptance=ACC, duplicate=False):
    return W.Rewrite(original, question, path, acceptance, duplicate)


def write(folder, name, *rows):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows),
                               encoding="utf-8")


def test_bad_lines_are_counted_and_the_rest_is_read(tmp_path):
    write(tmp_path / "r", "b.jsonl", GOOD, "{torn", {**GOOD, "original": "3"}, {**GOOD, "question": " "},
          {**GOOD, "path": 4}, [1])
    write(tmp_path / "r", "a.jsonl", {"original": 4, "question": "Who  pays?", "note": "x"}, GOOD)
    write(tmp_path / "r", "notes.txt", GOOD)
    (tmp_path / "r" / "c.jsonl").write_bytes(b"\xff\xfe\n")
    rows, bad = W.load(tmp_path / "r")
    assert rows == [W.Rewrite(4, "Who pays?", "", ""), rw(3, GOOD["question"])]
    assert bad == 6                                                       # five lines and one unreadable file
    assert W.load(tmp_path / "none") == ([], 0) and W.load(None) == ([], 0)


def test_a_question_written_twice_links_to_neither(tmp_path):
    write(tmp_path / "r", "a.jsonl", GOOD, {**GOOD, "original": 4}, {**GOOD, "question": "Who pays?"})
    rows, _ = W.load(tmp_path / "r")
    assert [(r.original, r.duplicate) for r in rows] == [(3, True), (4, True), (3, False)]
    assert W.Links(rows, lane).of(9, GOOD["question"]) is None
    assert W.Links(rows, lane).of(9, "Who pays?") == rows[2]


def test_a_goal_is_linked_by_its_key_or_its_question():
    r = rw(3, GOOD["question"])
    of = W.Links([r], lane).of
    assert of(9, f"G2 | [ck:{r.claim_key}] reworded by the planner") == r
    assert of(9, f"[ck:{r.claim_key}] G2: reworded by the planner") == r
    assert of(9, "G2: which lane is  read first? Path: lane.c:next. Acceptance: y") == r
    assert of(9, "G1 | Which lane is read first? | Path: lane.c:next | Acceptance: y") == r     # a slate line
    assert of(9, "Which lane is read last?") is None and of(9, None) is None
    assert of(3, GOOD["question"]) is None and of(2, GOOD["question"]) is None    # the original itself, an older goal


def test_only_a_rewrite_next_slate_would_take_links():
    taken, returned = rw(3, "Which lane is read first?"), rw(3, "Who pays?", path="")
    assert (W.problems(taken), [c for c, _ in W.problems(returned)]) == ([], ["no_staged_file"])
    links = W.Links([taken, returned], lane)
    assert (links.of(9, "Which lane is read first?"), links.of(9, "Who pays?")) == (taken, None)
    # the lane's staging manifest decides too: a rewrite of a file that is not staged is returned, never linked
    assert W.Links([taken], lane, {"fw": frozenset({"lane.c"})}).of(9, "Which lane is read first?") == taken
    assert W.Links([taken], lane, {"fw": frozenset({"outside.c"})}).of(9, "Which lane is read first?") is None


def test_a_rewrite_links_only_within_its_lane_and_file():
    r = rw(3, GOOD["question"])
    lanes = {3: "fw", 9: "fw", 10: "web"}
    of = W.Links([r], lanes.get).of
    assert of(9, GOOD["question"]) == r and of(9, GOOD["question"] + " Path: lane.c:next.") == r
    assert of(10, GOOD["question"]) is None                                    # another lane
    assert of(9, GOOD["question"] + " Path: road.c:next") is None              # another file
    assert of(9, GOOD["question"] + " Path: lane.c:other") is None             # another place in it
    assert of(9, GOOD["question"] + " Source: road.c:next") is None
    assert of(11, GOOD["question"]) is None                                    # lane of the goal not known
    assert W.Links([r], {9: "fw"}.get).of(9, GOOD["question"]) is None          # nor of the original
    nodes = [{"id": 3, "exploration_id": 70, "kind": "intent"}, {"id": 9, "exploration_id": 70, "kind": "goal"}]
    lanes = W.lanes_by_node(nodes, [{"id": 7, "exploration_id": 70}], {})
    assert (lanes, W.Links([r], lanes.get).of(9, GOOD["question"])) == ({9: "task-7"}, None)   # 3 is no goal
    nodes[0]["kind"] = "goal"
    assert W.Links([r], W.lanes_by_node(nodes, [{"id": 7, "exploration_id": 70}], {}).get).of(9, GOOD["question"]) == r


@pytest.mark.parametrize("text", [
    GOOD["question"] + " Source: lane.c:next. Path: other.c:foo.",
    GOOD["question"] + " Path: lane.c:next. Source: other.c:foo.",
    "Who drives another circuit? Acceptance: Compare [ck:{ck}] with it.",
])
def test_contradicting_evidence_never_links(text):
    r = rw(3, GOOD["question"])
    of = W.Links([r], lane).of
    assert of(9, text.format(ck=r.claim_key)) is None
    assert of(9, GOOD["question"] + " Source: lane.c:next. Path: lane.c:next.") == r      # one place, said twice
    assert of(9, f"[ck:{r.claim_key}] G1 | [ck:12345678] reworded") is None                # two keys at the label
    assert of(9, f"[ck:{r.claim_key}] G1 | [ck:{r.claim_key}] reworded") == r
    # an authored anchor, as next-slate resolves it for all three consumers
    for authored, linked in (("other.c:foo", None), (W.AMBIGUOUS, None), ("lane.c:next", r), ("", r)):
        assert W.Links([r], lane, authored=lambda ln, text: authored).of(9, GOOD["question"]) == linked


def test_a_source_in_the_acceptance_is_acceptance_text():
    """next-slate renders a rewrite whose acceptance mentions "Source:"; its own slate line must still link."""
    r = rw(3, GOOD["question"], acceptance="Quote the line. Source: recorded output. Negative: no line sets it.")
    assert W.problems(r) == []
    line = f"G1 | [ck:{r.claim_key}] {r.question} | Path: {r.path} | Acceptance: {r.acceptance}"
    assert W.stated_place(line) == "lane.c:next"
    assert W.Links([r], lane).of(9, line) == r


def test_recall_names_the_goal_a_rewrite_came_from():
    tb = recall_tables()
    tb["recall_nodes"] += [_node(20, "goal", "open", title=GOOD["question"]), _node(21, "goal", "met", title="Who pays?"),
                           _node(22, "goal", "inconclusive", title="Who reads it?", ending_reason="data_absent")]
    links = W.Links([rw(3, GOOD["question"]), rw(1, "Who pays?"), rw(2, "Who reads it?")], lane)
    recs = recall.compute(tb, links)
    assert {i: by_node(recs, "goal", i)["metadata"].get("rewrite_of") for i in (1, 3, 20, 21, 22)} == {
        1: None, 3: None, 20: 3, 21: 1, 22: 2}
    plain = recall.compute(tb)
    assert [r for r in recs if r["metadata"]["node"] not in (20, 21, 22)] == [
        r for r in plain if r["metadata"]["node"] not in (20, 21, 22)]            # nothing else changes


def test_scorecard_says_what_became_of_the_rewrites():
    def goal(i, state, title):
        return {"id": i, "kind": "goal", "state": state, "title": title}
    rows = [rw(o, q) for o, q in ((1, "a?"), (1, "b?"), (2, "c?"), (2, "d?"), (3, "e?"), (3, "f?"))]
    # returned: no file; the same question written for two originals (two rewrites, both returned)
    rows += [rw(4, "g?", path=""), rw(5, "h?", duplicate=True), rw(6, "h?", duplicate=True)]
    tb = {"scorecard_nodes": [
        goal(10, "met", "a?"), goal(12, "met", "b?"), goal(11, "open", "b?"), goal(13, "met", "c?"),
        goal(14, "inconclusive", "d?"), goal(15, "open", "e?"), goal(16, "met", "unrelated?"), goal(17, "met", "g?"),
        goal(18, "met", "h?"),
        *({"id": i, "kind": "fact", "outcome": o} for i, o in ((20, "verified"), (21, "negative"), (22, "incomplete")))],
        "exploration_edges": [
            {"src_id": 20, "dst_id": 10, "rel": "proves"}, {"src_id": 21, "dst_id": 12, "rel": "proves"},
            {"src_id": 22, "dst_id": 13, "rel": "proves"}, {"src_id": 20, "dst_id": 13, "rel": "spawns"},
            {"src_id": 20, "dst_id": 17, "rel": "proves"}, {"src_id": 21, "dst_id": 18, "rel": "proves"}]}
    assert S.rewritten(tb, rows, lane) == {"rewrites": 9, "returned": 3, "not_asked": 1, "not_met": 1, "inconclusive": 1,
                                     "weak_proof": 1, "proven": 2, "originals": 6, "originals_proven": 1}
    assert S.rewritten(tb, rows, lane, {"fw": frozenset({"other.c"})})["returned"] == 9      # nothing staged
    assert S.rewritten(tb, rows[:1], {10: "fw"}.get)["returned"] == 1        # original 1 is not a known node
    assert S.rewritten(tb, [], lane) == {"rewrites": 0, "returned": 0, "not_asked": 0, "not_met": 0, "inconclusive": 0,
                                   "weak_proof": 0, "proven": 0, "originals": 0, "originals_proven": 0}
