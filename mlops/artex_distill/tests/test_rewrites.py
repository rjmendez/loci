"""rewrites.py and what recall and the scorecard make of it: a narrow goal keeps its link to the goal it came from.

Proving mutations (each run on its own, each turned the named test red, each reverted):
  test_bad_lines_are_counted_and_the_rest_is_read      type check of original off; empty question kept; bad file raises.
  test_a_question_written_twice_links_to_neither       duplicates linked.
  test_a_goal_is_linked_by_its_key_or_its_question     key ignored; label not stripped; node > original dropped.
  test_recall_names_the_goal_a_rewrite_came_from        rewrite_of never set; rewrite_of on every goal.
  test_scorecard_says_what_became_of_the_rewrites       weak proof counted as proven; best result not kept.
"""
import json

from mlops.artex_distill import recall, rewrites as W, scorecard as S

from .test_recall import _node, by_node, tables as recall_tables

GOOD = {"original": 3, "question": "Which lane is read first?", "path": "lane.c:next",
        "acceptance": "Quote it. Negative: none."}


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
    assert rows == [W.Rewrite(4, "Who pays?", "", ""),
                    W.Rewrite(3, *(GOOD[k] for k in ("question", "path", "acceptance")))]
    assert bad == 6                                                       # five lines and one unreadable file
    assert W.load(tmp_path / "none") == ([], 0) and W.load(None) == ([], 0)


def test_a_question_written_twice_links_to_neither(tmp_path):
    write(tmp_path / "r", "a.jsonl", GOOD, {**GOOD, "original": 4}, {**GOOD, "question": "Who pays?"})
    rows, _ = W.load(tmp_path / "r")
    assert [(r.original, r.duplicate) for r in rows] == [(3, True), (4, True), (3, False)]
    assert W.Links(rows).of(9, GOOD["question"]) is None
    assert W.Links(rows).of(9, "Who pays?") == rows[2]


def test_a_goal_is_linked_by_its_key_or_its_question():
    r = W.Rewrite(3, GOOD["question"], GOOD["path"], GOOD["acceptance"])
    of = W.Links([r]).of
    assert of(9, f"G2 | [ck:{r.claim_key}] reworded by the planner") == r
    assert of(9, "G2: which lane is  read first? Path: other.c:x. Acceptance: y") == r
    assert of(9, "Which lane is read last?") is None and of(9, None) is None
    assert of(3, GOOD["question"]) is None and of(2, GOOD["question"]) is None    # the original itself, an older goal


def test_recall_names_the_goal_a_rewrite_came_from():
    tb = recall_tables()
    tb["recall_nodes"] += [_node(20, "goal", "open", title=GOOD["question"]), _node(21, "goal", "met", title="Who pays?")]
    links = W.Links([W.Rewrite(3, GOOD["question"], "", ""), W.Rewrite(1, "Who pays?", "", "")])
    recs = recall.compute(tb, links)
    assert {i: by_node(recs, "goal", i)["metadata"].get("rewrite_of") for i in (1, 3, 20, 21)} == {
        1: None, 3: None, 20: 3, 21: 1}
    plain = recall.compute(tb)
    assert [r for r in recs if r["metadata"]["node"] not in (20, 21)] == [
        r for r in plain if r["metadata"]["node"] not in (20, 21)]                  # nothing else changes


def test_scorecard_says_what_became_of_the_rewrites():
    def goal(i, state, title):
        return {"id": i, "kind": "goal", "state": state, "title": title}
    rows = [W.Rewrite(o, q, "", "") for o, q in ((1, "a?"), (1, "b?"), (2, "c?"), (2, "d?"), (3, "e?"), (3, "f?"))]
    tb = {"scorecard_nodes": [
        goal(10, "met", "a?"), goal(12, "met", "b?"), goal(11, "open", "b?"), goal(13, "met", "c?"),
        goal(14, "inconclusive", "d?"), goal(15, "open", "e?"), goal(16, "met", "unrelated?"),
        *({"id": i, "kind": "fact", "outcome": o} for i, o in ((20, "verified"), (21, "negative"), (22, "incomplete")))],
        "exploration_edges": [
            {"src_id": 20, "dst_id": 10, "rel": "proves"}, {"src_id": 21, "dst_id": 12, "rel": "proves"},
            {"src_id": 22, "dst_id": 13, "rel": "proves"}, {"src_id": 20, "dst_id": 13, "rel": "spawns"}]}
    assert S.rewritten(tb, rows) == {"rewrites": 6, "not_asked": 1, "not_met": 1, "inconclusive": 1, "weak_proof": 1,
                                     "proven": 2, "originals": 3, "originals_proven": 1}
    assert S.rewritten(tb, []) == {"rewrites": 0, "not_asked": 0, "not_met": 0, "inconclusive": 0, "weak_proof": 0,
                                   "proven": 0, "originals": 0, "originals_proven": 0}
