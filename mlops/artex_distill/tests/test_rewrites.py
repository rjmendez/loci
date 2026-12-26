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

Proposals (same rules):
  test_an_accepted_proposal_is_read_back_an_unaccepted_one_never   next-slate reads proposed/ too; accepted_by not
                                                       written; a line already accepted written again.
  test_without_a_manifest_nothing_is_copied            no_staging_manifest dropped.
  test_only_the_passing_lines_are_copied               refused lines copied too; staging not given to the checks.
  test_proposed_by_and_by_are_required                 no proposed_by check; empty --by taken.
  test_the_other_refusals                              request lookup off; duplicates against accepted rewrites off;
                                                       no cap of ten; draft name not checked.
"""
import json

import pytest

from mlops.artex_distill import cli, recall, rewrites as W, scorecard as S
from mlops.artex_distill.extract_artex import RunResult

from .test_next_slate import BROAD, Artex, policy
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


# ------------------------------------------------------------------ proposals

NEG = "Quote the line. Negative: no line sets it."
PROPOSAL = {"original": 10, "question": "Who sets the lamp?", "path": "road.c:lamp", "acceptance": NEG,
            "proposed_by": "pm-session"}


class Data:
    """A data dir with one next-slate draft: goal 10 (lane repo) is a rewrite request. ``runner`` records."""

    def __init__(self, tmp_path, monkeypatch, capsys, staged=("road.c", "src/road.c")):
        self.root, self.capsys, self.sent = tmp_path / "d", capsys, []
        tb = Artex().goal(10, 1, BROAD).fact(50, 10, "incomplete", "read src/road.c").tables()

        def runner(argv, stdin, timeout_s):
            name = stdin.decode("utf-8").split("\n", 1)[0].removeprefix("-- extract: ")
            self.sent.append(name)
            return RunResult(0, "".join(json.dumps(r) + "\n" for r in tb[name]).encode("utf-8"), b"")
        monkeypatch.setattr(cli, "subprocess_runner", runner)
        policy(tmp_path)
        self.slate_args = ["next-slate", "--data-dir", str(self.root), "--config", str(tmp_path / "next_slate.toml")]
        if staged:
            (self.root / "inputs" / "staging").mkdir(parents=True)
            (self.root / "inputs" / "staging" / "repo.jsonl").write_text("".join(json.dumps(
                {"path": p, "sha256": "0" * 64, "size": 1, "source": "x"}) + "\n" for p in staged), encoding="utf-8")
        self.draft = self.next_slate()["dir"]
        self.accepted = self.root / "inputs" / "rewrites" / f"{self.draft}.jsonl"

    def cli(self, *argv):
        code = cli.main(list(argv))
        out, err = self.capsys.readouterr()
        return code, json.loads(out) if out else err

    def next_slate(self):
        code, out = self.cli(*self.slate_args)
        assert code == 0, out
        return out

    def propose(self, *lines):
        (self.root / "proposed").mkdir(exist_ok=True)
        write(self.root / "proposed" / "rewrites", f"{self.draft}.jsonl", *lines)

    def check(self):
        return self.cli(*self.slate_args, "--check-proposed", self.draft)

    def accept(self, *numbers, by="owner"):
        return self.cli("rewrites", "accept", self.draft, "--data-dir", str(self.root), "--lines",
                        *map(str, numbers), *(["--by", by] if by is not None else []))

    def history(self):
        path = self.root / "next_slate" / "history.jsonl"
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]


def problems_of(out):
    return [(x["line"], x["problems"]) for x in out["lines"]]


def test_an_accepted_proposal_is_read_back_an_unaccepted_one_never(tmp_path, monkeypatch, capsys):
    d = Data(tmp_path, monkeypatch, capsys)
    first = {"draft": d.draft, "ready": 0, "labels_open": 0, "labels_answered": 0, "rewrites_requested": 1,
             "eligible_one_file": 1, "lanes_with_manifest": 1, "proposed": 0, "accepted": 0,
             "rejected_by_readiness": 0, "unanswered_worse": 0}
    assert d.history() == [first]
    d.propose({**PROPOSAL, "note": "from the fact"})
    extracts = len(d.sent)
    assert d.check() == (0, {"schema": "artex-rewrite-check/v1", "draft": d.draft, "proposed": 1, "passed": 1,
                             "failed": 0, "lines": [{"line": 1, "original": 10, "lane": "repo", "problems": []}],
                             "history_appended": True})
    assert len(d.sent) == extracts and not d.accepted.exists()
    # not accepted: it is in no graph and no slate
    out = d.next_slate()
    assert (out["written"], out["rewrites"]["read"], out["dispositions"]["split"], out["slate"]["ready"]) == (
        False, 0, 0, 0)

    extracts = len(d.sent)
    assert d.accept(1) == (0, {"schema": "artex-rewrite-accept/v1", "draft": d.draft, "accepted": 1, "refused": 0,
                               "lines": [{"line": 1, "accepted": True, "problems": []}], "history_appended": True})
    assert len(d.sent) == extracts
    text = d.accepted.read_text(encoding="utf-8")
    assert [json.loads(ln) for ln in text.splitlines()] == [{**PROPOSAL, "note": "from the fact", "accepted_by": "owner"}]
    assert d.history() == [first, {**first, "proposed": 1}, {**first, "proposed": 1, "accepted": 1}]
    code, again = d.accept(1)
    assert (code, again["accepted"], again["history_appended"], d.accepted.read_text(encoding="utf-8")) == (
        0, 1, False, text)

    out = d.next_slate()
    assert (out["written"], out["rewrites"]["read"], out["dispositions"]["split"], out["slate"]["ready"]) == (
        True, 1, 1, 1)
    new = d.root / "next_slate" / out["dir"]
    assert f"] Who sets the lamp? | Path: road.c:lamp | Acceptance: {NEG}" in (new / "slate_repo.txt").read_text(
        encoding="utf-8")
    assert [json.loads(ln)["rewrite_of"] for ln in (new / "goals.jsonl").read_text(encoding="utf-8").splitlines()] == [10]


def test_without_a_manifest_nothing_is_copied(tmp_path, monkeypatch, capsys):
    d = Data(tmp_path, monkeypatch, capsys, staged=())
    d.propose(PROPOSAL)
    code, out = d.check()
    assert (code, out["passed"], problems_of(out)) == (1, 0, [(1, ["no_staging_manifest"])])
    code, out = d.accept(1)
    assert (code, out["accepted"], problems_of(out)) == (1, 0, [(1, ["no_staging_manifest"])])
    assert not d.accepted.exists()
    assert d.history()[-1] == {
        "draft": d.draft, "ready": 0, "labels_open": 0, "labels_answered": 0, "rewrites_requested": 1,
        "eligible_one_file": 1, "lanes_with_manifest": 0, "proposed": 1, "accepted": 0, "rejected_by_readiness": 1,
        "unanswered_worse": 0}


def test_only_the_passing_lines_are_copied(tmp_path, monkeypatch, capsys):
    d = Data(tmp_path, monkeypatch, capsys)
    good = {**PROPOSAL, "accepted_by": "the proposer itself"}
    d.propose({**PROPOSAL, "question": "Who feeds the lamp?", "path": "power.c:feed"}, good,
              {**PROPOSAL, "question": "Who dims the lamp?", "acceptance": ""})
    code, out = d.check()
    assert (code, out["passed"], out["failed"]) == (1, 1, 2)
    assert problems_of(out) == [(1, ["file_not_staged"]), (2, []), (3, ["no_acceptance"])]
    code, out = d.accept(3, 2, 1, 2)
    assert (code, out["accepted"], out["refused"]) == (1, 1, 2)
    assert [(x["line"], x["accepted"]) for x in out["lines"]] == [(3, False), (2, True), (1, False)]
    assert [json.loads(ln) for ln in d.accepted.read_text(encoding="utf-8").splitlines()] == [
        {**PROPOSAL, "accepted_by": "owner"}]
    assert (d.history()[-1]["proposed"], d.history()[-1]["accepted"], d.history()[-1]["rejected_by_readiness"]) == (
        3, 1, 2)


def test_proposed_by_and_by_are_required(tmp_path, monkeypatch, capsys):
    d = Data(tmp_path, monkeypatch, capsys)
    unsigned = {k: v for k, v in PROPOSAL.items() if k != "proposed_by"}
    d.propose({**unsigned, "question": "Who reads the lamp?"}, {**unsigned, "question": "Who cuts the lamp?",
                                                                "proposed_by": "  "}, PROPOSAL)
    code, out = d.check()
    assert (code, problems_of(out)) == (1, [(1, ["no_proposed_by"]), (2, ["no_proposed_by"]), (3, [])])
    for by in (None, "  "):
        assert d.accept(3, by=by) == (2, "artex_distill: rewrites accept: --by NAME says who accepted\n")
    assert not d.accepted.exists()
    code, out = d.accept(1, 2, 3)
    assert (code, out["accepted"], out["refused"]) == (1, 1, 2)
    assert [json.loads(ln)["question"] for ln in d.accepted.read_text(encoding="utf-8").splitlines()] == [
        "Who sets the lamp?"]


def test_the_other_refusals(tmp_path, monkeypatch, capsys):
    d = Data(tmp_path, monkeypatch, capsys)
    assert d.check() == (2, f"artex_distill: no proposals: {d.draft}.jsonl is missing or empty\n")
    assert d.accept(1) == (2, f"artex_distill: rewrites accept: draft {d.draft} has no proposals\n")
    write(d.root / "inputs" / "rewrites", "by-hand.jsonl", {**PROPOSAL, "question": "Who owns the lamp?"})
    d.propose("{torn", {**PROPOSAL, "original": 999, "question": "Who lost the lamp?"},
              {**PROPOSAL, "question": "Who pays the lamp?"}, {**PROPOSAL, "question": "Who pays the lamp?", "path": "road.c:pay"},
              "", PROPOSAL)
    code, out = d.check()
    assert problems_of(out) == [
        (1, ["bad_line"]), (2, ["not_requested"]), (3, ["duplicate_question"]), (4, ["duplicate_question"]), (6, [])]
    code, out = d.accept(5, 6)
    assert (code, problems_of(out)) == (1, [(5, ["no_such_line"]), (6, [])])

    # a question already asked by hand may not be asked again elsewhere; the very same line is no second question
    d.propose({**PROPOSAL, "question": "Who owns the lamp?", "path": "road.c:owner"})
    assert problems_of(d.check()[1]) == [(1, ["duplicate_question"])]
    d.propose({**PROPOSAL, "question": "Who owns the lamp?"})
    assert problems_of(d.check()[1]) == [(1, [])]

    ten = [{**PROPOSAL, "question": f"Who sets lamp_{i}?"} for i in range(10)]
    d.propose(*ten)
    assert d.check()[1]["passed"] == 10
    d.propose(*ten, PROPOSAL)
    assert d.check() == (2, f"artex_distill: proposals {d.draft}.jsonl: 11 lines, at most 10\n")
    d.propose(PROPOSAL)
    refused = "artex_distill: no such next-slate draft: give the folder name under <data-dir>/next_slate\n"
    for name in ("20260101_00000000", f"../next_slate/{d.draft}"):
        assert d.cli(*d.slate_args, "--check-proposed", name) == (2, refused)
    assert d.cli(*d.slate_args, "--check-proposed", d.draft, "--stage-manifest", "repo=x") == (
        2, "artex_distill: --check-proposed reads <data-dir>/inputs only: leave out --stage-manifest and --rewrites\n")
