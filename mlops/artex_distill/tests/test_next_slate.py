"""next_slate.py: open and weakly proven goals -> a reviewable slate, on small synthetic extracts.

Proving mutations (each run, each turned the named test red, each reverted):
  * decide: not-met goals of a running task are candidates             -> test_candidates_are_quiet_open_goals_and_weak_ones
  * decide: weak goals are not candidates                              -> test_candidates_are_quiet_open_goals_and_weak_ones
  * decide: not_a_goal ignored                                         -> test_repo_present_is_not_a_goal
  * decide: later = any same goal; answered: weak counts               -> test_only_a_later_proven_goal_answers
  * relation: drop the file, lane or qualifier check                   -> test_uncertain_pairs_are_listed_and_kept
  * relation: similar wording or shared names return "same"            -> test_uncertain_pairs_are_listed_and_kept
  * relation: goals of one task compared by wording                    -> test_unrelated_and_same_task_goals_are_not_paired
  * relation: a person's verdict ignored                               -> test_a_persons_verdict_settles_a_pair
  * reason: blocked always decides; provenance ignored                 -> test_reason_classes
  * decide: blocker does not hold; change, its lanes or class ignored  -> test_blocked_goal_is_held_until_a_change
  * decide: no failure cap                                             -> test_repeat_failures_are_capped_until_a_change
  * load_policy: a task in two lanes accepted                          -> test_bad_config_is_an_error
  * split_goal: do not stop at Acceptance                              -> test_slate_line_format_and_claim_key
  * from_source: drop the file check; accept any remaining text        -> test_missing_anchor_is_marked_not_invented
  * source_index: last line wins; render: no NEEDS mark                -> test_missing_anchor_is_marked_not_invented
  * known_facts: unverified let in; no limit; pre-close true           -> test_known_facts_are_recorded_ones_only
  * clean: no redaction; no cut; control characters kept               -> test_artex_text_is_redacted_flattened_and_bounded
  * _self_check: never raises                                          -> test_self_check_refuses_a_line_the_gate_reads_differently
  * publish: always write                                              -> test_unchanged_content_writes_nothing
"""
import json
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
title = "Repo goals"
target = "[targetless] audit of the fixture"
repo = "fixture-fw"
commit = "65e11051"
[[lane]]
name = "web"
tasks = [4]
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
    return S.load_policy(p)


def decided(ax, pol):
    """({goal id: Item}, [(a, b, why)])"""
    items, pairs = S.decide(S.read_graph(ax.tables(), pol), pol)
    return {it.goal.id: it for it in items}, [(p["a"], p["b"], p["why"]) for p in pairs]


def rendered(ax, pol, sources=()):
    graph = S.read_graph(ax.tables(), pol)
    return S.render(*S.decide(graph, pol), graph, pol, S.source_index(sources))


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
    assert {it.disposition for it in got.values()} == {"run"}


def test_repo_present_is_not_a_goal(tmp_path):
    ax = Artex().goal(10, 1, "G0: Is the repo present in the sandbox?").goal(11, 1, "Is the repo map present?")
    got, _ = decided(ax, policy(tmp_path))
    assert {i: it.disposition for i, it in got.items()} == {10: "not_a_goal", 11: "run"}


# ------------------------------------------------------------------ the same question asked again

def test_only_a_later_proven_goal_answers(tmp_path):
    ax = (Artex().goal(10, 1, "F1: Is the ring full when both pointers match? (Cite the RTL lines.)")
          .goal(11, 1, "Does the clock tick at 48 kHz?")
          .proven(12, 1, "Which slot holds the marker?")
          .proven(20, 2, "[ck:0011aabb] is the ring  full when both pointers match? Path: core/ring.c:full. Acceptance: x")
          .goal(21, 2, "Does the clock tick at 48 kHz?", "met").fact(31, 21, "incomplete", proves=True)
          .goal(22, 2, "Which slot holds the marker?"))
    got, pairs = decided(ax, policy(tmp_path))
    assert {i: (it.disposition, it.by) for i, it in got.items()} == {
        10: ("answered", 20),
        11: ("merged", 21),               # the later one is weak: it is the candidate, with both attempts
        21: ("held", None),
        22: ("run", None)}                # proven earlier, asked again later: kept, and listed for a person
    assert got[21].attempts == [11, 21]
    assert pairs == [(22, 12, "answered_earlier")]


@pytest.mark.parametrize("a, b, task_b, why", [
    ("What edge launches data? Path: rtl/tx.v:EDGE", "What edge launches data? Path: rtl/rx.v:EDGE", 2,
     "same_question_other_file"),
    ("What edge launches data? Check array B.", "What edge launches data? Check array C.", 2,
     "same_question_other_qualifier"),
    ("What edge launches data?", "What edge launches data?", 4, "same_question_other_target"),
    ("Which edge launches the serial data word?", "Which edge launches the serial frame word?", 2, "similar_wording"),
    ("List what 0x240a58 and FUN_1c063c do", "Emulate FUN_1c063c up to entry 0x240a58, then stop and report", 2,
     "shared_identifiers"),
])
def test_uncertain_pairs_are_listed_and_kept(tmp_path, a, b, task_b, why):
    got, pairs = decided(Artex().goal(10, 1, a).proven(20, task_b, b), policy(tmp_path))
    assert (got[10].disposition, pairs) == ("run", [(10, 20, why)])


@pytest.mark.parametrize("a, b", [
    ("What edge launches data? Source: rtl/.", "What edge launches data? Path: rtl/rx.v:EDGE"),
    ("What edge launches data?", "What edge launches data? Path: rtl/rx.v:EDGE"),
    ("What edge launches data? Check array B.", "What edge launches data? check array B"),
])
def test_certain_pairs_drop_the_earlier_goal(tmp_path, a, b):
    got, pairs = decided(Artex().goal(10, 1, a).proven(20, 2, b), policy(tmp_path))
    assert (got[10].disposition, got[10].by, pairs) == ("answered", 20, [])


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
    with pytest.raises(ArtexDistillError, match=r"\[\[pair\]\] names 1 unknown goal node\(s\): \[99\]"):
        decided(ax, policy(tmp_path, '\n[[pair]]\na = 10\nb = 99\nsame = true\nwhy = "x"\n'))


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
    got, _ = decided(ax, policy(tmp_path))
    assert {i: it.cls for i, it in got.items()} == {
        10: "ran_out_of_time",
        11: "evidence_refused",                    # one blocked fact does not outvote an equal number of answers
        12: "ran_out_of_time",                     # an answer was tied to a recording: not refused
        13: "target_unreachable",
        14: "ran_out_of_time",                     # blocked, by nothing the config names
        20: "emulator_unsupported_operation",      # closed on a fact that says it did not get there
        21: "unknown"}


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
    assert got[20].held_for == "a reworded question or a recorded change: failed in 2 tasks"
    # a change between the two attempts: only the second one still counts
    got, _ = decided(ax, policy(tmp_path, CHANGE.format("any", "repo", "1970-01-01T01:40:00Z")))
    assert (got[20].disposition, got[20].failures) == ("run", 1)


@pytest.mark.parametrize("extra, match", [
    (CHANGE.format("nonsense", "web", "1970-01-01T00:00:00Z"), "names an unknown class or lane"),
    (CHANGE.format("any", "nowhere", "1970-01-01T00:00:00Z"), "names an unknown class or lane"),
    (CHANGE.format("any", "web", "1970-01-01T00:00:00"), "needs `at` with a UTC offset"),
    ('\n[[lane]]\nname = "b"\ntasks = [4]\n', "a lane or a task is listed twice"),
    ('\n[[blocker]]\nclass = "x"\npattern = "("\nneeds = "y"\n', "bad or missing value"),
])
def test_bad_config_is_an_error(tmp_path, extra, match):
    assert policy(tmp_path).lane_of == {1: "repo", 2: "repo", 3: "repo", 4: "web"}
    with pytest.raises(ArtexDistillError, match=match):
        policy(tmp_path, extra)


def test_shipped_config_loads():
    pol = S.load_policy(S.CONFIG_DIR / "next_slate.toml")
    assert pol.max_failures == 2
    assert [b[0] for b in pol.blockers] == ["target_unreachable", "emulator_unsupported_operation", "tool_blocked",
                                            "input_missing"]


# ------------------------------------------------------------------ the slate

def test_slate_line_format_and_claim_key(tmp_path):
    # question and claim key as in SLATE_TEMPLATE_v1's rendered T-FW-D G1
    ax = Artex().goal(10, 1, "G7: What establishes the PL TX ring record layout and the per-word byte stride? "
                             "Path: core/ring.h:rec. Acceptance: quote Source: and stride (core/ring.h:1-2).")
    files, agg = rendered(ax, policy(tmp_path))
    text = files["slate_repo.txt"].decode("utf-8")
    assert text.startswith("TITLE: Repo goals\n[targetless] audit of the fixture\nSUBSYSTEM: repo\nRULES for every goal:\n- ")
    assert goal_lines(files) == [
        "G1 | [ck:2f342816] What establishes the PL TX ring record layout and the per-word byte stride? | "
        "Path: core/ring.h:rec | Acceptance: quote Source: and stride (core/ring.h:1-2)."]
    assert "NEEDS" not in text
    assert (agg["slate"]["ready"], agg["slate"]["needs_anchor"]) == (1, 0)


def test_missing_anchor_is_marked_not_invented(tmp_path):
    slate = tmp_path / "old-rendered.txt"
    slate.write_text("TITLE: x\n"
                     "G1 | [ck:00000000] Is the gap 76500 long? | Path: flow/img.py:GAP | Acceptance: Quote GAP.\n"
                     "V2 | [ck:00000001] What does a.tar hold? | Path: a.tar:list | Acceptance: Tools only. Quote 'tar -tvf' (a.tar:image).\n"
                     "G3 | [ck:00000002] Is bit 1 set? | Path: a.c:one | Acceptance: Quote it.\n"
                     "G4 | [ck:00000003] Is bit 1 set? | Path: b.c:two | Acceptance: Quote it.\n"
                     "G5 | [ck:00000004] Is the pad 0xFF? | Path: flow/img.py:PAD | Acceptance: Quote PAD.\n", encoding="utf-8")
    ax = (Artex().goal(10, 1, "Is the gap 76500 long?")
          .goal(11, 1, "What does a.tar hold? Quote 'tar -tvf'.")
          .goal(12, 1, "Is bit 1 set?")
          .goal(13, 1, "Which unit is used? Path: hub/frames.py. Acceptance: quote the units."))
    ax.goal(20, 2, "Is the pad 0xFF? Path: other/img.py. Acceptance: quote it.")
    ax.goal(21, 2, "What does a.tar hold? Only count the links.")
    files, agg = rendered(ax, policy(tmp_path), [slate])
    ck = {q: S.claim_key(q) for q in ("Is the gap 76500 long?", "What does a.tar hold?", "Is bit 1 set?", "Is the pad 0xFF?",
                                      "Which unit is used?", "What does a.tar hold? Only count the links.")}
    assert files["slate_repo.txt"].decode("utf-8").split("\n\n", 1)[1].splitlines() == [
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
        "Path:  | Acceptance: "]
    assert [r["anchor_from"] for r in rows(files, "goals.jsonl")] == ["source_slate", "source_slate", "", "", "", ""]
    assert {k: agg["slate"][k] for k in ("ready", "needs_anchor", "needs_acceptance")} == {
        "ready": 2, "needs_anchor": 4, "needs_acceptance": 2}
    # the gate leaves an unanchored goal live and never matches it
    p = tmp_path / "out.txt"
    p.write_bytes(files["slate_repo.txt"])
    assert [g["malformed"] for g in S.load_gate().parse_slate(p)] == [False, False, True, True, True, True]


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
    ax = (Artex().goal(10, 1, q).fact(50, 10, "blocked", "older try stopped").fact(51, 10, "verified", "clock is 48k", detail="a.c:4")
          .fact(52, 10, "verified", "guessed", recorded=False)
          .goal(20, 2, q).fact(53, 20, "incomplete", "half read").fact(54, 20, None, "seen, no outcome"))
    ax.goal(11, 1, "Unrelated?").fact(55, 11, "verified", "other goal's fact")
    ax.nodes[-1]["provenance"] = "unverified"
    files, agg = rendered(ax, policy(tmp_path, CHANGE.format("any", "repo", "2030-01-01T00:00:00Z")))
    known = rows(files, "known_repo.jsonl")
    assert [(k["gid"], k["finding_id"], k["prior_answer"]) for k in known] == [
        ("G2", "artex-t1-fact-51", "[verified] clock is 48k | a.c:4"),
        ("G2", "artex-t2-fact-54", "[no outcome] seen, no outcome |"),
        ("G2", "artex-t2-fact-53", "[incomplete] half read |")]           # capped at 3: the blocked one is left out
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
    c = S.publish(out, {"x.txt": b"two"}, {"n": 1}, day2)
    assert c["written"] is True and c["dir"].startswith("20261222_")
    assert sorted(p.name for p in out.iterdir()) == sorted([a["dir"], c["dir"]])


def test_cli_prints_aggregates_and_only_selects(tmp_path, monkeypatch, capsys):
    ax = Artex().goal(10, 1, "Is the zebra crossing lit?").goal(40, 4, "Is /admin open?")
    ax.fact(50, 40, "blocked", "connection refused")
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
    assert man["candidates"] == {"open": 2, "weak_proof": 0}
    assert man["dispositions"] == {"answered": 0, "merged": 0, "not_a_goal": 0, "held": 1, "run": 1}
    assert (man["run_by_reason"], man["held_by_reason"]) == ({"unknown": 1}, {"target_unreachable": 1})
    assert [s.split("\n", 1)[0] for s, _ in sent] == ["-- extract: recall_tasks", "-- extract: recall_nodes",
                                                     "-- extract: exploration_edges"]
    assert {t for _, t in sent} == {7.0} and loci == []
    d = tmp_path / "d" / "next_slate" / man["dir"]
    assert "zebra" in (d / "slate_repo.txt").read_text(encoding="utf-8")
    assert [r["artex_goal"] for r in rows({"h": (d / "held.jsonl").read_bytes()}, "h")] == [40]
    assert cli.main(args) == 0
    assert json.loads(capsys.readouterr().out)["written"] is False
    assert cli.main([*args[:3], "--config", str(tmp_path / "none.toml")]) == 2
    assert capsys.readouterr().err == "artex_distill: config none.toml: cannot read (No such file or directory)\n"
