"""ingest.py: join, evidence, verification and eligibility on synthetic fixtures (marker ZQX).

Proving mutations (each run, each turned the named test red, each reverted):
  * _candidates: drop the anchor comparison in prose_ok              -> test_ambiguous_join_no_stamp
  * join_goals: drop the reverse ``hits[c[0]] == 1`` check           -> test_ambiguous_join_no_stamp
  * compute: join every slate against all registries' rows combined  -> test_ambiguous_across_registries_scoped
  * Evidence: treat an over-linked fact as goal-level                -> test_shared_intent_never_makes_sibling_eligible
  * _image_check: accept the address token alone                     -> test_fw_e_not_reproduced_recall_only
  * _slate: skip the span check (span_fail = [])                     -> test_span_mutation_flips_eligibility
  * _slate: drop the anchor_unverified condition                     -> test_registry_flag_not_trusted
  * _candidates: compare the unstripped ``Path:`` token              -> test_task15_goal_text_without_gid_prefix_joins
  * map_mismatches: always return []                                 -> test_slate_task_map_matches_ingest_map
  * compute: subsystem = anchor.split("/", 1)[0]                     -> test_subsystem_needs_a_directory
  * anchors.subsystem_of: return the whole name when it has no "/"   -> test_subsystem_needs_a_directory
  * load_goal_map: ``if False and`` on the node-mapped-twice rule     -> test_goal_map_rejects_a_node_mapped_twice
  * load_goal_map: ``if False and`` on the gid-from-two-nodes rule    -> test_goal_map_rejects_a_gid_from_two_nodes
  * join_goals: ``cands[node] = (c, via)`` (claimed rows not removed) -> test_unmapped_goal_cannot_join_a_claimed_row
  * join_goals: ``elif False:`` / validate_goal_map: ``if False and`` on the exploration check
                                                                      -> test_goal_map_node_must_belong_to_the_task_exploration
  * validate_goal_map: ``gids[gid] > 1`` for ``!= 1``                 -> test_goal_map_gid_must_match_exactly_one_row
  * _image_check: no token de-duplication                             -> test_image_check_needs_two_distinct_tokens
"""
import hashlib

import pytest

from mlops.artex_distill import ingest
from mlops.artex_distill.config import CONFIG_DIR
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.export import tree_digest
from mlops.artex_distill.ingest import SlateEntry
from mlops.artex_distill.loci_write import store_args

from . import _ingest_fx as X


def test_baseline_records_are_exact(tmp_path):
    recs = X.build(tmp_path).compute()
    assert [(r["artex_goal"], r["claim_key"], r["join"], r["verdict_kind"], r["pre_close_eligible"],
             r["ineligible_reasons"], r["fact_ids"]) for r in recs] == [
        (1501, "a1b2c3d4", "unique", "stamped", True, [], [1701]),
        (1502, "b2c3d4e5", "unique", "stamped", True, [], [1702]),
        (1503, "c3d4e5f6", "unique", "stamped", False, ["anchor_unverified"], [1703])]
    r = recs[0]
    assert r["claim"] == X.QD1 and r["anchor"] == X.A1 and r["subsystem"] == "zynq"
    assert r["commit"] == X.COMMIT and r["repo"] == "fixture-fw" and r["artex_exploration"] == 150
    assert r["verdict"] == f"{X.M} the clock divides 48000 by div"
    assert r["span_shas"] == X.d_rows()[0]["span_shas"] and r["span_fail"] == []
    assert len(r["ingest_key"]) == 64 and r["ingest_key"] == ingest.ingest_key(r)


def test_ambiguous_join_no_stamp(tmp_path):
    sc = X.build(tmp_path)
    sc.regs["T-FW-D"].append(X.reg_row("G4", "e5e5e5e5", X.A1, X.QD1 + " ?", X.d_rows()[0]["span_shas"]))
    r = X.by_goal(sc.compute(), 1501)
    assert (r["join"], r["claim_key"], r["anchor"], r["span_shas"], r["pre_close_eligible"], r["verdict_kind"],
            r["ineligible_reasons"], r["verdict"]) == (
        "ambiguous", None, None, [], False, "recall_ambiguous", ["join_ambiguous", "no_spans"], "")
    assert r["fact_ids"] == [1701]

    # twin: the second row asks a different question -> unique, stamped from the registry row
    sc.regs["T-FW-D"][-1]["question"] = f"{X.M} a different question about the clock"
    r = X.by_goal(sc.compute(), 1501)
    assert (r["join"], r["claim_key"], r["pre_close_eligible"], r["verdict_kind"]) == (
        "unique", "a1b2c3d4", True, "stamped")

    # twin: same question, different anchor -> the anchor disambiguates
    sc.regs["T-FW-D"][-1].update(question=X.QD1, anchor=X.A2)
    assert X.by_goal(sc.compute(), 1501)["join"] == "unique"

    # reverse direction: two met goals match one registry row -> ambiguous for both
    sc = X.build(tmp_path / "rev")
    sc.nodes().append(X.goal(1505, X.QD1, X.A1))
    recs = sc.compute()
    assert [(X.by_goal(recs, g)["join"], X.by_goal(recs, g)["claim_key"]) for g in (1501, 1505)] == [
        ("ambiguous", None), ("ambiguous", None)]
    # an open or inconclusive goal counts on the reverse side too; a retired one does not
    for state, join in (("open", "ambiguous"), ("inconclusive", "ambiguous"), ("retired", "unique")):
        sc.nodes()[-1]["state"] = state
        assert X.by_goal(sc.compute(), 1501)["join"] == join


def test_ambiguous_across_registries_scoped(tmp_path):
    sc = X.build(tmp_path, image=True)
    sc.regs["T-FW-E"].append(X.reg_row("G1", "e9e9e9e9", X.A1, X.QD1, X.d_rows()[0]["span_shas"]))
    sc.regs["T-FW-E"] = sc.regs["T-FW-E"][1:]          # E's only G1 now duplicates D's G1
    sc.nodes()[0]["goal_text"] = f"G1: {X.QD1} Path: {X.A1}. Acceptance: {X.M} cite."
    res = sc.results()
    d = X.by_goal(res[0].records, 1501)
    assert (d["registry"], d["join"], d["claim_key"], d["pre_close_eligible"]) == ("T-FW-D", "unique", "a1b2c3d4", True)
    assert dict(res[0].join_via) == {"gid": 1, "prose": 2}
    assert res[1].records == []                          # exploration 120 has no goals

    # twin: a gid whose row's prose does not confirm -> ambiguous, never stamped
    sc.nodes()[0]["goal_text"] = f"G2: {X.QD1} Path: {X.A1}. Acceptance: -"
    d = X.by_goal(sc.results()[0].records, 1501)
    assert (d["join"], d["claim_key"]) == ("ambiguous", None)


def test_shared_intent_never_makes_sibling_eligible(tmp_path):
    sc = X.build(tmp_path)
    nodes = sc.nodes()
    nodes[4] = X.intent(1601, [1501, 1502])                       # one intent serves A and B
    nodes[:] = [n for n in nodes if n["id"] != 1702]              # B has no fact of its own
    recs = sc.compute()
    a, b = X.by_goal(recs, 1501), X.by_goal(recs, 1502)
    assert (a["pre_close_eligible"], a["ineligible_reasons"], a["fact_ids"], a["recall_fact_ids"], a["over_linked"],
            a["verdict_kind"], a["verdict"]) == (False, ["no_goal_level_fact"], [], [1701], True, "stamped", "")
    assert (b["pre_close_eligible"], b["ineligible_reasons"], b["recall_fact_ids"]) == (
        False, ["no_goal_level_fact"], [1701])

    # twin: B gets a fact from its own single-goal intent -> B eligible, A still not
    nodes.append(X.fact(1702, 9002, f"{X.M} wire mode is only read through the accessor"))
    recs = sc.compute()
    a, b = X.by_goal(recs, 1501), X.by_goal(recs, 1502)
    assert (b["pre_close_eligible"], b["fact_ids"], b["recall_fact_ids"]) == (True, [1702], [1701])
    assert (a["pre_close_eligible"], a["ineligible_reasons"]) == (False, ["no_goal_level_fact"])


def test_under_link_fallback_is_evidence_unlinked(tmp_path):
    sc = X.build(tmp_path)
    nodes = sc.nodes()
    nodes[:] = [n for n in nodes if n["id"] != 1701]
    nodes.append(X.fact(1711, 9999, f"{X.M} unlinked", evidence="zynq/egress/demo_clock.c:4 return 48000 / div"))
    r = X.by_goal(sc.compute(), 1501)
    assert (r["verdict_kind"], r["pre_close_eligible"], r["fact_ids"], r["recall_fact_ids"], r["ineligible_reasons"],
            r["span_shas"]) == ("evidence_unlinked", False, [], [1711], ["no_goal_level_fact"],
                                X.d_rows()[0]["span_shas"])
    # twin: a cited line outside every span -> no fallback, plain stamped-but-ineligible
    nodes[-1]["evidence"] = "zynq/egress/demo_clock.c:1 include"
    r = X.by_goal(sc.compute(), 1501)
    assert (r["verdict_kind"], r["recall_fact_ids"]) == ("stamped", [])
    # the goal's own activity (activity attached to the goal node) is goal-level evidence
    sc.tables["activity_links"].append(X.link(9999, 1501))
    r = X.by_goal(sc.compute(), 1501)
    assert (r["verdict_kind"], r["fact_ids"], r["pre_close_eligible"]) == ("stamped", [1711], True)


def _image_scenario(tmp_path, summary):
    sc = X.build(tmp_path, image=True)
    sc.nodes().extend([X.goal(1201, X.QE1, X.AE, expl=120), X.intent(1221, [1201], expl=120),
                       X.fact(1231, 9201, summary, expl=120)])
    sc.tables["activity_links"].append(X.link(9201, 1221, expl=120))
    return sc


def test_fw_e_not_reproduced_recall_only(tmp_path):
    recs = _image_scenario(tmp_path / "a", f"{X.M} the image loads cleanly").compute()
    r = X.by_goal(recs, 1201)
    assert (r["verdict_kind"], r["pre_close_eligible"], r["ineligible_reasons"], r["verdict"], r["span_fail"]) == (
        "recall_unreproduced", False, ["image_not_reproduced"], "", [])

    # twin: a goal-level fact quotes both the address and the value -> eligible
    recs = _image_scenario(tmp_path / "b", f"{X.M} the table at 0X40 defaults to 0x99").compute()
    r = X.by_goal(recs, 1201)
    assert (r["verdict_kind"], r["pre_close_eligible"], r["claim_key"]) == ("stamped", True, "d4e5f6a7")

    # the address with a different value -> recall-only plus a divergence gap record
    recs = _image_scenario(tmp_path / "c", f"{X.M} the table at 0x40 defaults to 0x77").compute()
    main, div = X.by_goal(recs, 1201, "recall_unreproduced"), X.by_goal(recs, 1201, "divergence")
    assert main["pre_close_eligible"] is False
    assert (div["pre_close_eligible"], div["fact_ids"], div["ineligible_reasons"], div["claim_key"]) == (
        False, [1231], ["divergence"], "d4e5f6a7")
    assert store_args(div, "inv")["finding_type"] == "gap" and store_args(main, "inv")["finding_type"] == "inferred"
    assert div["ingest_key"] != main["ingest_key"]


def test_span_mutation_flips_eligibility(tmp_path):
    sc = X.build(tmp_path)
    f = sc.tree / "zynq/egress/demo_clock.c"
    assert X.by_goal(sc.compute(), 1501)["pre_close_eligible"] is True           # twin: unmutated tree
    f.write_bytes(X.F.CLOCK_C.replace(b"48000 / div;", b"48000 / div;   \t"))
    assert X.by_goal(sc.compute(), 1501)["pre_close_eligible"] is True           # trailing whitespace only
    f.write_bytes(X.F.CLOCK_C.replace(b"48000 / div;", b"48000 / div;X"))
    r = X.by_goal(sc.compute(), 1501)
    assert (r["pre_close_eligible"], r["ineligible_reasons"], r["span_fail"]) == (
        False, ["span_mismatch"], [["zynq/egress/demo_clock.c", "3-5"]])


def test_registry_flag_not_trusted(tmp_path):
    sc = X.build(tmp_path)
    r = X.by_goal(sc.compute(), 1503)
    assert sc.regs["T-FW-D"][2]["pre_close_eligible"] is True
    assert (r["pre_close_eligible"], r["ineligible_reasons"]) == (False, ["anchor_unverified"])
    # twin: the symbol present in the tree (beyond the cited span) -> eligible
    (sc.tree / "zynq/egress/demo_clock.c").write_bytes(X.F.CLOCK_C + b"// no_such_symbol\n")
    assert X.by_goal(sc.compute(), 1503)["pre_close_eligible"] is True
    # and a registry flag of false is ANDed in, never overridden
    sc.regs["T-FW-D"][0]["pre_close_eligible"] = False
    assert X.by_goal(sc.compute(), 1501)["ineligible_reasons"] == ["registry_not_eligible"]


def test_commit_must_match_source_commit(tmp_path):
    sc = X.build(tmp_path)
    (sc.tree / "SOURCE_COMMIT.txt").write_text("deadbeef00 origin/master\n", encoding="utf-8")
    recs = sc.compute()
    assert [r["ineligible_reasons"] for r in recs] == [
        ["commit_mismatch"], ["commit_mismatch"], ["anchor_unverified", "commit_mismatch"]]
    assert recs[0]["commit"] == "deadbeef00"


def test_task15_goal_text_without_gid_prefix_joins(tmp_path):
    sc = X.build(tmp_path)
    assert sc.nodes()[0]["goal_text"] == f"{X.QD1} Path: {X.A1}. Acceptance: {X.M} cite the lines."
    res = sc.results()[0]
    r = X.by_goal(res.records, 1501)
    assert (r["join"], r["anchor"], r["claim_key"]) == ("unique", X.A1, "a1b2c3d4")
    assert dict(res.join_via) == {"prose": 3}
    # twin: a different anchor in the goal text -> no candidate row
    sc.nodes()[0]["goal_text"] = f"{X.QD1} Path: {X.A1}x. Acceptance: -"
    assert X.by_goal(sc.compute(), 1501)["join"] == "none"


def test_aggregates_are_exact(tmp_path):
    sc = X.build(tmp_path)
    res = sc.results()[0]
    src = X.source("T-FW-D", sc.regs["T-FW-D"])
    agg = res.aggregates(src)
    assert agg == {
        "task": 15, "exploration": 150, "kind": "text", "goals": 4, "met": 3, "open": 1, "inconclusive": 0,
        "join": {"unique": 3, "ambiguous": 0, "none": 0}, "join_via": {"prose": 3}, "records": 3, "eligible": 2,
        "ineligible_reasons": {"anchor_unverified": 1},
        "verdict_kind": {"stamped": 3, "recall_ambiguous": 0, "evidence_unlinked": 0, "recall_unreproduced": 0,
                         "divergence": 0},
        "inputs": {"registry_sha256": "ab" * 32, "registry_rows": 3, "registry_bad_json": 0,
                   "tree_digest": tree_digest(sc.tree),
                   "source_commit": X.COMMIT}}


def test_an_inconclusive_goal_is_counted_on_its_own(tmp_path):
    sc = X.build(tmp_path)
    open_goal, = (n for n in sc.nodes() if n["kind"] == "goal" and n["state"] == "open")
    before = sc.results()[0]
    open_goal["state"] = "inconclusive"
    after = sc.results()[0]
    assert (dict(before.goals), dict(after.goals)) == (
        {"total": 4, "met": 3, "open": 1, "inconclusive": 0}, {"total": 4, "met": 3, "open": 0, "inconclusive": 1})
    assert after.records == before.records


def test_unknown_task_is_a_config_error(tmp_path):
    sc = X.build(tmp_path)
    sc.entries = [SlateEntry("T-FW-D", 99, "text", sc.tree)]
    with pytest.raises(ArtexDistillError, match=r"task 99 \(T-FW-D\) is not an ARTEX task"):
        sc.compute()
    sc.entries = [SlateEntry("T-FW-D", 15, "text", sc.tree)]      # twin
    assert len(sc.compute()) == 3


def test_slate_task_map_matches_ingest_map(tmp_path):
    entries, _ = ingest.load_ingest_map(CONFIG_DIR / "ingest_map.toml", tmp_path)
    assert [(e.registry, e.task_id, e.kind, e.tree) for e in entries] == [
        ("T-FW-D", 15, "text", tmp_path / "inputs" / "trees" / "15"),
        ("T-FW-E", 12, "image", tmp_path / "inputs" / "trees" / "12")]
    assert ingest.map_mismatches(CONFIG_DIR / "slate_task_map.toml", entries) == []
    # twin: a slate map that still names task 10 is caught
    bad = tmp_path / "slate_task_map.toml"
    bad.write_text('[registries]\n"T-FW-D" = "task:10"\n"T-FW-E" = "task:12"\n', encoding="utf-8")
    assert ingest.map_mismatches(bad, entries) == ["T-FW-D: slate_task_map 'task:10' != ingest_map 'task:15'"]
    bad.write_text('[registries]\n"T-FW-D" = "task:15"\n"T-FW-E" = "task:11"\n', encoding="utf-8")
    assert ingest.map_mismatches(bad, entries) == ["T-FW-E: slate_task_map 'task:11' != ingest_map 'task:12'"]


def test_ingest_map_rejects_bad_entries(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text('schema = "artex-distill/ingest-map/v1"\n[[slate]]\nregistry = "R"\ntask_id = 3\nkind = "video"\n',
                 encoding="utf-8")
    with pytest.raises(ArtexDistillError, match=r"slate 1: kind must be one of"):
        ingest.load_ingest_map(p, tmp_path)
    p.write_text(p.read_text(encoding="utf-8").replace('"video"', '"image"'), encoding="utf-8")   # twin
    assert [(e.registry, e.kind) for e in ingest.load_ingest_map(p, tmp_path)[0]] == [("R", "image")]


def test_subsystem_needs_a_directory(tmp_path):
    from mlops.artex_distill import fixtures as F
    from mlops.artex_distill.anchors import subsystem_of, verify_anchor
    sc = X.build(tmp_path)
    src = b"int top_fn(void);\n"
    (sc.tree / "top.c").write_bytes(src)
    (sc.tree / "zynq" / "top2.c").write_bytes(src)
    q_flat, q_dir = f"{X.M} what does the top level function declare", f"{X.M} what does the zynq function declare"
    sha = F.span_sha(src, 1, 1)
    sc.regs["T-FW-D"] += [X.reg_row("G4", "f6a7b8c9", "top.c:top_fn", q_flat, [["top.c", "1", sha]]),
                          X.reg_row("G5", "a7b8c9d0", "zynq/top2.c:top_fn", q_dir, [["zynq/top2.c", "1", sha]])]
    nodes = sc.nodes()
    nodes += [X.goal(1505, q_flat, "top.c:top_fn"), X.intent(1605, [1505]), X.fact(1705, 9005, f"{X.M} flat decl"),
              X.goal(1506, q_dir, "zynq/top2.c:top_fn"), X.intent(1606, [1506]), X.fact(1706, 9006, f"{X.M} dir decl")]
    sc.tables["activity_links"] += [X.link(9005, 1605), X.link(9006, 1606)]
    recs = sc.compute()
    flat, nested = X.by_goal(recs, 1505), X.by_goal(recs, 1506)
    assert (flat["anchor"], flat["subsystem"], flat["verdict_kind"], flat["pre_close_eligible"]) == (
        "top.c:top_fn", None, "stamped", True)
    assert (nested["anchor"], nested["subsystem"], nested["verdict_kind"], nested["pre_close_eligible"]) == (
        "zynq/top2.c:top_fn", "zynq", "stamped", True)
    assert [subsystem_of(x) for x in ("zynq/egress/a.c", "top.c", "/abs.c", "", None)] == ["zynq", None, None, None, None]
    assert verify_anchor(sc.tree, "top.c:top_fn").subsystem is None
    assert verify_anchor(sc.tree, "zynq/top2.c:top_fn").subsystem == "zynq"


# ------------------------------------------------------------------ goal map

def _gm(tmp_path, *pairs, registry="T-FW-D"):
    p = tmp_path / "gm.toml"
    body = 'schema = "artex-distill/goal-map/v1"\n'
    for node, gid in pairs:
        body += f'[[goal]]\nregistry = "{registry}"\nnode = {node}\ngid = "{gid}"\nwhy = "checked by hand"\n'
    p.write_text(body, encoding="utf-8")
    return p


KNOWN = frozenset({"T-FW-D", "T-FW-E"})


def test_goal_map_rejects_a_node_mapped_twice(tmp_path):
    with pytest.raises(ArtexDistillError, match=r"goal 2: node 5 is mapped twice in T-FW-D \(G1 and G2\)"):
        ingest.load_goal_map(_gm(tmp_path, (5, "G1"), (5, "G2")), KNOWN)
    # twin: two different nodes for two different gids load, keyed by registry
    gm, sha = ingest.load_goal_map(_gm(tmp_path, (5, "G1"), (6, "G2")), KNOWN)
    assert gm == {"T-FW-D": {5: "G1", 6: "G2"}}
    assert sha == hashlib.sha256((tmp_path / "gm.toml").read_bytes()).hexdigest()


def test_goal_map_rejects_a_gid_from_two_nodes(tmp_path):
    with pytest.raises(ArtexDistillError, match=r"goal 2: gid G1 of T-FW-D is mapped from two nodes \(5 and 6\)"):
        ingest.load_goal_map(_gm(tmp_path, (5, "G1"), (6, "G1")), KNOWN)
    # twin: the same gid under another registry is a different row, so it loads
    p = _gm(tmp_path, (5, "G1"))
    p.write_text(p.read_text(encoding="utf-8") + '[[goal]]\nregistry = "T-FW-E"\nnode = 6\ngid = "G1"\n'
                 'why = "other registry"\n', encoding="utf-8")
    assert ingest.load_goal_map(p, KNOWN)[0] == {"T-FW-D": {5: "G1"}, "T-FW-E": {6: "G1"}}


def test_unmapped_goal_cannot_join_a_claimed_row(tmp_path):
    rows = [X.reg_row("G1", "a1b2c3d4", X.A1, X.QD1, [])]
    goals = [{"id": 10, "goal_text": "text the decomposer rewrote"},
             {"id": 11, "goal_text": f"{X.QD1} Path: {X.A1}. Acceptance: cite the lines."}]
    # node 10 is mapped to G1 and claims the row; node 11's prose also matches G1 but must not join it
    assert ingest.join_goals(goals, rows, {10: "G1"}) == {10: (0, "unique", "map"), 11: (None, "none", "prose")}
    # twin: with no map the prose goal joins the row and the rewritten goal joins nothing
    assert ingest.join_goals(goals, rows) == {10: (None, "none", "prose"), 11: (0, "unique", "prose")}


def _goal_map_tables(expl):
    return [{"id": 7, "exploration_id": expl, "kind": "goal"}]


def test_goal_map_node_must_belong_to_the_task_exploration():
    rows = {"T-FW-D": X.source("T-FW-D", X.d_rows())}
    with pytest.raises(ArtexDistillError,
                       match=r"goal map T-FW-D: node 7 belongs to exploration 99, not task exploration 150$"):
        ingest.validate_goal_map({"T-FW-D": {7: "G1"}}, {"T-FW-D": 150}, rows, _goal_map_tables(99))
    # twin: the same node in the task's own exploration validates
    assert ingest.validate_goal_map({"T-FW-D": {7: "G1"}}, {"T-FW-D": 150}, rows, _goal_map_tables(150)) is None


def test_goal_map_gid_must_match_exactly_one_row():
    nodes = _goal_map_tables(150)
    d = X.d_rows()
    with pytest.raises(ArtexDistillError, match=r"goal map T-FW-D: gid G9 matches 0 registry rows \(need exactly 1\)$"):
        ingest.validate_goal_map({"T-FW-D": {7: "G9"}}, {"T-FW-D": 150}, {"T-FW-D": X.source("T-FW-D", d)}, nodes)
    dup = d + [X.reg_row("G1", "ffffffff", X.A1, X.QD1, [])]
    with pytest.raises(ArtexDistillError, match=r"goal map T-FW-D: gid G1 matches 2 registry rows \(need exactly 1\)$"):
        ingest.validate_goal_map({"T-FW-D": {7: "G1"}}, {"T-FW-D": 150}, {"T-FW-D": X.source("T-FW-D", dup)}, nodes)
    # twin: exactly one row validates
    assert ingest.validate_goal_map({"T-FW-D": {7: "G1"}}, {"T-FW-D": 150},
                                    {"T-FW-D": X.source("T-FW-D", d)}, nodes) is None


def test_image_check_needs_two_distinct_tokens(tmp_path):
    # the question names 0x1c6470 twice (default and address): one distinct token, nothing to reproduce
    q = f"{X.M} does the handler at 0x1c6470 stay the default 0x1c6470"

    def scenario(path, question, summary):
        sc = X.build(path, image=True)
        sc.regs["T-FW-E"][0]["question"] = question
        sc.nodes().extend([X.goal(1201, question, X.AE, expl=120), X.intent(1221, [1201], expl=120),
                           X.fact(1231, 9201, summary, expl=120)])
        sc.tables["activity_links"].append(X.link(9201, 1221, expl=120))
        return sc.compute()

    recs = scenario(tmp_path / "a", q, f"{X.M} the handler at 0x1c6470 is a trap")
    assert [(r["verdict_kind"], r["pre_close_eligible"], r["ineligible_reasons"]) for r in recs
            if r["artex_goal"] == 1201] == [("recall_unreproduced", False, ["image_not_reproduced"])]
    # twin: a question with two distinct tokens is reproduced by a fact quoting both
    q2 = f"{q} via the table at 0x240a58"
    recs = scenario(tmp_path / "b", q2, f"{X.M} the handler at 0x1c6470 sits in the table at 0x240a58")
    r = X.by_goal(recs, 1201)
    assert (r["verdict_kind"], r["pre_close_eligible"], r["ineligible_reasons"]) == ("stamped", True, [])
