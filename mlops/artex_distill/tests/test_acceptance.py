"""A prior answer cannot meet a new criterion just because the file is unchanged."""
import hashlib

import pytest

from mlops.artex_distill import gate as G


@pytest.mark.parametrize("key", [None, "a1b2c3d4"])
def test_acceptance_is_required_even_for_an_exact_key(tmp_path, key):
    (tmp_path / "sample").write_bytes(b"red\n")
    goal = dict(question="Which label?", anchor="sample:label", claim_key=key, acceptance="Read label")
    finding = dict(finding_id="f1", claim=goal["question"], anchor=goal["anchor"], claim_key=key,
                   pre_close_eligible=True, span_shas=[["sample", "1", hashlib.sha256(b"red").hexdigest()]],
                   acceptance_id="v1:" + hashlib.sha256(b"Read label").hexdigest())

    def check(g, f):
        return G.gate_single(g, [f], tmp_path, tmp_path / "work")

    assert check(goal, finding) == {"action": "pre_close", "finding_id": "f1"}
    review = {"action": "submit_live", "reason": "acceptance_missing_or_changed"}
    for value in ("Require a signed measurement", "", "-", None, "Read Label", "Read label\nPlus audit"):
        assert check(dict(goal, acceptance=value), finding) == review
    for value in (None, " "):
        assert check(goal, dict(finding, finding_id=value)) == {"action": "submit_live", "reason": "no_eligible_match"}
    legacy = dict(finding)
    del legacy["acceptance_id"]
    assert check(goal, legacy) == review
    assert check(goal, dict(finding, acceptance_id="v2:unknown")) == review
    assert check(dict(goal, acceptance=" Read label "), finding) == {"action": "pre_close", "finding_id": "f1"}


def test_count_alternate_prefix_and_keep_malformed_goal_live(tmp_path):
    slate, coverage = tmp_path / "slate", tmp_path / "coverage"
    slate.write_text("B1 | Label? | Path: demo:x | Acceptance: Check\nV11 | missing anchor\n", encoding="utf8")
    coverage.write_text("", encoding="utf8")
    result = G.load_gate().gate(slate, coverage, tmp_path)
    assert result["stats"]["goals"] == 2
    assert [(r["gid"], r["reason"]) for r in result["live"]] == [
        ("B1", "no_eligible_match"), ("V11", "no_anchor")]


def test_ingest_export_binds_historical_acceptance_and_preserves_variants(tmp_path):
    from mlops.artex_distill import coverage_export as C
    from mlops.artex_distill import loci_write as W
    from . import _ingest_fx as X

    sc = X.build(tmp_path)
    item = next(n for n in sc.nodes() if n["id"] == 1501)
    original = X.by_goal(sc.compute(), 1501)
    expected = "v1:" + hashlib.sha256(f"{X.M} cite the lines.".encode()).hexdigest()
    assert original["acceptance_id"] == expected
    assert original["pre_close_eligible"] is True

    text = item["goal_text"]
    item["goal_text"] = text.split(" Acceptance:")[0]
    missing = X.by_goal(sc.compute(), 1501)
    assert missing["ineligible_reasons"] == ["missing_acceptance"]
    assert missing["pre_close_eligible"] is False

    item["goal_text"] = text + " Check again."
    revised = X.by_goal(sc.compute(), 1501)
    assert revised["ingest_key"] != original["ingest_key"]
    sc.regs["T-FW-D"][0]["acceptance"] = f"{X.M} cite the lines."
    mismatch = X.by_goal(sc.compute(), 1501)
    assert mismatch["pre_close_eligible"] is False
    assert mismatch["ineligible_reasons"] == ["acceptance_mismatch"]

    fake = X.FakeLoci()
    for rec in (original, dict(revised, artex_goal=1590)):
        fake.store(**W.store_args(rec, "inv-test"))
    lines, counts = C.select(fake.export("inv-test"))
    assert counts["eligible"] == 2
    assert [r["acceptance_id"] for r in lines] == [expected, revised["acceptance_id"]]
    fake.findings[0]["metadata"]["acceptance_id"] = []
    assert [line["pre_close_eligible"] for line in C.select(fake.export("inv-test"))[0]] == [False, True]
    del fake.findings[0]["metadata"]["acceptance_id"]
    lines, counts = C.select(fake.export("inv-test"))
    assert [r["pre_close_eligible"] for r in lines] == [False, True]


def test_triage_compares_registry_criterion_with_historical_record(tmp_path):
    from mlops.artex_distill import fixtures as F
    from .test_rows_triage import _run

    regs = F.registry_rows()
    prior = regs["T-FW-D"][0]
    record = dict(prior, claim=prior["question"], finding_id="previous",
                  acceptance_id="v1:" + hashlib.sha256(prior["acceptance"].encode()).hexdigest())
    for name, suffix, expected in [("same", "", "pre_close"), ("new", " Extra proof.", "submit_live")]:
        current = F.registry_rows()
        current["T-FW-D"][0]["acceptance"] += suffix
        rows, _, _ = _run(tmp_path / name, regs=current, cov_rows=[record])
        assert rows[0]["target"]["action"] == expected
        match, = [r for r in rows if r["row_id"].endswith("#previous")]
        assert match["label"]["value"] == expected
        assert match["input"]["finding"]["acceptance_matches"] is (name == "same")


def test_keyless_join_needs_the_same_question(tmp_path):
    from mlops.artex_distill import fixtures as F
    from .test_rows_triage import _run

    regs = F.registry_rows()
    prior = regs["T-FW-D"][0]
    prior["claim_key"] = None
    record = dict(prior, claim=prior["question"], finding_id="previous",
                  acceptance_id="v1:" + hashlib.sha256(prior["acceptance"].encode()).hexdigest())
    for name, expected in [("same", "pre_close"), ("other", "submit_live")]:
        if name == "other":
            prior["question"] = "Another question?"
        rows, _, _ = _run(tmp_path / name, regs=regs, cov_rows=[record])
        match, = [r for r in rows if r["row_id"].endswith("#previous")]
        assert match["label"]["value"] == expected
