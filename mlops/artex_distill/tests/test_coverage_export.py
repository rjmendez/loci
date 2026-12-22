"""coverage_export.py: live-only, one line per claim, forced-false rules, LF bytes, slate_gate round trip.

Proving mutations (each run, each turned the named test red, each reverted):
  * select: keep findings whose folded resolution is not open       -> test_export_newest_live_only_and_forces_false
  * eligible: drop the empty-span_shas condition                    -> test_export_newest_live_only_and_forces_false
  * select: rank newest before eligible                             -> test_eligible_beats_newer_ineligible
  * write: open the file in text mode (CRLF on Windows)             -> test_export_newest_live_only_and_forces_false
"""
import hashlib
import json

from mlops.artex_distill import cli
from mlops.artex_distill import coverage_export as C
from mlops.artex_distill import gate as G
from mlops.artex_distill import loci_write as W

from . import _ingest_fx as X

INV = "inv-zzz"


def _seeded(tmp_path):
    sc = X.build(tmp_path)
    fake = X.FakeLoci()
    ledger = tmp_path / "ledger.jsonl"
    W.write(fake, sc.compute(), ledger, INV)                          # fid-001..003 (G1, G2, G3)
    nodes = sc.nodes()
    nodes[[n["id"] for n in nodes].index(1701)]["id"] = 1711
    W.write(fake, sc.compute(), ledger, INV)                          # fid-004 supersedes fid-001
    fake.retractions.append({"finding_id": "fid-002", "active": True})
    extra = dict(X.by_goal(sc.compute(), 1502), artex_goal=1599, claim_key="f0f0f0f0", span_shas=[],
                 ingest_key="e" * 64)
    fake.store(**W.store_args(extra, INV))                            # fid-005: claims eligible, no spans
    return sc, fake


def test_export_newest_live_only_and_forces_false(tmp_path):
    sc, fake = _seeded(tmp_path)
    assert fake.findings[4]["metadata"]["pre_close_eligible"] is True
    lines, counts = C.select(fake.export(INV))
    assert [(r["finding_id"], r["claim_key"], r["pre_close_eligible"]) for r in lines] == [
        ("fid-004", "a1b2c3d4", True), ("fid-003", "c3d4e5f6", False), ("fid-005", "f0f0f0f0", False)]
    assert counts == {"findings": 5, "ingest_live": 3, "unstamped": 0, "divergence": 0, "emitted": 3,
                      "eligible": 1, "same_claim_dropped": 0}
    g1 = lines[0]
    assert g1 == {"acceptance_id": "v1:" + hashlib.sha256(f"{X.M} cite the lines.".encode()).hexdigest(),
                  "finding_id": "fid-004", "anchor": X.A1, "claim": X.QD1, "claim_key": "a1b2c3d4",
                  "pre_close_eligible": True, "span_shas": X.d_rows()[0]["span_shas"], "commit": X.COMMIT,
                  "repo": "fixture-fw", "subsystem": "zynq", "artex_task": 15, "artex_goal": 1501,
                  "evidence_unlinked": False, "verdict": f"{X.M} the clock divides 48000 by div"}

    out = tmp_path / "inputs" / "coverage.jsonl"
    sha, copy = C.write(lines, out)
    data = out.read_bytes()
    assert b"\r" not in data and data.count(b"\n") == 3
    assert sha == hashlib.sha256(data).hexdigest() and copy.name == f"coverage_{sha[:8]}.jsonl"
    assert copy.read_bytes() == data
    assert [json.loads(x) for x in data.decode("utf-8").split("\n") if x] == lines

    # the exported file pre-closes a ck-bearing slate goal through the real slate_gate
    slate = tmp_path / "slate.txt"
    slate.write_text(f"G1 | [ck:a1b2c3d4] {X.QD1} | Path: {X.A1} | Acceptance: {X.M} cite the lines.\n"
                     f"G2 | [ck:f0f0f0f0] {X.QD2} | Path: {X.A2} | Acceptance: {X.M} cite the lines.\n", encoding="utf-8")
    res = G.load_gate().gate(slate, out, sc.tree)
    assert [(c["gid"], c["finding_id"]) for c in res["covered"]] == [("G1", "fid-004")]
    assert [(lv["gid"], lv["reason"]) for lv in res["live"]] == [("G2", "no_eligible_match")]


def test_unstamped_and_divergence_are_counted_not_emitted(tmp_path):
    sc = X.build(tmp_path)
    sc.regs["T-FW-D"].append(X.reg_row("G4", "e5e5e5e5", X.A1, X.QD1, X.d_rows()[0]["span_shas"]))
    fake = X.FakeLoci()
    recs = sc.compute()
    div = dict(X.by_goal(recs, 1502), verdict_kind="divergence", ingest_key="d" * 64)
    W.write(fake, recs + [div], tmp_path / "l.jsonl", INV)
    lines, counts = C.select(fake.export(INV))
    assert [r["claim_key"] for r in lines] == ["c3d4e5f6", "b2c3d4e5"]
    assert (counts["unstamped"], counts["divergence"], counts["emitted"]) == (1, 1, 2)


def test_eligible_beats_newer_ineligible(tmp_path):
    sc = X.build(tmp_path)
    fake = X.FakeLoci()
    r = X.by_goal(sc.compute(), 1501)
    fake.store(**W.store_args(r, INV))                                        # fid-001, eligible, older
    fake.store(**W.store_args(dict(r, artex_goal=1590, pre_close_eligible=False, ingest_key="f" * 64,
                                   ineligible_reasons=["span_mismatch"]), INV))  # fid-002, newer
    lines, counts = C.select(fake.export(INV))
    assert [(x["finding_id"], x["pre_close_eligible"]) for x in lines] == [("fid-001", True)]
    assert counts["same_claim_dropped"] == 1
    # twin: two ineligible -> the newer one
    fake.findings[0]["metadata"]["pre_close_eligible"] = False
    assert [x["finding_id"] for x in C.select(fake.export(INV))[0]] == ["fid-002"]


def test_coverage_export_cli_writes_default_path(tmp_path, monkeypatch, capsys):
    sc, fake = _seeded(tmp_path)
    monkeypatch.setattr(cli, "make_loci_client", lambda: fake)
    assert cli.main(["coverage-export", "--data-dir", str(tmp_path / "d"), "--investigation", INV]) == 0
    o = json.loads(capsys.readouterr().out)
    out = tmp_path / "d" / "inputs" / "coverage.jsonl"
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    assert o == {"schema": "artex-coverage-export/v1", "investigation": INV, "sha256": sha,
                 "out": out.as_posix(), "copy": (out.parent / f"coverage_{sha[:8]}.jsonl").as_posix(),
                 "counts": {"findings": 5, "ingest_live": 3, "unstamped": 0, "divergence": 0, "emitted": 3,
                            "eligible": 1, "same_claim_dropped": 0}}
    assert fake.stores[-1]["metadata"]["claim_key"] == "f0f0f0f0" and fake.resolves == [
        ("fid-001", "superseded", "fid-004")]
