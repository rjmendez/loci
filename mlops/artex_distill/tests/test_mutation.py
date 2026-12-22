"""Mutation eval through the real vendored slate gate; the gate self-check fails closed."""
import hashlib
import json

import pytest

from mlops.artex_distill import fixtures as F
from mlops.artex_distill import gate as G
from mlops.artex_distill import mutation as M
from mlops.artex_distill import rows_triage as T
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.rows_common import Accounting

from ._util import cfg as make_cfg, pinned, source


def _cases(tmp_path):
    root = pinned(tmp_path)
    srcs = [source(n, rows) for n, rows in F.registry_rows().items()]
    rows, cases = T.build(srcs, None, make_cfg(tmp_path), root, tmp_path / "work", Accounting(), "tree0001")
    pre = {r["row_id"] for r in rows if r["label"]["value"] == "pre_close"}
    return root, [c for c in cases if c.row_id in pre]


def test_vendored_gate_matches_its_pin():
    assert G.gate_sha256() == G.SLATE_GATE_SHA256
    assert G.rule_id() == "slate_gate@cada3a0d"


def test_every_case_kind_runs_through_the_real_gate(tmp_path):
    root, cases = _cases(tmp_path)
    rows, stats = M.build(cases, root, tmp_path / "eval", {c.row_id: "train" for c in cases}, "tree0001")
    assert stats == {"cases": 16, "gate_selfcheck": "pass", "skipped": {"image_span": 2},
                     "by_kind": {"acceptance_changed": 2, "anchor_rename": 2, "byte_flip_in_span": 2, "claim_key_change": 2,
                                 "crlf_converted": 1, "eligible_false": 2, "spans_empty": 2,
                                 "trailing_ws_added": 1, "untouched": 2}}
    assert {(r["kind"], r["gate"]["action"]) for r in rows} == (
        {(k, "submit_live") for k in M.NEGATIVE} | {(k, "pre_close") for k in M.POSITIVE})
    assert not (tmp_path / "eval" / ".gate_work").exists()


def test_flipped_span_byte_goes_live_and_its_untouched_twin_stays_closed(tmp_path):
    root, cases = _cases(tmp_path)
    rows, _ = M.build(cases[:1], root, tmp_path / "eval", {}, "tree0001")
    by = {r["kind"]: r for r in rows}
    assert by["untouched"]["input"]["finding"]["acceptance_matches"] is True
    assert by["acceptance_changed"]["input"]["finding"]["acceptance_matches"] is False
    assert by["acceptance_changed"]["gate"] == {"action": "submit_live", "reason": "acceptance_missing_or_changed"}
    flip = by["byte_flip_in_span"]
    assert flip["gate"] == {"action": "submit_live", "reason": "span_changed_or_unverifiable"}
    assert flip["expected"] == {"action": "submit_live"}
    span = flip["input"]["spans"][0]
    assert span["expected_sha256"] == "c9e9a8230fefca15fa9c73c2f11476e6e76c672d53d10ff88ffdbc83f5bbe107"
    assert span["observed_sha256"] != span["expected_sha256"]
    tree_file = tmp_path / "eval" / "mutation_trees" / flip["case_id"] / "zynq/egress/demo_clock.c"
    assert tree_file.read_bytes() == F.CLOCK_C.replace(b"int demo_clock_rate", b"xnt demo_clock_rate")
    same = by["untouched"]
    assert same["gate"] == {"action": "pre_close", "finding_id": "T-FW-D#G1"}
    assert same["input"]["spans"][0]["observed_sha256"] == span["expected_sha256"]


def test_flip_byte_rules():
    assert M.flip_byte(b"a\n  x = 1\n", "2") == b"a\n  y = 1\n"
    assert M.flip_byte(b"a\n  b\n", "2") == b"a\n  x\n"
    assert M.flip_byte(b"a\n   \n  q\n", "2-3") == b"a\n   \n  x\n"      # blank start line: next line
    assert M.flip_byte(b"a\n   \n", "2") is None
    assert M.flip_byte(b"\x10\x20", "image") == b"\x11\x20"
    assert M.to_crlf(b"a\nb\r\nc") == b"a\r\nb\r\nc"
    assert M.add_trailing_ws(b"a\nb\n", "2") == b"a\nb  \t\n"


def test_gate_that_ignores_hashes_fails_the_self_check(tmp_path, monkeypatch):
    root, cases = _cases(tmp_path)
    monkeypatch.setattr(G.load_gate(), "verify_span", lambda repo_root, s: True)
    with pytest.raises(ArtexDistillError, match=r"gate_selfcheck_failed: byte_flip_in_span case [0-9a-f]{10}_"
                                                r"byte_flip_in_span gave pre_close, expected submit_live"):
        M.build(cases, root, tmp_path / "eval", {}, "tree0001")


def test_gate_that_ignores_eligibility_fails_the_self_check(tmp_path, monkeypatch):
    root, cases = _cases(tmp_path)
    g = G.load_gate()
    real_load = g.load_coverage
    monkeypatch.setattr(g, "load_coverage",
                        lambda p: [dict(r, pre_close_eligible=True) for r in real_load(p)])
    with pytest.raises(ArtexDistillError, match=r"gate_selfcheck_failed: eligible_false case"):
        M.build(cases, root, tmp_path / "eval", {}, "tree0001")


def test_mutation_rows_never_carry_the_question(tmp_path):
    root, cases = _cases(tmp_path)
    rows, _ = M.build(cases, root, tmp_path / "eval", {}, "tree0001")
    text = json.dumps(rows)
    assert F.MARKER not in text
    assert hashlib.sha256(F.IMAGE).hexdigest() in text
