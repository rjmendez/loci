"""The whole export on synthetic fixtures: accounting, splits, manifest hashes, trainer rows, extract."""
import hashlib
import json

import pytest

from mlops.artex_distill import export as E
from mlops.artex_distill import extract_artex as X
from mlops.artex_distill import fixtures as F
from mlops.artex_distill.errors import ArtexDistillError
from mlops.artex_distill.rows_common import Accounting
from mlops.finetune import train_lora

from ._util import cfg as make_cfg


@pytest.fixture
def run(tmp_path):
    fx = F.build_fixture(tmp_path / "fx")
    manifest, run_dir = E.run_export(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir,
                                     loci_commit="0" * 40)
    return fx, manifest, run_dir


def test_manifest_counts_are_exact(run):
    _, m, _ = run
    assert m["candidates"] == {"coverage_triage": 7, "goal_next_action": 7, "goal_slate_join": 4,
                               "hypothesis_outcome": 1, "operator_decision.intercept": 5,
                               "operator_decision.ledger": 4}
    assert m["emitted"] == {"coverage_triage": 4, "goal_next_action": 2, "goal_slate_join": 0,
                            "hypothesis_outcome": 0, "operator_decision.intercept": 2,
                            "operator_decision.ledger": 1}
    assert m["excluded"]["goal_next_action"] == {
        "ambiguous_router_alias": 1, "provider_text_echo": 1, "tool_pair_missing": 1,
        "unknown_model:no_call_match": 1, "unknown_model:worker_unmapped": 1}
    assert m["excluded"]["coverage_triage"] == {"anchor_unverified": 1, "coverage_bad_json": 2}
    for rt, n in m["candidates"].items():
        assert n == m["emitted"][rt] + sum(m["excluded"].get(rt, {}).values())
    assert m["model_resolution"] == {
        hashlib.sha256(F.LOCAL_MODEL.encode()).hexdigest()[:16]: {"class": "local_open_weight", "calls": 4},
        hashlib.sha256(F.ROUTER_MODEL.encode()).hexdigest()[:16]: {"class": "router_mixed", "calls": 1}}
    assert m["mutation"]["cases"] == 16 and m["mutation"]["gate_selfcheck"] == "pass"
    assert m["gate"] == {"ready": True, "reasons": []}
    assert m["run_id"] == "r1"


def test_excluded_files_hold_ids_and_reasons_only(run):
    _, _, d = run
    lines = (d / "excluded" / "unknown_model__worker_unmapped.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x) for x in lines] == [{"ids": ["activity:17"], "n": 1, "reason": "unknown_model:worker_unmapped",
                                               "row_type": "goal_next_action", "source": "artex:activity"}]
    for p in (d / "excluded").iterdir():
        assert F.MARKER not in p.read_text(encoding="utf-8")


def test_manifest_sha256_matches_every_file(run):
    _, m, d = run
    on_disk = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - {"manifest.json"}
    assert set(m["files"]) == on_disk
    for rel, v in m["files"].items():
        data = (d / rel).read_bytes()
        assert (v["bytes"], v["sha256"]) == (len(data), hashlib.sha256(data).hexdigest())
    for s in ("train", "validation", "test"):
        assert m["splits"][s]["sha256"] == m["files"][f"splits/{s}.jsonl"]["sha256"]
    assert json.loads((d / "manifest.json").read_text(encoding="utf-8")) == m


def test_split_keeps_each_task_on_one_side(run):
    _, m, d = run
    assert {s: m["splits"][s]["groups"] for s in ("train", "validation", "test")} == {
        "train": ["task:10", "task:13", "task:14"], "validation": ["task:12"], "test": ["finding:f0000001"]}
    side: dict = {}
    for s in ("train", "validation", "test"):
        for line in (d / "splits" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            assert r["split"] == s
            side.setdefault(r["group_id"], set()).add(s)
    assert side == {"task:10": {"train"}, "task:13": {"train"}, "task:14": {"train"}, "task:12": {"validation"},
                    "finding:f0000001": {"test"}}
    # task:13 holds three row types; all of them stay together
    assert m["splits"]["train"]["by_type"] == {"coverage_triage": 2, "goal_next_action": 2,
                                               "operator_decision.intercept": 2}


def test_force_test_moves_a_whole_group(tmp_path):
    fx = F.build_fixture(tmp_path / "fx")
    sp = F.CONFIG["splits.toml"].replace("force_test = []", 'force_test = ["task:13"]')
    F.write_config(fx.config_dir, {"splits.toml": sp})
    m, _ = E.run_export(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x")
    assert "task:13" in m["splits"]["test"]["groups"]
    assert "task:13" not in m["splits"]["train"]["groups"] + m["splits"]["validation"]["groups"]
    assert m["splits"]["test"]["by_type"]["goal_next_action"] == 2


def test_assert_disjoint_rejects_a_group_on_two_sides():
    a = {"group_id": "task:1", "input": {"x": 1}}
    b = {"group_id": "task:1", "input": {"x": 2}}
    E.assert_disjoint({"train": [a], "validation": [], "test": [dict(b, group_id="task:2")]})
    with pytest.raises(ArtexDistillError, match=r"1 group\(s\) span splits, first task:1"):
        E.assert_disjoint({"train": [a], "validation": [b], "test": []})
    with pytest.raises(ArtexDistillError, match="an input occurs in train and test"):
        E.assert_disjoint({"train": [a], "validation": [], "test": [dict(a, group_id="task:9")]})


def test_cross_split_duplicate_input_is_dropped_from_the_later_split(tmp_path):
    # ip1 (task:13) and pin1 (task:14) carry the same situation. Together in train: both kept.
    fx = F.build_fixture(tmp_path / "fx")
    m, _ = E.run_export(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x")
    assert m["emitted"]["operator_decision.intercept"] == 2
    # task:14 forced to test: pin1 repeats an input already in train and is excluded from test
    sp = F.CONFIG["splits.toml"].replace("force_test = []", 'force_test = ["task:14"]')
    F.write_config(fx.config_dir, {"splits.toml": sp})
    m2, d2 = E.run_export(fx.data_dir, "r2", fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x")
    assert m2["by_source"]["operator_decision.intercept"]["artex:target_pins"] == {
        "candidates": 2, "emitted": 0, "excluded": {"cross_split_duplicate": 1, "non_human_decision": 1}}
    assert "task:14" not in m2["splits"]["test"]["groups"]
    ops = (d2 / "rows" / "operator_decision.jsonl").read_text(encoding="utf-8")
    assert "#pin1" not in ops and "#ip1" in ops


def test_identical_rows_are_counted_as_duplicate(tmp_path):
    fx = F.build_fixture(tmp_path / "fx")
    rows = F.ledger_rows()
    fx.inputs.ledger.write_text("".join(json.dumps(r) + "\n" for r in rows + [rows[0]]), encoding="utf-8")
    m, _ = E.run_export(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x")
    assert m["by_source"]["operator_decision.ledger"]["loci:bma360-coordination.ledger"] == {
        "candidates": 4, "emitted": 1, "excluded": {"duplicate": 1, "provider_text_echo": 1, "unknown_author": 1}}


def test_too_few_groups_holds_the_gate_but_still_accounts(tmp_path):
    fx = F.build_fixture(tmp_path / "fx")
    fx.runner.tables = dict(fx.runner.tables, intercept_pending=[], target_pins=[], activity=[])
    fx.inputs.coverage, fx.inputs.ledger = None, None
    m, d = E.run_export(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x")
    assert m["gate"] == {"ready": False, "reasons": [
        "splits: need at least 3 distinct query ids to fill three splits, got 2", "coverage_triage: 0 test rows, need 1"]}
    assert m["emitted"]["coverage_triage"] == 3
    assert m["empty_splits"] == {"coverage_triage": ["train", "validation", "test"]}
    assert len((d / "rows" / "coverage_triage.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_sft_rows_round_trip_through_train_lora(run):
    _, m, d = run
    path = d / "trainer" / "sft_train.jsonl"
    pairs = train_lora.load_pairs(str(path), 1000)
    assert len(pairs) == m["trainer"]["emitted"]["sft_train"] == 5
    assert {p["source"] for p in pairs} == {"coverage_triage", "goal_next_action", "operator_decision.intercept"}
    gna = [p for p in pairs if p["source"] == "goal_next_action"]
    assert json.loads(gna[0]["messages"][1]["content"]) == {"args": {"path": "zynq/egress/demo_clock.c"},
                                                            "tool": "read_file"}
    assert [m_["role"] for m_ in gna[0]["messages"]] == ["user", "assistant"]
    assert m["trainer"]["excluded"] == {"sft_train": {"min_content": 1}}
    assert b"\r\n" not in path.read_bytes()


def test_existing_run_dir_is_refused(run, tmp_path):
    fx, _, _ = run
    with pytest.raises(ArtexDistillError, match=r"run dir already exists: runs/r1"):
        E.run_export(fx.data_dir, "r1", fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x")
    m2, d2 = E.run_export(fx.data_dir, "r2", fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x")
    assert d2.name == "r2" and m2["emitted"] == run[1]["emitted"]


def test_default_run_id_is_stamp_and_source_hash(tmp_path):
    from datetime import datetime, timezone
    fx = F.build_fixture(tmp_path / "fx")
    m, d = E.run_export(fx.data_dir, None, fx.inputs, fx.runner, config_dir=fx.config_dir, loci_commit="x",
                        now=datetime(2026, 12, 20, 1, 2, 3, tzinfo=timezone.utc))
    assert d.name == m["run_id"] and d.parent == fx.data_dir / "runs"
    assert m["run_id"].startswith("20261220T010203Z_") and len(m["run_id"]) == len("20261220T010203Z_") + 8
    assert [p.name for p in (fx.data_dir / "runs").iterdir()] == [m["run_id"]]


def test_accounting_invariant_fails_loudly_and_passes_when_balanced():
    a = Accounting()
    a.candidate("t", "s", 3)
    a.emit("t", "s")
    a.exclude("t", "s", "r", ["x"])
    with pytest.raises(ArtexDistillError, match=r"accounting invariant failed: t/s: 3 != 1 \+ 1"):
        a.check()
    a.exclude("t", "s", "r2", ["y"])
    a.check()
    assert a.summary()["excluded"] == {"t": {"r": 1, "r2": 1}}


# ------------------------------------------------------------------ extract

def test_extract_records_bounded_read_only_calls_and_writes_raw(tmp_path):
    run = F.RecordingRun(F.artex_tables())
    out = X.extract(tmp_path / "raw", run, X.psql_argv(), timeout_s=45.0)
    assert [c[1] for c in run.calls] == list(X.TABLES)
    assert {c[2] for c in run.calls} == {45.0}
    assert run.calls[0][0][:5] == ("wsl", "-d", "Debian", "-e", "docker")
    assert "PGOPTIONS=-c default_transaction_read_only=on" in run.calls[0][0]
    assert out["activity"]["rows"] == 13
    data = (tmp_path / "raw" / "artex_activity.jsonl").read_bytes()
    assert out["activity"]["extract_sha256"] == hashlib.sha256(data).hexdigest()


def test_extract_failure_names_the_table_not_the_stderr(tmp_path):
    run = F.RecordingRun(F.artex_tables(), fail={"llm_usage": 3})
    with pytest.raises(ArtexDistillError, match=r"^extract llm_usage: psql exit 3 \(\d+ bytes on stderr, not shown\)$"):
        X.extract(tmp_path / "raw", run)
    assert [c[1] for c in run.calls] == ["meta", "tasks", "activity", "llm_usage"]


def test_sql_files_select_allowlisted_columns_only(tmp_path, monkeypatch):
    for t in X.TABLES:
        assert X.load_sql(t).startswith(f"-- extract: {t}\n".encode())
    (tmp_path / "llm_usage.sql").write_text("-- extract: llm_usage\nSELECT * FROM llm_profiles;\n", encoding="utf-8")
    monkeypatch.setattr(X, "SQL_DIR", tmp_path)
    with pytest.raises(ArtexDistillError, match=r"sql/llm_usage.sql: forbidden column or bad header \(\['select \*'\]\)"):
        X.load_sql("llm_usage")


def test_extract_reads_lines_split_on_lf_only(tmp_path):
    rows = [{"id": 1, "text": "a\u2028b\x85c"}]
    run = F.RecordingRun({"tasks": rows})
    X.extract(tmp_path, run, tables=["tasks"])
    assert X.read_extract(tmp_path, "tasks") == rows


def test_config_refuses_bad_offsets(tmp_path):
    wm = F.CONFIG["worker_map.toml"].replace("offset_max_seconds = 1.0", "offset_max_seconds = -2.0")
    with pytest.raises(ArtexDistillError, match="offset_min_seconds < offset_max_seconds"):
        make_cfg(tmp_path, worker_map=wm)
    assert make_cfg(tmp_path / "ok").offset_max_s == 1.0
