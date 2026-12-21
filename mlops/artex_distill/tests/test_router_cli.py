"""The router subcommand: stdout is the manifest only; SpendLogs is optional and its DSN never printed."""
import hashlib
import json

from mlops.artex_distill import cli
from mlops.artex_distill.fixtures import MARKER
from mlops.artex_distill.router import fixtures as RF
from mlops.artex_distill.router import policy
from mlops.artex_distill.router import sources as SRC

DSN = f"postgresql://reader:pw{MARKER}secret@db.example.invalid:5433/litellm"


def _args(fx, *extra):
    a = ["router", "--data-dir", str(fx.data_dir), "--run-id", "r1", "--ledger", str(fx.inputs.ledger),
         "--governor-audit", str(fx.inputs.governor), "--pinned-repo", str(fx.inputs.pinned),
         "--coverage", str(fx.root / "no_coverage.jsonl"), "--config-dir", str(fx.config_dir), "--timeout", "30"]
    for s in fx.inputs.shadows:
        a += ["--shadow", str(s)]
    return a + list(extra)


class RecordingConnector:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, dsn, sql, timeout_s):
        self.calls.append((dsn, sql, timeout_s))
        return self.results.pop(0)


def test_stdout_no_fixture_text(tmp_path, monkeypatch, capsys):
    fx = RF.build(tmp_path)
    monkeypatch.setattr(cli, "subprocess_runner", fx.runner)
    assert cli.main(_args(fx, "--replay-plan")) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert MARKER not in out
    run = fx.data_dir / "runs" / "r1" / "router"
    m = json.loads(out)
    assert m == json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert m["accounting"]["candidates"] == {"router_call": 13}
    assert m["spendlogs"] == "unavailable:not_requested"
    assert sorted(m["sources"]["absent"]) == ["coverage"]
    assert [c[1] for c in fx.runner.calls] == ["tasks", "activity", "exploration_nodes", "exploration_edges",
                                               "llm_usage_router", "llm_context"]
    snap_file = m["snapshot"]["file"]
    snap = json.loads((run / snap_file).read_text(encoding="utf-8"))
    assert snap_file == f"policy_snapshot_{snap['sha256'][:8]}.json"
    assert policy.verify_snapshot(snap) == snap["sha256"] == m["snapshot"]["sha256"]
    for rel, v in m["files"].items():
        assert hashlib.sha256((run / rel).read_bytes()).hexdigest() == v["sha256"]
    for name in ("dataset.jsonl", "join_report.json", "eval_report.json", "deploy_note.md", "policy_table.json",
                 "replay_plan.jsonl"):
        assert MARKER not in (run / name).read_text(encoding="utf-8")


def test_spendlogs_unavailable_reported(tmp_path, monkeypatch, capsys):
    fx = RF.build(tmp_path)
    monkeypatch.setattr(cli, "subprocess_runner", fx.runner)
    conn = RecordingConnector([SRC.SpendResult(None, "refused")])
    monkeypatch.setattr(SRC, "psql_connector", conn)
    monkeypatch.setenv("FX_SPENDLOGS_DSN", DSN)
    assert cli.main(_args(fx, "--spendlogs-env", "FX_SPENDLOGS_DSN")) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["spendlogs"] == "unavailable:refused"
    assert conn.calls == [(DSN, SRC.SUPERUSER_SQL, 30.0)]
    for text in (out, err):
        assert DSN not in text and "secret" not in text and MARKER not in text


def test_spendlogs_twin_available_reports_crosscheck(tmp_path, monkeypatch, capsys):
    fx = RF.build(tmp_path)
    monkeypatch.setattr(cli, "subprocess_runner", fx.runner)
    conn = RecordingConnector([
        SRC.SpendResult([{"rolsuper": False}], None),
        SRC.SpendResult([{"litellm_call_id": "L1", "model_group": "medium-tier", "prompt_tokens": 1000,
                          "completion_tokens": 50},
                         {"litellm_call_id": "L2", "model_group": "medium-tier", "prompt_tokens": 2501,
                          "completion_tokens": 60}], None)])
    monkeypatch.setattr(SRC, "psql_connector", conn)
    monkeypatch.setenv("FX_SPENDLOGS_DSN", DSN)
    assert cli.main(_args(fx, "--spendlogs-env", "FX_SPENDLOGS_DSN")) == 0
    m = json.loads(capsys.readouterr().out)
    assert m["spendlogs"] == "available"
    assert m["spendlogs_crosscheck"] == {"spendlogs_rows": 2, "ledger_rows_found": 2, "disagree": 1}
    assert [c[1] for c in conn.calls] == [SRC.SUPERUSER_SQL, SRC.SPENDLOGS_SQL]


def test_spendlogs_superuser_is_refused(tmp_path, monkeypatch):
    conn = RecordingConnector([SRC.SpendResult([{"rolsuper": True}], None)])
    monkeypatch.setenv("FX_SPENDLOGS_DSN", DSN)
    assert SRC.spendlogs("FX_SPENDLOGS_DSN", conn, 5.0) == ("unavailable:superuser", [])
    assert [c[1] for c in conn.calls] == [SRC.SUPERUSER_SQL]       # the SpendLogs SELECT never ran


def test_spendlogs_absent_env_never_connects(monkeypatch):
    conn = RecordingConnector([])
    monkeypatch.delenv("FX_SPENDLOGS_DSN", raising=False)
    assert SRC.spendlogs("FX_SPENDLOGS_DSN", conn, 5.0) == ("unavailable:absent", [])
    assert conn.calls == []


def test_existing_router_dir_is_refused(tmp_path, monkeypatch, capsys):
    fx = RF.build(tmp_path)
    monkeypatch.setattr(cli, "subprocess_runner", fx.runner)
    assert cli.main(_args(fx)) == 0
    capsys.readouterr()
    fx.runner.calls.clear()
    assert cli.main(_args(fx)) == 2
    assert capsys.readouterr().err == "artex_distill: run dir already exists: runs/r1/router\n"
    assert fx.runner.calls == []
