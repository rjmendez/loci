"""CLI: stdout is the manifest and nothing else; exit codes 0 / 1 / 2."""
import json
import re

from mlops.artex_distill import cli
from mlops.artex_distill import fixtures as F


def _args(fx, run_id="r1"):
    a = ["export", "--data-dir", str(fx.data_dir), "--run-id", run_id, "--coverage", str(fx.inputs.coverage),
         "--ledger", str(fx.inputs.ledger), "--pinned-repo", str(fx.inputs.pinned_repo),
         "--config-dir", str(fx.config_dir), "--timeout", "30"]
    for r in fx.inputs.registries:
        a += ["--registry", str(r)]
    for s in fx.inputs.slates:
        a += ["--slate", str(s)]
    return a


def _fixture_texts():
    t = F.artex_tables()
    texts = [F.GOAL_TEXT_MET, F.GOAL_TEXT_OPEN, F.QUESTION_D1]
    texts += [a["detail"] for a in t["activity"]] + [r["text"] for r in t["provider_text"]]
    texts += [r["question"] for rows in F.registry_rows().values() for r in rows]
    texts += [r["decision_text"] for r in F.ledger_rows()]
    return texts


def test_export_prints_only_the_manifest(tmp_path, monkeypatch, capsys):
    fx = F.build_fixture(tmp_path)
    monkeypatch.setattr(cli, "subprocess_runner", fx.runner)
    assert cli.main(_args(fx)) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert json.loads(out) == json.loads((fx.data_dir / "runs" / "r1" / "manifest.json").read_text(encoding="utf-8"))
    assert F.MARKER not in out
    for text in _fixture_texts():
        assert text not in out
    assert [c[2] for c in fx.runner.calls] == [30.0] * 10
    assert fx.runner.calls[0][0][2] == "Debian"


def test_gate_hold_exits_1_and_still_prints_aggregates(tmp_path, monkeypatch, capsys):
    fx = F.build_fixture(tmp_path)
    F.write_config(fx.config_dir, {"splits.toml": F.CONFIG["splits.toml"].replace("coverage_triage = 1",
                                                                                 "coverage_triage = 50")})
    monkeypatch.setattr(cli, "subprocess_runner", fx.runner)
    assert cli.main(_args(fx)) == 1
    m = json.loads(capsys.readouterr().out)
    assert m["gate"] == {"ready": False, "reasons": ["coverage_triage: 1 test rows, need 50"]}


def test_input_errors_exit_2_without_row_text(tmp_path, monkeypatch, capsys):
    fx = F.build_fixture(tmp_path)
    fx.runner.fail = {"activity": 1}
    monkeypatch.setattr(cli, "subprocess_runner", fx.runner)
    assert cli.main(_args(fx)) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err == "artex_distill: extract activity: psql exit 1 (24 bytes on stderr, not shown)\n"
    # an existing run dir is refused before anything is extracted
    fx.runner.fail, fx.runner.calls = {}, []
    assert cli.main(_args(fx)) == 2
    assert capsys.readouterr().err == "artex_distill: run dir already exists: runs/r1\n"
    assert fx.runner.calls == []


def test_unexpected_exception_message_is_withheld(tmp_path, monkeypatch, capsys):
    fx = F.build_fixture(tmp_path)

    def boom(*a, **k):
        raise KeyError(f"{F.MARKER} secret row value")
    monkeypatch.setattr(cli, "run_export", boom)
    assert cli.main(_args(fx)) == 2
    err = capsys.readouterr().err
    assert re.fullmatch(r"artex_distill: internal error KeyError at test_cli\.py:\d+ \(message withheld\)\n", err)
    assert F.MARKER not in err


def test_check_passes_on_fixtures(capsys):
    assert cli.main(["--check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["check"] == "pass" and out["problems"] == []
    assert out["mutation"]["cases"] == 16
    assert F.MARKER not in json.dumps(out)
