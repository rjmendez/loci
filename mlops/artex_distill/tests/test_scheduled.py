"""scheduled.py: real child processes, a temporary state directory, no Loci and no Postgres.

Mutations run by hand; each turned the named test red:
  * run_pass: stop at the first failing step                 -> test_a_failed_step_does_not_stop_the_others
  * run_pass: alert on ``fails >= ALERT_AFTER``              -> test_the_warning_is_logged_once_and_a_good_pass_resets
  * run_pass: never reset ``fails``                          -> test_the_warning_is_logged_once_and_a_good_pass_resets
  * _lock: always return the file                            -> test_a_second_pass_does_nothing_while_one_runs
  * run_step: ignore the timeout                             -> test_a_step_over_its_time_is_a_failure
  * default_steps: drop ``--write`` from recall              -> test_default_steps_are_real_subcommands
"""
from __future__ import annotations

import json
import sys

from mlops.artex_distill import cli
from mlops.artex_distill import scheduled as S

OK = [sys.executable, "-c", "print('{\"write\": {\"stored\": 2}}')"]
BAD = [sys.executable, "-c", "import sys; sys.stderr.write('no database'); sys.exit(3)"]


def health(d):
    return json.loads((d / "artex_ingest_health.json").read_text(encoding="utf-8"))


def test_a_good_pass_records_each_result(tmp_path):
    said: list[str] = []
    assert S.run_pass((("a", OK, 60), ("b", OK, 60)), tmp_path, said.append) == 0
    h = health(tmp_path)
    assert (h["ok"], h["failures_in_a_row"], h["last_ok"]) == (True, 0, h["started"])
    assert h["steps"] == {"a": {"exit": 0, "result": {"stored": 2}}, "b": {"exit": 0, "result": {"stored": 2}}}
    assert said == []


def test_a_failed_step_does_not_stop_the_others(tmp_path):
    assert S.run_pass((("a", BAD, 60), ("b", OK, 60)), tmp_path, lambda m: None) == 1
    h = health(tmp_path)
    assert h["steps"] == {"a": {"exit": 3, "error": "no database"}, "b": {"exit": 0, "result": {"stored": 2}}}
    assert (h["ok"], h["failures_in_a_row"], h["last_ok"]) == (False, 1, None)


def test_the_warning_is_logged_once_and_a_good_pass_resets(tmp_path):
    said: list[str] = []
    counts = []
    for cmd in (OK, BAD, BAD, BAD, BAD, OK, BAD):
        S.run_pass((("recall", cmd, 60),), tmp_path, said.append)
        counts.append(health(tmp_path)["failures_in_a_row"])
        if len(counts) == 1:
            good = health(tmp_path)["last_ok"]
    assert counts == [0, 1, 2, 3, 4, 0, 1]
    assert said == [f"ARTEX to Loci ingest failed 3 passes in a row (recall); last ok {good}"]


def test_a_second_pass_does_nothing_while_one_runs(tmp_path, capsys):
    held = S._lock(tmp_path / "artex_ingest.lock")
    assert held is not None
    assert S.run_pass((("a", BAD, 60),), tmp_path, lambda m: None) == 0
    assert capsys.readouterr().out == "another pass is running\n"
    assert not (tmp_path / "artex_ingest_health.json").exists()
    held.close()
    assert S.run_pass((("a", OK, 60),), tmp_path, lambda m: None) == 0
    assert health(tmp_path)["ok"] is True


def test_a_step_over_its_time_is_a_failure(tmp_path):
    slow = [sys.executable, "-c", "import time; time.sleep(20)"]
    assert S.run_pass((("a", slow, 0.5),), tmp_path, lambda m: None) == 1
    assert health(tmp_path)["steps"] == {"a": {"exit": -1, "error": "timed out after 0.5s"}}


def test_default_steps_are_real_subcommands(monkeypatch):
    got = []
    for name in ("run_recall", "run_ingest", "run_coverage_export"):
        monkeypatch.setattr(cli, name, lambda a, name=name: got.append((name, a)) or 0)
    steps = S.default_steps("D:/x", 7)
    assert [cli.main(cmd[3:]) for _, cmd, _ in steps] == [0, 0, 0]
    assert [name for name, _ in got] == ["run_recall", "run_ingest", "run_coverage_export"]
    recall, ingest, export = (a for _, a in got)
    assert (recall.write, recall.limit, ingest.write) == (True, 7, True)
    assert [str(a.data_dir).replace("\\", "/") for a in (ingest, export)] == ["D:/x", "D:/x"]
    assert (S.ROOT / "mlops" / "artex_distill" / "scheduled.py").is_file()
