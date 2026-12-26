"""scheduled.py: real child processes, a temporary state directory, no Loci and no Postgres.

Mutations run by hand; each turned the named test red:
  * run_pass: stop at the first failing step                 -> test_a_failed_step_does_not_stop_the_others
  * run_pass: ignore that the warning was logged             -> test_the_warning_is_logged_once_and_a_good_pass_resets
  * run_pass: always record "logged"                         -> test_a_warning_that_failed_is_tried_again
  * warn: ignore the return code                             -> test_warn_reports_whether_windows_took_it
  * _previous: catch only OSError                            -> test_an_odd_health_file_does_not_stop_the_count
  * _save: no retry                                          -> test_the_health_file_is_written_once_the_reader_is_gone
  * run_step: drop ``cwd=ROOT`` / the 400-character cap      -> test_a_step_runs_in_this_checkout_and_its_error_is_cut
  * run_pass: never reset ``fails``                          -> test_the_warning_is_logged_once_and_a_good_pass_resets
  * _lock: always return the file                            -> test_a_second_pass_does_nothing_while_one_runs
  * run_step: ignore the timeout                             -> test_a_step_over_its_time_is_a_failure
  * default_steps: drop ``--write`` from recall or scorecard -> test_default_steps_are_real_subcommands
  * default_steps: recall back to 1800 s                     -> test_the_limits_fit_into_the_hour
  * run_step: pipes instead of files                         -> test_a_child_left_behind_does_not_hold_the_pass
  * _result: no case for scorecard / next-slate              -> test_the_new_steps_leave_their_counts
  * run_pass: warn before saving / save only once            -> the two tests on an unwritable health file
  * main / run_pass: never skip, skip every step           -> test_one_draft_a_day
  * drafted_today: folder without manifest, any day          -> test_a_failed_draft_is_retried, test_one_draft_a_day
  * run_step: let OSError out                                -> test_a_step_without_a_temporary_file_fails_alone
  * _previous: do not catch OverflowError                    -> test_an_odd_health_file_does_not_stop_the_count
  * _worse: no age limit, warn every pass, forget after a failed step, count a failed warning as sent
                                                             -> the tests on an unanswered worse verdict
  * _result: drop unanswered_worse                           -> the tests on an unanswered worse verdict
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time

import pytest

from mlops.artex_distill import cli, next_slate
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
    assert S.run_pass((("a", BAD, 60), ("b", OK, 60)), tmp_path, lambda m: True) == 1
    h = health(tmp_path)
    assert h["steps"] == {"a": {"exit": 3, "error": "no database"}, "b": {"exit": 0, "result": {"stored": 2}}}
    assert (h["ok"], h["failures_in_a_row"], h["last_ok"]) == (False, 1, None)


def test_the_warning_is_logged_once_and_a_good_pass_resets(tmp_path):
    said: list[str] = []
    counts: list[int] = []

    def alert(message):
        said.append(message)
        return True
    for cmd in (OK, BAD, BAD, BAD, BAD, OK, BAD):
        S.run_pass((("recall", cmd, 60),), tmp_path, alert)
        counts.append(health(tmp_path)["failures_in_a_row"])
        if len(counts) == 1:
            good = health(tmp_path)["last_ok"]
    assert counts == [0, 1, 2, 3, 4, 0, 1]
    assert said == [f"ARTEX to Loci ingest failed 3 passes in a row (recall); last ok {good}"]


def test_a_warning_that_failed_is_tried_again(tmp_path):
    answers, said, states = [False, True], [], []
    for _ in range(6):
        S.run_pass((("a", BAD, 60),), tmp_path, lambda m: said.append(m) or answers.pop(0))
        states.append(health(tmp_path)["alert"])
    assert states == [None, None, "failed", "logged", "logged", "logged"]
    assert [m.split(" passes")[0] for m in said] == ["ARTEX to Loci ingest failed 3", "ARTEX to Loci ingest failed 4"]


def test_warn_reports_whether_windows_took_it(monkeypatch):
    calls = []

    def run(code):
        def fake(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, code)
        return fake

    monkeypatch.setattr(S.subprocess, "run", run(0))
    assert S.warn("m") is True
    monkeypatch.setattr(S.subprocess, "run", run(1))
    assert S.warn("m") is False
    assert calls[0] == ["eventcreate", "/T", "WARNING", "/ID", "903", "/L", "APPLICATION", "/SO", "LociOpsLogs",
                        "/D", "m"]


@pytest.mark.parametrize("content", ["null", "[]", '{"failures_in_a_row": "x"}', '{"failures_in_a_row": [1]}', "{",
                                     '{"failures_in_a_row": 1e999}'])
def test_an_odd_health_file_does_not_stop_the_count(tmp_path, content):
    (tmp_path / "artex_ingest_health.json").write_text(content, encoding="utf-8")
    counts = []
    for _ in range(2):
        assert S.run_pass((("a", BAD, 60),), tmp_path, lambda m: True) == 1
        counts.append(health(tmp_path)["failures_in_a_row"])
    assert counts == [1, 2]


def test_the_health_file_is_written_once_the_reader_is_gone(tmp_path, monkeypatch):
    real, tries = os.replace, []

    def busy_twice(a, b):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError("in use")
        real(a, b)

    monkeypatch.setattr(S, "REPLACE_WAIT", 0)
    monkeypatch.setattr(S.os, "replace", busy_twice)
    assert S.run_pass((("a", OK, 60),), tmp_path, lambda m: True) == 0
    assert (len(tries), health(tmp_path)["ok"]) == (3, True)


def test_no_warning_is_sent_when_the_health_file_stays_unwritable(tmp_path, monkeypatch):
    said: list[str] = []

    def one_pass():
        return S.run_pass((("a", BAD, 60),), tmp_path, lambda m: said.append(m) or True)
    assert [one_pass(), one_pass()] == [1, 1]
    tries = []

    def in_use(a, b):
        tries.append(1)
        raise PermissionError("in use")
    monkeypatch.setattr(S, "REPLACE_WAIT", 0)
    with monkeypatch.context() as m:
        m.setattr(S.os, "replace", in_use)
        for _ in range(2):
            with pytest.raises(PermissionError, match="in use"):
                one_pass()
    assert (said, len(tries), health(tmp_path)["failures_in_a_row"]) == ([], 2 * S.REPLACE_TRIES, 2)
    assert one_pass() == 1                                      # writable again: the third failure is reported
    assert (len(said), health(tmp_path)["alert"]) == (1, "logged")


def test_the_state_is_saved_before_the_warning_and_after_it(tmp_path):
    before = []
    for _ in range(3):
        S.run_pass((("a", BAD, 60),), tmp_path, lambda m: before.append(health(tmp_path)) or True)
    (b,) = before
    assert (b["alert"], b["failures_in_a_row"], b["steps"]) == ("pending", 3, {"a": {"exit": 3, "error": "no database"}})
    assert health(tmp_path) == dict(b, alert="logged")


def test_a_child_left_behind_does_not_hold_the_pass():
    child = "import time; time.sleep(8)"
    parent = [sys.executable, "-c", "import subprocess, sys, time\n"
              f"subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(8)"]
    t = time.monotonic()
    assert S.run_step(parent, 1.5) == {"exit": -1, "error": "timed out after 1.5s"}
    assert time.monotonic() - t < 5                             # the child holds the output for 8 seconds


def test_the_new_steps_leave_their_counts():
    def result(out):
        return S.run_step([sys.executable, "-c", f"print({json.dumps(out)!r})"], 60)
    assert result({"loci": {"write": {"open": 1}, "plan": 2}, "warnings": ["w"], "all": 3}) == {
        "exit": 0, "result": {"write": {"open": 1}, "warnings": ["w"]}}
    assert result({"loci": "unreachable", "warnings": []}) == {"exit": 0, "result": None}
    assert result({"dispositions": {"run": 4}, "written": True, "dir": "d", "counts": 9}) == {
        "exit": 0, "result": {"written": True, "dir": "d", "dispositions": {"run": 4}}}


@pytest.fixture
def day(tmp_path, monkeypatch):
    """day(d, content) runs one pass through main() on that day of December; a real child publishes the draft."""
    monkeypatch.setattr(S, "STATE_DIR", tmp_path)

    def one_pass(d, content, code=0):
        monkeypatch.setattr(S, "_today", lambda: dt.date(2026, 12, d))
        child = ("import json, sys; from datetime import datetime; from pathlib import Path; "
                 "from mlops.artex_distill.next_slate import publish; "
                 f"sys.exit({code}) if {code} else print(json.dumps(dict(publish(Path({str(tmp_path / 'next_slate')!r}), "
                 f"{{'x.txt': {content!r}}}, {{}}, datetime(2026, 12, {d})), dispositions={{}})))")
        monkeypatch.setattr(S, "default_steps", lambda data_dir, limit: (
            ("recall", OK, 60), ("next-slate", [sys.executable, "-c", child], 60)))
        assert S.main(["--data-dir", str(tmp_path)]) == (1 if code else 0)
        steps = health(tmp_path)["steps"]
        assert steps["recall"] == {"exit": 0, "result": {"stored": 2}}              # only next-slate is skipped
        return steps["next-slate"]
    return one_pass


SKIPPED = {"exit": 0, "skipped": "drafted today"}


def test_one_draft_a_day(day, tmp_path):
    first = day(21, b"one")
    assert (first["exit"], first["result"]["written"]) == (0, True)
    old = tmp_path / "next_slate" / first["result"]["dir"]
    (old / "manifest.json").write_text("annotated", encoding="utf-8")
    assert day(21, b"two") == SKIPPED
    assert [p.name for p in (tmp_path / "next_slate").iterdir()] == [old.name]
    second = day(22, b"two")
    assert (second["result"]["written"], second["result"]["dir"][:9]) == (True, "20261222_")
    assert day(22, b"three") == SKIPPED
    assert (old / "manifest.json").read_text(encoding="utf-8") == "annotated"
    assert sorted(p.name for p in old.iterdir()) == ["manifest.json", "x.txt"]


def test_a_failed_draft_is_retried(day, tmp_path):
    assert day(21, b"one", code=4) == {"exit": 4, "error": ""}
    name = next_slate.publish(tmp_path / "other", {"x.txt": b"one"}, {}, dt.datetime(2026, 12, 21))["dir"]
    half = tmp_path / "next_slate" / name                       # the name this very content gets
    half.mkdir(parents=True)
    (tmp_path / "next_slate" / ".tmp-abcd1234").mkdir()
    (tmp_path / "next_slate" / ".tmp-abcd1234" / "manifest.json").write_text("{", encoding="utf-8")
    again = day(21, b"one")
    assert (again["result"]["written"], again["result"]["dir"]) == (True, f"{name}-2")
    assert day(21, b"one") == SKIPPED
    assert list(half.iterdir()) == []


def test_a_step_without_a_temporary_file_fails_alone(tmp_path, monkeypatch):
    said, asked, real = [], [], S.tempfile.TemporaryFile

    def alert(message):
        said.append(message)
        return True
    for _ in range(2):
        S.run_pass((("a", BAD, 60),), tmp_path, alert)

    def full_once(*a, **kw):
        asked.append(1)
        if len(asked) == 1:
            raise OSError(28, "No space left on device")
        return real(*a, **kw)
    monkeypatch.setattr(S.tempfile, "TemporaryFile", full_once)
    assert S.run_pass((("a", OK, 60), ("b", OK, 60)), tmp_path, alert) == 1
    h = health(tmp_path)
    assert h["steps"] == {"a": {"exit": -1, "error": "OSError: [Errno 28] No space left on device"},
                          "b": {"exit": 0, "result": {"stored": 2}}}
    assert (len(asked), h["failures_in_a_row"], h["alert"]) == (3, 3, "logged")
    assert said == ["ARTEX to Loci ingest failed 3 passes in a row (a); last ok None"]


def test_the_limits_fit_into_the_hour():
    limits = [limit for _, _, limit in S.default_steps("D:/x", 7)]
    assert limits == [1500, 480, 120, 600, 420]
    assert sum(limits) == 3120                                  # 8 minutes left for the start, saves and the warning


def test_a_step_runs_in_this_checkout_and_its_error_is_cut(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    where = [sys.executable, "-c", "import json, os; print(json.dumps({'write': os.getcwd()}))"]
    assert os.path.samefile(S.run_step(where, 60)["result"], S.ROOT)
    loud = [sys.executable, "-c", "import sys; sys.stderr.write('a' * 500 + 'b' * 400); sys.exit(1)"]
    assert S.run_step(loud, 60) == {"exit": 1, "error": "b" * 400}


def test_a_second_pass_does_nothing_while_one_runs(tmp_path, capsys):
    held = S._lock(tmp_path / "artex_ingest.lock")
    assert held is not None
    assert S.run_pass((("a", BAD, 60),), tmp_path, lambda m: True) == 0
    assert capsys.readouterr().out == "another pass is running\n"
    assert not (tmp_path / "artex_ingest_health.json").exists()
    held.close()
    assert S.run_pass((("a", OK, 60),), tmp_path, lambda m: True) == 0
    assert health(tmp_path)["ok"] is True


def test_a_step_over_its_time_is_a_failure(tmp_path):
    slow = [sys.executable, "-c", "import time; time.sleep(20)"]
    assert S.run_pass((("a", slow, 0.5),), tmp_path, lambda m: True) == 1
    assert health(tmp_path)["steps"] == {"a": {"exit": -1, "error": "timed out after 0.5s"}}


def test_default_steps_are_real_subcommands(monkeypatch):
    got = []
    for name in ("run_recall", "run_ingest", "run_coverage_export"):
        monkeypatch.setattr(cli, name, lambda a, name=name: got.append((name, a)) or 0)
    monkeypatch.setattr(cli.scorecard, "run", lambda a, *rest: got.append(("scorecard", a)) or 0)
    monkeypatch.setattr(cli, "run_next_slate", lambda a, runner: got.append(("next-slate", a)) or {})
    steps = S.default_steps("D:/x", 7)
    assert [cli.main(cmd[3:]) for _, cmd, _ in steps] == [0] * 5
    assert [name for name, _ in got] == ["run_recall", "run_ingest", "run_coverage_export", "scorecard", "next-slate"]
    assert [name for name, _, _ in steps] == ["recall", "ingest", "coverage-export", "scorecard", "next-slate"]
    recall, ingest, export, card, slate = (a for _, a in got)
    assert str(recall.rewrites).replace("\\", "/") == "D:/x/inputs/rewrites"
    assert (recall.write, recall.limit, ingest.write, card.write) == (True, 7, True, True)
    assert [str(a.data_dir).replace("\\", "/") for a in (ingest, export, card, slate)] == ["D:/x"] * 4
    assert (S.ROOT / "mlops" / "artex_distill" / "scheduled.py").is_file()


HOUR = 3600
WORSE = {"build": "beta", "kind": "goal:source:plain", "measure": "tool_errors", "against": "alpha", "filled": 1000.0}
KEY = "beta|goal:source:plain|tool_errors"
SAID = "ARTEX scorecard: 1 worse verdict(s) unanswered for over 48 h: beta tool_errors (goal:source:plain)"


def card(*worse, loci=None, code=0):
    """A scorecard step that prints these unanswered verdicts."""
    out = {"loci": loci or {"write": None}, "warnings": [], "unanswered_worse": list(worse)}
    return [sys.executable, "-c", f"import sys; print({json.dumps(out)!r}); sys.exit({code})"]


def one_pass(d, cmd, age_h, said, answer=True):
    code = S.run_pass((("scorecard", cmd, 60),), d, lambda m: said.append(m) or answer,
                      clock=lambda: 1000.0 + age_h * HOUR)
    return code, health(d)


@pytest.mark.parametrize("age_h, said_want", [(47, []), (48, []), (49, [SAID])])
def test_a_worse_verdict_unanswered_for_over_48_hours_is_warned_about(tmp_path, age_h, said_want):
    said: list[str] = []
    code, h = one_pass(tmp_path, card(WORSE), age_h, said)
    assert (said, code, h["ok"], h["failures_in_a_row"]) == (said_want, 0, True, 0)
    assert h.get("worse_alerted") == ([KEY] if said_want else None)
    assert h["steps"]["scorecard"]["result"] == {"write": None, "warnings": [], "unanswered_worse": [WORSE]}


def test_an_unanswered_verdict_is_warned_about_once(tmp_path):
    said: list[str] = []
    later = dict(WORSE, build="gamma", filled=1000.0 + 10 * HOUR)
    one_pass(tmp_path, card(WORSE, later), 49, said)
    one_pass(tmp_path, card(WORSE, later), 50, said)
    assert said == [SAID]
    one_pass(tmp_path, BAD, 51, said)                           # no result: nothing is known to be answered
    assert health(tmp_path)["worse_alerted"] == [KEY]
    one_pass(tmp_path, card(WORSE, later), 52, said)
    assert said == [SAID]
    _, h = one_pass(tmp_path, card(WORSE, later), 59, said)     # the second one is 49 h old now
    assert said[1:] == ["ARTEX scorecard: 2 worse verdict(s) unanswered for over 48 h: "
                        "beta tool_errors (goal:source:plain); gamma tool_errors (goal:source:plain)"]
    assert h["worse_alerted"] == [KEY, "gamma|goal:source:plain|tool_errors"]
    _, h = one_pass(tmp_path, card(later), 60, said)            # the first was answered
    assert (h["worse_alerted"], len(said)) == (["gamma|goal:source:plain|tool_errors"], 2)
    _, h = one_pass(tmp_path, card(), 61, said)
    assert ("worse_alerted" in h, len(said)) == (False, 2)


def test_a_warning_about_a_verdict_that_failed_is_tried_again(tmp_path):
    said: list[str] = []
    _, h = one_pass(tmp_path, card(WORSE), 49, said, answer=False)
    assert (h["worse_alert"], "worse_alerted" in h) == ("failed", False)
    _, h = one_pass(tmp_path, card(WORSE), 50, said)
    assert (said, h["worse_alerted"], "worse_alert" in h) == ([SAID, SAID], [KEY], False)


def test_a_verdict_is_warned_about_while_loci_is_down(tmp_path):
    said: list[str] = []
    code, h = one_pass(tmp_path, card(WORSE, loci="unreachable", code=2), 49, said)
    assert (code, said, h["failures_in_a_row"], h["worse_alerted"]) == (1, [SAID], 1, [KEY])


@pytest.mark.parametrize("content", ["null", "[]", '{"worse_alerted": 3}', '{"worse_alerted": [3]}', "{"])
def test_an_odd_health_file_does_not_stop_the_verdict_warning(tmp_path, content):
    (tmp_path / "artex_ingest_health.json").write_text(content, encoding="utf-8")
    said: list[str] = []
    assert one_pass(tmp_path, card(WORSE), 49, said)[1]["worse_alerted"] == [KEY]
    assert said == [SAID]
