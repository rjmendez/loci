"""teacher month total: the monthly cap must count spend the rotating ledger no longer holds."""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

import backends  # noqa: E402
import teacher as T  # noqa: E402

NOW = datetime(2026, 3, 15, 12, 0, 0).timestamp()
MONTH_START = datetime(2026, 3, 1).timestamp()

TOML = """
[teacher]
enabled = true
monthly_usd_cap = 10.0
daily_usd_cap = 10.0
max_usd_per_call = 0.5
safety_margin_pct = 0
ledger_file = "{ledger}"
month_total_file = "{total}"
[teacher.roles]
judge = "grp-j"
label_a = "grp-a"
[teacher.prices.grp-j]
in_usd_per_mtok = 50.0
out_usd_per_mtok = 200.0
[teacher.prices.grp-a]
in_usd_per_mtok = 50.0
out_usd_per_mtok = 200.0
"""


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith("LOCI_TEACHER_"):
            monkeypatch.delenv(k)
    monkeypatch.setattr(T, "_now", lambda: NOW)
    monkeypatch.setattr(T, "_mono", lambda: 1000.0)
    cfg = tmp_path / "backends.toml"
    ledger = tmp_path / "ledger.jsonl"
    total = tmp_path / "teacher" / "month_total.json"
    cfg.write_text(TOML.format(ledger=ledger.as_posix(), total=total.as_posix()), encoding="utf-8")
    monkeypatch.setattr(backends, "_CONFIG_PATH", str(cfg))
    backends._config_cache_clear()
    T.cache_clear()
    T._reservations.clear()
    T._settling.clear()
    yield {"cfg": cfg, "ledger": ledger, "total": total, "sib": Path(str(ledger) + ".1")}
    T._reservations.clear()
    T._settling.clear()
    T.cache_clear()
    backends._config_cache_clear()


def rows(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for ts, grp, cost in items:
            f.write(json.dumps({"ts": ts, "group": grp, "cost_usd": cost, "ok": True}) + "\n")
    T.cache_clear()


def seed(env, usd=None, last_ts=MONTH_START, month="2026-03", gap=False):
    env["total"].parent.mkdir(exist_ok=True)
    env["total"].write_text(json.dumps({"month": month, "usd_by_group": usd or {}, "last_ts": last_ts, "gap": gap}),
                            encoding="utf-8")
    T.cache_clear()


def stored(env):
    return json.loads(env["total"].read_text(encoding="utf-8"))


class Rec:
    def __init__(self):
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return {"choices": [{"message": {"content": "hi"}}], "response_cost": 0.001}


# ---------------------------------------------------------------- config
def test_month_total_is_on_by_default_under_the_loci_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(backends, "_CONFIG_PATH", str(tmp_path / "absent.toml"))
    backends._config_cache_clear()
    c = T.teacher_config()
    assert c["month_total"] is True
    assert c["month_total_file"] == str(Path("~/.loci/teacher/month_total.json").expanduser())


# ---------------------------------------------------------------- fold
def test_two_folds_over_rotated_files_add_each_row_once(env):
    seed(env)
    rows(env["sib"], [(MONTH_START - 10, "grp-j", 100.0), (MONTH_START + 10, "grp-j", 1.0)])
    rows(env["ledger"], [(MONTH_START + 20, "grp-a", 2.0)])
    first = T.ledger_fold()
    assert (first["ok"], first["added_usd"], first["month_usd"], first["gap"]) == (True, 3.0, 3.0, False)
    assert stored(env) == {"month": "2026-03", "usd_by_group": {"grp-j": 1.0, "grp-a": 2.0},
                           "last_ts": MONTH_START + 20, "gap": False}

    os.replace(env["ledger"], env["sib"])          # the gateway rotates: the row folded above is still readable
    rows(env["ledger"], [(MONTH_START + 30, "grp-j", 4.0), (NOW - 120, "other", 8.0)])
    second = T.ledger_fold()
    assert (second["added_usd"], second["month_usd"], second["gap"]) == (4.0, 7.0, False)
    assert stored(env) == {"month": "2026-03", "usd_by_group": {"grp-j": 5.0, "grp-a": 2.0},
                           "last_ts": NOW - 120, "gap": False}     # an uncounted group advances last_ts too
    third = T.ledger_fold()
    assert (third["added_usd"], third["month_usd"]) == (0.0, 7.0)
    assert T.check("judge", 0.1).month_spent == 7.0


def test_fold_leaves_rows_younger_than_the_lag_and_the_guard_still_counts_them(env):
    seed(env)
    rows(env["ledger"], [(NOW - 120, "grp-j", 1.0), (NOW - 60, "grp-j", 0.25), (NOW - 59, "grp-j", 2.0)])
    out = T.ledger_fold()
    assert (out["added_usd"], out["last_ts"]) == (1.25, NOW - 60)
    assert T.check("judge", 0.1).month_spent == 3.25


def test_guard_adds_only_the_rows_newer_than_the_stored_total(env):
    seed(env, usd={"grp-j": 9.0}, last_ts=MONTH_START + 20)
    rows(env["ledger"], [(MONTH_START + 20, "grp-j", 9.0), (MONTH_START + 30, "grp-a", 0.5),
                         (MONTH_START + 40, "other", 7.0)])
    led = T.read_ledger()
    assert (led.month, led.total_source) == (9.5, "month_total")
    assert led.by_group_month == {"grp-j": 9.0, "grp-a": 0.5}


def test_corrupt_ledger_is_not_folded_and_a_tolerated_one_is(env, monkeypatch):
    seed(env)
    rows(env["ledger"], [(MONTH_START + 10, "grp-j", 1.0)])
    with open(env["ledger"], "a", encoding="utf-8") as f:
        f.write("torn line\n")
    before = env["total"].read_bytes()
    out = T.ledger_fold()
    assert (out["ok"], out["reason"]) == (False, "ledger_corrupt")
    assert env["total"].read_bytes() == before
    monkeypatch.setenv("LOCI_TEACHER_MAX_BAD_LINES", "1")
    assert T.ledger_fold()["month_usd"] == 1.0


def test_fold_with_no_counted_groups_keeps_last_ts(env):
    seed(env)
    rows(env["ledger"], [(MONTH_START + 10, "grp-j", 1.0)])
    text = env["cfg"].read_text(encoding="utf-8")
    env["cfg"].write_text(text.replace('judge = "grp-j"\nlabel_a = "grp-a"\n', ""), encoding="utf-8")
    backends._config_cache_clear()
    before = env["total"].read_bytes()
    out = T.ledger_fold()
    assert (out["ok"], out["reason"]) == (False, "no_counted_groups")
    assert env["total"].read_bytes() == before
    env["cfg"].write_text(text, encoding="utf-8")
    backends._config_cache_clear()
    assert T.ledger_fold()["added_usd"] == 1.0


_HOLD = """
import sys
sys.path.insert(0, sys.argv[1])
import teacher
with teacher._total_lock(sys.argv[2]):
    print("held", flush=True)
    sys.stdin.readline()
"""


def test_fold_waits_for_another_process_holding_the_lock(env, monkeypatch):
    seed(env)
    rows(env["ledger"], [(MONTH_START + 10, "grp-j", 1.0)])
    monkeypatch.setattr(T, "LOCK_TIMEOUT_S", 0.3)
    holder = subprocess.Popen([sys.executable, "-c", _HOLD, str(_MCP_DIR), str(env["total"])],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        out = T.ledger_fold()
        assert (out["ok"], out["reason"]) == (False, "ledger_total_locked")
        assert stored(env)["usd_by_group"] == {}
    finally:
        holder.communicate("\n", timeout=30)
    assert T.ledger_fold()["month_usd"] == 1.0


# ---------------------------------------------------------------- gap
# A real ledger reaches back past the month start; without this row nothing shows the month's first rows are held.
ANCHOR = (MONTH_START - 10, "grp-j", 100.0)


def _fold_then_lose_history(env):
    seed(env)
    rows(env["sib"], [ANCHOR, (MONTH_START + 10, "grp-j", 1.0)])
    rows(env["ledger"], [(MONTH_START + 20, "grp-j", 2.0)])
    first = T.ledger_fold()
    assert (first["month_usd"], first["gap"]) == (3.0, False)
    env["sib"].unlink()                            # two rotations: rows written after the fold are gone
    rows(env["ledger"], [(NOW - 500, "grp-j", 0.5)])


def test_lost_rows_refuse_until_acknowledged_with_the_missing_amount(env):
    _fold_then_lose_history(env)
    d = T.check("judge", 0.1)                      # seen by the guard before any further fold
    assert (d.allowed, d.reason) == (False, "ledger_gap")
    assert T.status()["gap"] is True
    folded = T.ledger_fold()
    assert (folded["ok"], folded["gap"], folded["month_usd"]) == (True, True, 3.5)
    d = T.check("judge", 0.1)                      # last_ts has moved on; the stored flag still refuses
    assert (d.allowed, d.reason) == (False, "ledger_gap")
    assert T.ledger_fold()["gap"] is True

    ack = T.ledger_ack(2.0)
    assert (ack["ok"], ack["added_usd"], ack["month_usd"], ack["gap"]) == (True, 2.0, 5.5, False)
    assert stored(env)["usd_by_group"] == {"grp-j": 3.5, "(ack)": 2.0}
    d = T.check("judge", 0.1)
    assert (d.allowed, d.reason, d.month_spent) == (True, "ok", 5.5)


def test_dropping_already_folded_history_is_not_a_gap(env):
    seed(env)
    rows(env["sib"], [ANCHOR, (MONTH_START + 10, "grp-j", 1.0)])
    rows(env["ledger"], [(MONTH_START + 20, "grp-j", 2.0)])
    T.ledger_fold()
    env["sib"].unlink()                            # the row at last_ts is still the oldest one held
    d = T.check("judge", 0.1)
    assert (d.allowed, d.reason, d.month_spent) == (True, "ok", 3.0)
    assert T.ledger_fold()["gap"] is False


def test_a_stray_zero_ts_row_does_not_hide_lost_rows(env):
    seed(env, last_ts=MONTH_START + 20)
    rows(env["ledger"], [(NOW - 500, "grp-j", 0.5), (0, "grp-j", 0.0), (NOW - 400, "grp-j", 0.5)])
    assert T.check("judge", 0.1).reason == "ledger_gap"


def test_every_ack_adds_its_amount(env):
    seed(env, usd={"grp-j": 1.0})
    rows(env["ledger"], [(MONTH_START, "grp-j", 0.0)])
    first = T.ledger_ack(2.0)
    assert (first["added_usd"], first["month_usd"]) == (2.0, 3.0)
    second = T.ledger_ack(0.5)
    assert (second["added_usd"], second["month_usd"]) == (0.5, 3.5)
    assert stored(env)["usd_by_group"] == {"grp-j": 1.0, "(ack)": 2.5}
    assert T.check("judge", 0.1).month_spent == 3.5


def test_ack_refuses_a_bad_amount_and_leaves_the_gap(env):
    seed(env, gap=True)
    rows(env["ledger"], [(MONTH_START, "grp-j", 0.0)])
    before = env["total"].read_bytes()
    out = T.ledger_ack(-1.0)
    assert (out["ok"], out["reason"]) == (False, "bad_amount")
    assert env["total"].read_bytes() == before
    assert T.ledger_ack(0.0)["gap"] is False


# ---------------------------------------------------------------- cap
def test_monthly_cap_counts_folded_history_the_ledger_no_longer_holds(env, monkeypatch):
    seed(env)
    rows(env["sib"], [ANCHOR, (MONTH_START + 10, "grp-j", 9.5)])
    rows(env["ledger"], [(MONTH_START + 20, "grp-j", 0.25)])
    assert T.ledger_fold()["gap"] is False
    env["sib"].unlink()
    T.cache_clear()
    d = T.check("judge", 0.26)
    assert (d.allowed, d.reason, d.month_spent) == (False, "over_monthly_cap", 9.75)
    d = T.check("judge", 0.25)                     # exactly the cap is still allowed
    assert (d.allowed, d.reason) == (True, "ok")
    monkeypatch.setenv("LOCI_TEACHER_MONTH_TOTAL", "0")
    d = T.check("judge", 0.26)                     # the old scan sees only what is left in the files
    assert (d.allowed, d.reason, d.month_spent) == (True, "ok", 0.25)
    assert T.status()["month_total_source"] == "ledger_scan"


def test_flag_off_needs_no_total_file(env, monkeypatch):
    rows(env["ledger"], [(MONTH_START + 10, "grp-j", 1.5)])
    assert T.check("judge", 0.1).reason == "ledger_total_missing"
    monkeypatch.setenv("LOCI_TEACHER_MONTH_TOTAL", "0")
    d = T.check("judge", 0.1)
    assert (d.allowed, d.reason, d.month_spent) == (True, "ok", 1.5)


# ---------------------------------------------------------------- missing / unreadable
def test_missing_total_refuses_and_only_init_creates_it(env):
    rows(env["ledger"], [(NOW - 500, "grp-j", 0.5)])
    rec = Rec()
    out = T.teacher_call("judge", "q", 10, "t", transport=rec)
    assert (out["ok"], out["reason"], rec.calls) == (False, "ledger_total_missing", [])
    assert T.reserve("judge", 0.1).reservation == 0 and T._reservations == {}
    for result in (T.ledger_fold(), T.ledger_ack(1.0)):
        assert (result["ok"], result["reason"]) == (False, "ledger_total_missing")
    assert not env["total"].exists()
    s = T.status()
    assert (s["month_total_source"], s["gap"], s["spent"]["month_usd"]) == ("missing", False, 0.5)

    assert T.ledger_init(0.5)["ok"] is True
    out = T.teacher_call("judge", "q", 10, "t", transport=rec)
    assert (out["ok"], out["reason"], len(rec.calls)) == (True, "ok", 1)
    assert T.status()["month_total_source"] == "month_total"


@pytest.mark.parametrize("content", [
    "not json",
    "[]",
    '{"month": "2026-03", "usd_by_group": {"grp-j": -1}, "last_ts": 1, "gap": false}',
    '{"month": "2026-03", "usd_by_group": {}, "last_ts": 1, "gap": "no"}',
    '{"month": "2026-04", "usd_by_group": {}, "last_ts": 1, "gap": false}',     # the clock went back
])
def test_unusable_total_refuses_and_is_left_alone(env, content):
    rows(env["ledger"], [(MONTH_START, "grp-j", 0.5)])
    seed(env)
    assert T.check("judge", 0.1).reason == "ok"
    env["total"].write_text(content, encoding="utf-8")
    T.cache_clear()
    assert T.check("judge", 0.1).reason == "ledger_total_unreadable"
    assert T.ledger_fold()["reason"] == "ledger_total_unreadable"
    assert env["total"].read_text(encoding="utf-8") == content


# ---------------------------------------------------------------- month rollover
def test_new_month_resets_the_total_and_keeps_the_new_rows(env):
    seed(env, usd={"grp-j": 9.9}, last_ts=MONTH_START - 100, month="2026-02", gap=True)
    rows(env["sib"], [(MONTH_START - 100, "grp-j", 1.0)])
    rows(env["ledger"], [(MONTH_START + 5, "grp-j", 0.5), (NOW - 30, "grp-a", 0.25)])
    d = T.check("judge", 0.1)
    assert (d.allowed, d.reason, d.month_spent) == (True, "ok", 0.75)
    out = T.ledger_fold()
    assert (out["month"], out["month_usd"], out["gap"]) == ("2026-03", 0.5, False)
    assert stored(env) == {"month": "2026-03", "usd_by_group": {"grp-j": 0.5},
                           "last_ts": MONTH_START + 5, "gap": False}
    assert T.check("judge", 0.1).month_spent == 0.75


def test_new_month_with_its_first_rows_gone_is_a_gap(env):
    seed(env, usd={"grp-j": 9.9}, last_ts=MONTH_START - 100, month="2026-02")
    rows(env["ledger"], [(MONTH_START + 500, "grp-j", 0.5)])     # nothing held reaches back to the month start
    assert T.check("judge", 0.1).reason == "ledger_gap"
    out = T.ledger_fold()
    assert (out["month"], out["month_usd"], out["gap"]) == ("2026-03", 0.5, True)


# ---------------------------------------------------------------- init / CLI
def test_init_seeds_once_and_does_not_count_the_existing_rows_again(env):
    rows(env["sib"], [(MONTH_START + 10, "grp-j", 1.0)])
    rows(env["ledger"], [(NOW - 500, "grp-j", 2.0), (NOW - 400, "other", 9.0)])
    out = T.ledger_init(3.5)
    assert (out["ok"], out["month_usd"]) == (True, 3.5)
    assert stored(env) == {"month": "2026-03", "usd_by_group": {"(init)": 3.5}, "last_ts": NOW - 400, "gap": False}
    before = env["total"].read_bytes()
    again = T.ledger_init(0.0)
    assert (again["ok"], again["reason"]) == (False, "ledger_total_exists")
    assert env["total"].read_bytes() == before
    assert T.ledger_fold()["added_usd"] == 0.0
    assert T.check("judge", 0.1).month_spent == 3.5


def test_init_does_not_start_from_a_future_stamped_row(env, monkeypatch):
    held = [(NOW - 500, "grp-j", 0.5), (NOW + 20 * 86400, "other", 1.0)]
    rows(env["ledger"], held)
    assert T.ledger_init(0.0)["ok"] is True
    assert stored(env)["last_ts"] == NOW
    rows(env["ledger"], held + [(NOW + 10, "grp-j", 9.0)])     # spent after init
    monkeypatch.setattr(T, "_now", lambda: NOW + 3600)
    d = T.check("judge", 0.1)
    assert (d.month_spent, d.day_spent, d.reason) == (9.0, 9.5, "ok")
    out = T.ledger_fold()
    assert (out["added_usd"], out["month_usd"], out["gap"]) == (9.0, 9.0, False)


def test_init_needs_a_ledger_row_to_start_from(env):
    out = T.ledger_init(1.0)
    assert (out["ok"], out["reason"]) == (False, "ledger_missing")
    assert not env["total"].exists()


def test_cli_init_fold_ack_and_usage(env, capsys):
    rows(env["ledger"], [(NOW - 500, "grp-j", 0.5)])

    def run(*argv):
        code = T.main(list(argv))
        text = capsys.readouterr().out
        return code, json.loads(text) if text else None

    code, out = run("ledger-init", "--month-usd", "2.5")
    assert (code, out["month_usd"]) == (0, 2.5)
    code, out = run("ledger-init", "--month-usd", "1")
    assert (code, out["reason"]) == (1, "ledger_total_exists")
    code, out = run("ledger-fold")
    assert (code, out["added_usd"]) == (0, 0.0)
    code, out = run("ledger-ack", "--add-usd", "0.75")
    assert (code, out["month_usd"]) == (0, 3.25)
    code, out = run("ledger-ack", "--add-usd", "lots")
    assert (code, out["reason"]) == (1, "bad_amount")
    assert run("ledger-ack", "--add-usd") == (2, None)
    assert run("ledger-init", "--add-usd", "1") == (2, None)
    assert sum(stored(env)["usd_by_group"].values()) == 3.25
