"""Recurring structured errors become one owned gap with a verified lifecycle; item rows are off by default.

Real transcripts, the real seed/tick/finding_resolve and a real temporary store. Faked: the Qdrant upsert and the
Mnemosyne write (recording), and the ledger's clock.
"""
import json
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import server

# Real time: finding_resolve stamps `fixed_at` itself, and transcript times are placed around it.
NOW = datetime.now(timezone.utc).replace(microsecond=0)
BOOM = "widget exploded with code 7"
BOOM_CANON = "widget exploded with code <n>"


class Loop:
    def __init__(self, tmp_path, monkeypatch):
        self.memory = tmp_path / "loci" / "memory-sessions"
        self.memory.mkdir(parents=True)
        self.claude = tmp_path / "claude"
        self.copilot = tmp_path / "copilot"
        self.hermes = tmp_path / "hermes"
        for root in (self.claude, self.copilot, self.hermes):
            root.mkdir()
        self.ledger_path = self.memory.parent / "instrumentation" / "reflection_signatures.json"
        self.now = NOW
        self.indexed: list[tuple[str, str]] = []
        self.files = 0
        monkeypatch.setattr(server, "MEMORY_DIR", self.memory)
        monkeypatch.setattr(server, "REFLECTION_STATE_FILE", self.memory / "_reflection-loop" / "state.json")
        monkeypatch.setenv("LOCI_REFLECT_CLAUDE_ROOTS", str(self.claude))
        monkeypatch.setenv("LOCI_REFLECT_COPILOT_ROOTS", str(self.copilot))
        monkeypatch.setenv("LOCI_REFLECT_HERMES_ROOTS", str(self.hermes))
        monkeypatch.delenv("LOCI_REFLECTION_GAPS", raising=False)
        monkeypatch.delenv("LOCI_REFLECTION_STORE_LOW_SIGNAL", raising=False)
        monkeypatch.setattr(server, "_reflection_now", lambda: self.now)
        monkeypatch.setattr(server, "_qdrant_upsert",
                            lambda finding_id, text, finding: self.indexed.append((finding_id, text)) or True)
        monkeypatch.setattr(server, "_mnemo_remember", lambda text, **_kw: True)

    # ---- fixtures ----
    def _write(self, path: Path, lines: list[str], when: datetime) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.utime(path, (when.timestamp(), when.timestamp()))
        return path

    def transcript(self, session, errors=(), tools=(), when=None, prose=None, ok_result=None) -> Path:
        """One Claude transcript: a failed call per (tool, message) in ``errors``, a clean one per ``tools``."""
        when = when or self.now
        stamp = when.isoformat().replace("+00:00", "Z")
        events = []

        def call(number, tool, content, failed):
            events.append({"type": "assistant", "sessionId": session, "timestamp": stamp, "message": {
                "role": "assistant", "content": [{"type": "tool_use", "id": f"u{number}", "name": tool}]}})
            events.append({"type": "user", "sessionId": session, "timestamp": stamp, "message": {
                "role": "user", "content": [{"type": "tool_result", "tool_use_id": f"u{number}",
                                             "is_error": failed, "content": content}]}})

        for tool, message in errors:
            call(len(events), tool, message, True)
        for tool in tools:
            call(len(events), tool, ok_result or "done", False)
        if prose or not events:
            events.append({"type": "assistant", "sessionId": session, "timestamp": stamp, "message": {
                "role": "assistant", "content": [{"type": "text", "text": prose or "all fine"}]}})
        self.files += 1
        return self._write(self.claude / "proj" / f"f{self.files:03d}.jsonl",
                           [json.dumps(e) for e in events], when)

    def log(self, path: str, lines: list[str]) -> Path:
        return self._write(self.copilot / "logs" / path if path.startswith("process-")
                           else self.hermes / "logs" / path, lines, self.now)

    # ---- the loop ----
    def seed(self) -> dict:
        return json.loads(server.reflection_loop_seed(investigation_id="t-inv"))

    def tick(self, **kw) -> dict:
        kw.setdefault("max_items", 20)
        return json.loads(server.reflection_loop_tick(**kw))

    def run(self, **kw) -> dict:
        self.seed()
        return self.tick(**kw)

    def failing(self, sessions, message=BOOM, tool="Bash", when=None, **kw) -> dict:
        for session in sessions:
            self.transcript(session, errors=[(tool, message)], when=when)
        return self.run(**kw)

    def clean(self, sessions, tool="Bash", when=None) -> dict:
        for session in sessions:
            self.transcript(session, tools=[tool], when=when)
        return self.run()

    # ---- reading what was written ----
    def rows(self, investigation="t-inv") -> list[dict]:
        path = self.memory / investigation / "findings.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def gaps(self) -> list[dict]:
        return self.rows("loci-loop-gaps")

    def ledger(self) -> dict:
        return json.loads(self.ledger_path.read_text(encoding="utf-8"))

    def entry(self) -> dict:
        (only,) = self.ledger()["signatures"].values()
        return only

    def state(self) -> dict:
        return server._load_reflection_state()

    def resolve(self, resolution, finding_id=None):
        out = json.loads(server.finding_resolve("loci-loop-gaps", finding_id or self.entry()["gap_finding_id"],
                                                resolution))
        assert out["resolved"] is True

    def fixed_gap(self):
        """Three failing sessions, the gap they open, resolved as fixed."""
        assert self.failing(["a", "b", "c"])["reflection_gaps"]["opened"] == 1
        self.resolve("fixed")


@pytest.fixture
def loop(tmp_path, monkeypatch):
    return Loop(tmp_path, monkeypatch)


def day(offset: float) -> datetime:
    return NOW + timedelta(days=offset)


# ---- item rows ----

def test_a_default_tick_stores_no_item_rows_yet_marks_processed_and_a_reseed_does_not_requeue(loop):
    path = loop.transcript("a", errors=[("Bash", BOOM)])
    out = loop.run()

    assert (out["processed_items"], out["findings_written"], out["remaining_queue"]) == (1, 0, 0)
    assert loop.rows() == []
    assert list(loop.state()["processed"]) == [f"claude_code_event|{path}"]
    again = loop.seed()
    assert (again["queued_added"], again["queue_size"]) == (0, 0)
    assert again["per_source"]["claude"]["skipped_duplicate"] == 1


def test_store_item_rows_restores_the_item_and_batch_rows(loop):
    loop.transcript("a", errors=[("Bash", BOOM)])
    out = loop.run(store_item_rows=True)

    assert out["findings_written"] == 2
    assert [(r["record_type"], r["source"]) for r in loop.rows()] == [
        ("observed", "reflection_loop_tick"), ("inferred", "reflection_loop_tick")]


def test_a_preview_still_marks_nothing_and_touches_no_ledger_even_when_rows_are_asked_for(loop):
    loop.transcript("a", errors=[("Bash", BOOM)])
    out = loop.run(store_item_findings=False, store_item_rows=True)

    assert out["reflection_gaps"] == {"status": "preview", "opened": 0}
    assert (out["findings_written"], loop.rows(), loop.state()["processed"]) == (0, [], {})
    assert not loop.ledger_path.exists()
    assert loop.seed()["queued_added"] == 1


@pytest.mark.parametrize("store_item_rows, expected", [
    (False, []),
    (True, [("observed", "batched-low-signal"), ("gap", "dropped-item")]),
])
def test_the_low_signal_batch_and_the_requeue_gap_are_item_rows(loop, monkeypatch, store_item_rows, expected):
    monkeypatch.setenv("LOCI_REFLECTION_STORE_LOW_SIGNAL", "1")
    loop.transcript("a")
    gone = loop.transcript("b")
    loop.seed()
    gone.unlink()
    out = loop.tick(store_item_rows=store_item_rows)

    assert out["findings_written"] == len(expected)
    assert [(r["record_type"], tag) for r in loop.rows()
            for tag in r["tags"] if tag in ("batched-low-signal", "dropped-item")] == expected
    assert len(loop.rows()) == len(expected)
    assert loop.state()["stats"]["low_signal"]["files"] == 1


@pytest.mark.parametrize("store_item_rows, calls", [(False, 0), (True, 1)])
def test_llm_triage_is_spent_only_on_a_row_that_is_stored(loop, monkeypatch, store_item_rows, calls):
    spent = []
    monkeypatch.setattr(server, "_reflection_llm_triage_metadata", lambda *a: spent.append(a))
    loop.transcript("a", errors=[("Bash", BOOM)])
    loop.run(store_item_rows=store_item_rows, enable_llm_triage=True)
    assert len(spent) == calls


# ---- what counts ----

def test_prose_and_successful_results_saying_error_make_no_signature(loop):
    loop.transcript("a", tools=["Bash"], ok_result="ERROR: 0 found",
                    prose="ERROR handling: the error was an exception and the run failed")
    out = loop.run()

    assert loop.state()["stats"]["errors_seen"] == 1          # the old keyword counter does count it
    assert out["reflection_gaps"]["status"] == "ok"
    assert loop.ledger()["signatures"] == {}


def test_a_failed_tool_result_makes_one_signature_under_its_tool(loop):
    loop.transcript("a", errors=[("Bash", BOOM)], prose="that was an error")
    loop.run()

    entry = loop.entry()
    assert (entry["tool_or_source"], entry["canon"], entry["hits"], entry["state"]) == (
        "tool:Bash", BOOM_CANON, 1, "none")
    assert entry["first_ts"] == NOW.isoformat()
    assert len(entry["sessions"]) == 1


def test_permission_denials_and_harness_guards_are_not_errors(loop):
    loop.transcript("a", errors=[("Bash", "Permission for this action has been denied."),
                                 ("Read", "File has not been read yet"),
                                 ("Edit", "string not found in file")])
    loop.run()

    assert [(e["tool_or_source"], e["canon"]) for e in loop.ledger()["signatures"].values()] == [
        ("tool:Edit", "string not found in file")]


# Notices copied from real Claude Code tool results, as the harness writes them.
HARNESS_NOTICES = (
    "[Tool call interrupted: the session ended before this call's result was recorded, so its outcome is unknown. "
    "Check whether it took effect before relying on it or running it again.]",
    "[Tool call not completed: your task was stopped. The call may have run in part or in full. Run it again only "
    "if a later message tells you to continue.]",
    "Claude Code did not run this command: it is too long to hand to the shell on Windows in one piece, and it does "
    "not fit when sent in pieces either. Save it as a script file outside /tmp, with the Write tool for example, "
    "then run that file with a short command.",
    "This is not a judgement against Bash. Repeat the identical Bash call once now; it will be reviewed with the "
    "repository it runs in. (The server-side auto mode classifier was not told about that repository, so that "
    "review does not count.)",
)


@pytest.mark.parametrize("notice", HARNESS_NOTICES)
def test_a_harness_notice_is_not_an_error_and_the_failure_beside_it_is(loop, notice):
    loop.transcript("a", errors=[("Bash", notice), ("Bash", BOOM)])
    loop.run()

    assert [(e["tool_or_source"], e["canon"], e["hits"]) for e in loop.ledger()["signatures"].values()] == [
        ("tool:Bash", BOOM_CANON, 1)]
    assert loop.state()["stats"]["errors_seen"] == 1          # the notice is not counted as an error either


NO_OUTPUT_NOTICE = ("(Bash returned no output. A program that `timeout` stops can lose what it has printed but not "
                    "yet written out. `python -u` writes at once.)")


def test_a_no_output_notice_names_no_failure(loop):
    loop.transcript("a", errors=[("Bash", f"Exit code 124\n\n\n{NO_OUTPUT_NOTICE}")])
    loop.run()

    assert loop.ledger()["signatures"] == {}


@pytest.mark.parametrize("line", [
    "(PowerShell error: no output file was created)",
    "(PowerShell returned no output. Expected JSON.)",
])
def test_a_diagnostic_that_only_mentions_no_output_is_still_a_failure(loop, line):
    loop.transcript("a", errors=[("PowerShell", f"Exit code 1\n{line}")])
    loop.run()

    assert loop.entry()["canon"] == line.lower()


def test_output_printed_beside_a_no_output_notice_still_names_the_failure(loop):
    loop.transcript("a", errors=[("Bash", f"Exit code 124\n\n{NO_OUTPUT_NOTICE}\n{BOOM}")])
    loop.run()

    assert loop.entry()["canon"] == BOOM_CANON


def test_only_level_labelled_log_records_count(loop):
    loop.log("process-1.log", [
        "2026-01-01T00:00:00.000Z [INFO] 0 errors, the error handler ran",
        "the run failed with an exception",
        "Error: not a log level",
        f"{NOW.isoformat()} [ERROR] disk 3 is gone",
    ])
    loop.run()

    entry = loop.entry()
    assert (entry["tool_or_source"], entry["canon"], entry["hits"]) == (
        "log:copilot:process_log", "error disk <n> is gone", 1)


def test_hermes_records_count_by_level_and_one_install_is_one_session(loop):
    stamp = NOW.astimezone().strftime("%Y-%m-%d %H:%M:%S,000")
    loop.log("errors.log", [f"{stamp} ERROR agent: boom", f"{stamp} INFO agent: ERROR rate 0", "ERROR unstamped"])
    loop.log("errors.log.1", [f"{stamp} ERROR agent: boom"])
    loop.log("agent.log", [f"{stamp} WARNING agent: boom"])
    loop.log("gateway.log", [f"{stamp} ERROR agent: boom"])
    loop.run()

    found = sorted((e["tool_or_source"], e["canon"], e["hits"], len(e["sessions"]))
                   for e in loop.ledger()["signatures"].values())
    assert found == [("log:hermes:errors.log", "error agent: boom", 2, 1),
                     ("log:hermes:gateway.log", "error agent: boom", 1, 1)]
    assert loop.gaps() == []


def test_copilot_tool_failures_count_and_its_successes_do_not(loop):
    for name in ("s1", "s2", "s3"):
        events = [
            {"type": "tool.execution_start", "data": {"toolName": "powershell", "toolCallId": "c1"}},
            {"type": "tool.execution_complete", "data": {"toolCallId": "c1", "success": False,
                                                         "error": {"message": "no such cmdlet"}}},
            {"type": "tool.execution_complete", "data": {"toolCallId": "c1", "success": True}},
        ]
        loop._write(loop.copilot / "session-state" / name / "events.jsonl",
                    [json.dumps(e) for e in events], NOW)
    loop.run()

    entry = loop.entry()
    assert (entry["tool_or_source"], entry["canon"], entry["hits"], len(entry["sessions"]), entry["state"]) == (
        "tool:powershell", "no such cmdlet", 3, 3, "open")


def test_a_credential_in_an_error_reaches_neither_the_ledger_nor_the_gap(loop):
    loop.failing(["a", "b", "c"], message="login refused password=FAKEPASSWORDVALUE1")

    assert loop.entry()["canon"] == "login refused password=<redacted>"
    assert "fakepasswordvalue" not in loop.ledger_path.read_text().lower()
    (gap,) = loop.gaps()
    assert "login" not in gap["text"]


# ---- the line a shell failure is named by ----

def test_different_failures_behind_exit_code_lines_open_no_gap(loop):
    for session, message in (("a", "Exit code 1\nfatal: not a git repository"),
                             ("b", "Exit code 2\nls: no such file"),
                             ("c", "Exit code 127\nfoo: command not found")):
        loop.transcript(session, errors=[("Bash", message)])
    out = loop.run()

    assert (out["reflection_gaps"]["opened"], loop.gaps()) == (0, [])
    assert sorted((e["canon"], len(e["sessions"])) for e in loop.ledger()["signatures"].values()) == [
        ("fatal: not a git repository", 1), ("foo: command not found", 1), ("ls: no such file", 1)]


def test_the_same_failure_behind_different_exit_codes_opens_one_gap(loop):
    for session, code in (("a", 1), ("b", 2), ("c", 128)):
        loop.transcript(session, errors=[("Bash", f"Exit code {code}\nfatal: not a git repository")])
    out = loop.run()

    assert out["reflection_gaps"]["opened"] == 1
    assert len(loop.gaps()) == 1
    assert (loop.entry()["canon"], len(loop.entry()["sessions"])) == ("fatal: not a git repository", 3)


@pytest.mark.parametrize("message", [
    "Exit code 1",
    "Exit code 1\n\n",
    "Exit code 1\n(Bash returned no output)",
    "Exit code 2\ntotal 48\ndrwxr-xr-x 1 u g 0 Dec 26 01:00 .\n-rw-r--r-- 1 u g 9 Dec 26 01:00 a.txt",
    "Exit code 1\n12\n2026-12-26T01:00:00",
    "Exit code 1\nTraceback (most recent call last):\n  File \"a.py\", line 1, in <module>",
])
def test_a_failure_that_names_nothing_is_not_counted_towards_a_gap(loop, message):
    out = loop.failing(["a", "b", "c"], message=message)

    assert loop.state()["stats"]["errors_seen"] == 3          # still an error to the keyword counter
    assert out["reflection_gaps"]["opened"] == 0
    assert loop.ledger()["signatures"] == {}


_LONG_FRAMES = "".join(f'  File "m{i}.py", line {i}, in f\n    call()\n    ^^^^^^\n' for i in range(40))


@pytest.mark.parametrize("message, canon", [
    ('Exit code 1\nTraceback (most recent call last):\n  File "a.py", line 1\nKeyError: \'x\'', "keyerror: 'x'"),
    ("Traceback (most recent call last):\n" + _LONG_FRAMES + "OSError: device gone\n", "oserror: device gone"),
    ("Exit code 2\ntotal 0\ndrwxr-xr-x 1 u g 0 Dec 26 01:00 .\nls: cannot access 'b'", "ls: cannot access 'b'"),
    ("Exit code 1\n42\nmake: *** [all] Error", "make: *** [all] error"),
])
def test_headers_frames_and_listings_are_passed_over_for_the_line_that_names_the_failure(loop, message, canon):
    loop.failing(["a", "b", "c"], message=message)

    assert (loop.entry()["canon"], loop.entry()["state"], len(loop.gaps())) == (canon, "open", 1)


# ---- opening a gap ----

def test_two_sessions_open_nothing_and_the_third_opens_exactly_one_gap(loop):
    out = loop.failing(["a", "b"])
    assert (out["reflection_gaps"]["opened"], loop.gaps()) == (0, [])

    out = loop.failing(["c"])
    key = loop.entry()["key"]
    today = NOW.date().isoformat()
    assert out["reflection_gaps"] == {"status": "ok", "opened": 1,
                                      "counts": {"open": 1, "regressed": 0, "verified_quiet": 0, "unobserved": 0}}
    (gap,) = loop.gaps()
    assert gap["text"] == (f"Recurring error signature sig-{key}: 3 distinct sessions within 14 days, 3 hits, "
                           f"first seen {today}, last seen {today}.")
    assert (gap["record_type"], gap["source"], gap["resolution"], gap["tags"]) == (
        "gap", "reflection_signature_gap", "open", ["recurring-signature", f"sig-{key}"])
    assert gap["evidence_provenance_tier"] == "deterministic_derived"
    assert gap["metadata"]["signature_key"] == key and gap["metadata"]["sessions"] == 3
    assert loop.indexed == [(gap["id"], gap["text"])]
    assert (loop.entry()["state"], loop.entry()["gap_finding_id"]) == ("open", gap["id"])
    assert loop.ledger()["counts"]["open"] == 1
    assert loop.rows() == []

    out = loop.failing(["d"])
    assert (out["reflection_gaps"]["opened"], len(loop.gaps()), len(loop.entry()["sessions"])) == (0, 1, 4)


def test_the_same_session_three_times_is_one_session(loop):
    out = loop.failing(["a", "a", "a"])

    assert out["processed_items"] == 3
    assert (loop.entry()["hits"], len(loop.entry()["sessions"]), loop.entry()["state"]) == (3, 1, "none")
    assert loop.gaps() == []


@pytest.mark.parametrize("age_days, opened", [(13.9, 1), (14.1, 0)])
def test_the_third_session_must_fall_inside_14_days(loop, age_days, opened):
    loop.failing(["old"], when=day(-age_days))
    loop.failing(["a", "b"])
    assert len(loop.gaps()) == opened


def test_an_old_sighting_adds_no_hit_or_date_to_the_gap(loop):
    for session in ("a", "b", "c"):
        loop.transcript(session, errors=[("Bash", BOOM)])
    loop.transcript("old", errors=[("Bash", BOOM)], when=day(-20))      # scanned after the recent ones
    loop.run()

    (gap,) = loop.gaps()
    today = NOW.date().isoformat()
    assert f"3 distinct sessions within 14 days, 3 hits, first seen {today}," in gap["text"]


def test_a_sighting_older_than_the_window_is_forgotten(loop):
    loop.failing(["a", "b"])
    loop.now = day(15)
    loop.clean(["c"])
    assert loop.ledger()["signatures"] == {}


# ---- bounds ----

def many(loop, count):
    errors = [("Bash", f"failure kind {chr(ord('a') + i)}") for i in range(count)]
    for session in ("a", "b", "c"):
        loop.transcript(session, errors=errors)
    return loop.run()


def test_at_most_three_gaps_a_tick(loop):
    assert many(loop, 4)["reflection_gaps"]["opened"] == 3
    assert len(loop.gaps()) == 3
    assert loop.clean(["d"])["reflection_gaps"]["opened"] == 1
    assert len(loop.gaps()) == 4


def test_at_most_ten_gaps_a_day(loop):
    opened = [many(loop, 12)["reflection_gaps"]["opened"]]
    opened += [loop.clean([f"x{i}"])["reflection_gaps"]["opened"] for i in range(4)]
    assert opened == [3, 3, 3, 1, 0]
    assert loop.ledger()["opened_by_day"] == {NOW.date().isoformat(): 10}

    loop.now = day(1)
    assert loop.clean(["y"])["reflection_gaps"]["opened"] == 2
    assert len(loop.gaps()) == 12


@pytest.mark.parametrize("already_open, opened", [(49, 1), (50, 0)])
def test_at_most_fifty_open_gaps(loop, already_open, opened):
    signatures = {f"k{i}": {"key": f"k{i}", "canon": "x", "tool_or_source": "tool:X", "first_ts": NOW.isoformat(),
                            "last_ts": NOW.isoformat(), "sessions": {}, "hits": 3, "state": "open",
                            "gap_finding_id": f"g{i}", "fixed_at": None, "observed_sessions": [],
                            "regressed_sessions": []} for i in range(already_open)}
    loop.ledger_path.parent.mkdir(parents=True)
    loop.ledger_path.write_text(json.dumps({"version": 1, "opened_by_day": {}, "signatures": signatures}))

    assert loop.failing(["a", "b", "c"])["reflection_gaps"]["opened"] == opened
    assert len(loop.gaps()) == opened


def test_the_ledger_bound_drops_the_oldest_sighting_and_never_a_gap(loop, monkeypatch):
    assert server.REFLECTION_LEDGER_MAX == 2000
    monkeypatch.setattr(server, "REFLECTION_LEDGER_MAX", 2)
    loop.failing(["a", "b", "c"], message="has a gap", when=day(-3))
    loop.failing(["d"], message="oldest sighting", when=day(-2))
    loop.failing(["e"], message="newest sighting", when=day(-1))

    assert sorted(e["canon"] for e in loop.ledger()["signatures"].values()) == ["has a gap", "newest sighting"]


# ---- a later gap that cannot be written ----

def break_the_gap_lock_after_one_gap(loop, monkeypatch, error) -> dict:
    """The real lock, except that ``loci-loop-gaps`` raises ``error`` once one gap is on disk."""
    real = server._locked_file
    broken = {"on": True}

    @contextmanager
    def locked(path, *args, **kwargs):
        if broken["on"] and (path.parent.name, path.name) == ("loci-loop-gaps", ".lock") and loop.gaps():
            raise error
        with real(path, *args, **kwargs) as handle:
            yield handle

    monkeypatch.setattr(server, "_locked_file", locked)
    return broken


def test_a_busy_lock_on_the_second_gap_keeps_the_first_tracked_and_writes_it_once(loop, monkeypatch):
    busy = server.StoreBusyError(loop.memory / "loci-loop-gaps" / ".lock", timeout_s=1, operation="exclusive")
    broken = break_the_gap_lock_after_one_gap(loop, monkeypatch, busy)
    out = many(loop, 2)

    assert (out["reflection_gaps"]["status"], out["reflection_gaps"]["opened"]) == ("ok", 1)
    assert sorted(e["state"] for e in loop.ledger()["signatures"].values()) == ["none", "open"]

    broken["on"] = False
    assert loop.clean(["d"])["reflection_gaps"]["opened"] == 1
    gaps, entries = loop.gaps(), loop.ledger()["signatures"].values()
    assert (len(gaps), len({gap["tags"][1] for gap in gaps})) == (2, 2)
    assert sorted(e["gap_finding_id"] for e in entries) == sorted(gap["id"] for gap in gaps)
    assert [e["hits"] for e in entries] == [3, 3]
    assert loop.ledger()["opened_by_day"] == {NOW.date().isoformat(): 2}


def test_each_gap_is_in_the_ledger_before_the_next_one_is_tried(loop, monkeypatch):
    broken = break_the_gap_lock_after_one_gap(loop, monkeypatch, OSError("lock file gone"))
    with pytest.raises(OSError, match="lock file gone"):
        many(loop, 2)

    (first,) = loop.gaps()
    assert [e["gap_finding_id"] for e in loop.ledger()["signatures"].values()
            if e["state"] == "open"] == [first["id"]]
    assert loop.ledger()["opened_by_day"] == {NOW.date().isoformat(): 1}

    broken["on"] = False
    assert loop.tick()["reflection_gaps"]["opened"] == 1
    assert len({gap["tags"][1] for gap in loop.gaps()}) == len(loop.gaps()) == 2


def test_a_gap_that_was_not_committed_is_not_recorded_as_open(loop, monkeypatch):
    real, gone = server._ensure_investigation_exists, {"on": True}

    def ensure(investigation_id, **kwargs):
        if not (gone["on"] and investigation_id == "loci-loop-gaps"):
            real(investigation_id, **kwargs)

    monkeypatch.setattr(server, "_ensure_investigation_exists", ensure)
    out = loop.failing(["a", "b", "c"])

    assert (out["reflection_gaps"]["opened"], loop.gaps(), loop.indexed) == (0, [], [])
    assert (loop.entry()["state"], loop.entry()["gap_finding_id"]) == ("none", None)

    gone["on"] = False
    assert loop.clean(["d"])["reflection_gaps"]["opened"] == 1
    assert loop.entry()["gap_finding_id"] == loop.gaps()[0]["id"]


# ---- lifecycle ----

@pytest.mark.parametrize("resolution", ["wontfix", "intentional"])
def test_wontfix_stays_closed_however_often_it_recurs(loop, resolution):
    loop.failing(["a", "b", "c"])
    loop.resolve(resolution)
    loop.now = day(3)
    loop.failing(["d", "e", "f"], when=day(2))

    assert (loop.entry()["state"], len(loop.gaps())) == ("wontfix", 1)


def test_a_reopened_gap_is_open_again(loop):
    loop.fixed_gap()
    loop.clean(["d"])
    assert loop.entry()["state"] == "fixed"
    loop.resolve("open")
    loop.clean(["e"])

    assert (loop.entry()["state"], loop.entry()["fixed_at"], loop.ledger()["counts"]["open"]) == ("open", None, 1)


def test_a_third_session_after_the_fix_regresses_and_owes_a_new_gap(loop):
    loop.fixed_gap()
    first = loop.entry()["gap_finding_id"]
    loop.now = day(3)
    loop.failing(["d", "e"], when=day(2))
    assert (loop.entry()["state"], len(loop.gaps())) == ("fixed", 1)

    out = loop.failing(["f"], when=day(2))
    key = loop.entry()["key"]
    assert out["reflection_gaps"]["opened"] == 1
    assert out["reflection_gaps"]["counts"] == {"open": 0, "regressed": 1, "verified_quiet": 0, "unobserved": 0}
    _, second = loop.gaps()
    assert second["tags"] == ["recurring-signature", f"sig-{key}", "regressed"]
    assert second["text"] == (
        f"Regressed error signature sig-{key}: 3 distinct sessions since it was marked fixed on "
        f"{loop.entry()['fixed_at'][:10]}, 6 hits, first seen {NOW.date().isoformat()}, "
        f"last seen {day(2).date().isoformat()}.")
    assert (loop.entry()["state"], loop.entry()["gap_finding_id"]) == ("regressed", second["id"])
    assert second["id"] != first

    loop.resolve("fixed")
    loop.clean(["g"], when=day(2))
    assert (loop.entry()["state"], loop.entry()["regressed_sessions"]) == ("fixed", [])


def test_a_regression_blocked_by_a_bound_stays_owed_and_the_old_fix_does_not_close_it(loop, monkeypatch):
    loop.fixed_gap()
    loop.now = day(3)
    monkeypatch.setattr(server, "REFLECTION_GAPS_PER_DAY", 0)
    loop.failing(["d", "e", "f"], when=day(2))
    assert (loop.entry()["state"], loop.entry()["gap_finding_id"], len(loop.gaps())) == ("regressed", None, 1)

    monkeypatch.setattr(server, "REFLECTION_GAPS_PER_DAY", 10)
    loop.clean(["g"], when=day(2))
    assert (loop.entry()["state"], len(loop.gaps())) == ("regressed", 2)


@pytest.mark.parametrize("after_hours, state", [(23, "fixed"), (25, "regressed")])
def test_sessions_within_a_day_of_the_fix_do_not_count(loop, after_hours, state):
    loop.fixed_gap()
    loop.now = day(3)
    loop.failing(["d", "e", "f"], when=NOW + timedelta(hours=after_hours))
    assert loop.entry()["state"] == state


def test_nineteen_clean_sessions_are_not_enough_and_the_twentieth_is(loop):
    loop.fixed_gap()
    loop.now = day(3)
    loop.clean([f"c{i:02d}" for i in range(19)], when=day(2))
    assert (loop.entry()["state"], len(loop.entry()["observed_sessions"])) == ("fixed", 19)

    out = loop.clean(["c19"], when=day(2))
    assert (loop.entry()["state"], len(loop.entry()["observed_sessions"])) == ("verified_quiet", 20)
    assert out["reflection_gaps"]["counts"]["verified_quiet"] == 1


def test_only_distinct_sessions_that_used_the_tool_after_the_fix_are_observed(loop):
    loop.fixed_gap()
    loop.now = day(3)
    loop.clean([f"other{i}" for i in range(5)], tool="Read", when=day(2))
    loop.clean([f"early{i}" for i in range(5)], when=NOW)
    loop.clean(["same", "same", "same"], when=day(2))

    assert len(loop.entry()["observed_sessions"]) == 1


def test_a_session_that_failed_is_never_also_a_clean_one(loop):
    loop.fixed_gap()
    loop.now = day(3)
    loop.transcript("d", tools=["Bash"], when=day(2))
    loop.run()
    assert len(loop.entry()["observed_sessions"]) == 1

    loop.failing(["d"], when=day(2))
    loop.clean(["d"], when=day(2))
    assert (loop.entry()["observed_sessions"], len(loop.entry()["regressed_sessions"])) == ([], 1)


def test_one_recurrence_keeps_twenty_clean_sessions_from_reading_as_quiet(loop):
    loop.fixed_gap()
    loop.now = day(3)
    loop.failing(["d"], when=day(2))
    loop.clean([f"c{i:02d}" for i in range(20)], when=day(2))
    assert loop.entry()["state"] == "fixed"


@pytest.mark.parametrize("age_days, state", [(27.9, "fixed"), (28.1, "unobserved")])
def test_nineteen_clean_sessions_after_28_days_is_unobserved_not_quiet(loop, age_days, state):
    loop.fixed_gap()
    loop.now = day(3)
    loop.clean([f"c{i:02d}" for i in range(19)], when=day(2))
    loop.now = day(age_days)
    loop.clean(["read"], tool="Read", when=day(2))

    assert loop.entry()["state"] == state
    assert loop.ledger()["counts"]["unobserved"] == int(state == "unobserved")


@pytest.mark.parametrize("clean, settled", [(20, "verified_quiet"), (0, "unobserved")])
def test_a_quiet_or_unobserved_signature_can_still_regress(loop, clean, settled):
    loop.fixed_gap()
    loop.now = day(30)
    loop.clean([f"c{i:02d}" for i in range(clean)] or ["read"], tool="Bash" if clean else "Read", when=day(2))
    assert loop.entry()["state"] == settled

    loop.failing(["d", "e", "f"], when=day(29))
    assert (loop.entry()["state"], len(loop.gaps())) == ("regressed", 2)


# ---- failure and off switches ----

@pytest.mark.parametrize("content", [
    "{not json", "[]", '{"signatures": {"k": 1}, "opened_by_day": {}}',
    '{"signatures": {"k": {"state": "none", "sessions": {}}}, "opened_by_day": {}}',
])
def test_an_unreadable_ledger_stores_nothing_and_says_so(loop, content):
    loop.ledger_path.parent.mkdir(parents=True)
    loop.ledger_path.write_text(content)
    for session in ("a", "b", "c"):
        loop.transcript(session, errors=[("Bash", BOOM)])
    out = loop.run(store_item_rows=True)

    assert out["reflection_gaps"] == {"status": "ledger_unreadable", "opened": 0}
    assert (out["processed_items"], out["findings_written"], out["remaining_queue"]) == (0, 0, 3)
    assert "nothing was stored" in out["message"]
    assert (loop.rows(), loop.gaps(), loop.indexed) == ([], [], [])
    assert (len(loop.state()["queue"]), loop.state()["processed"]) == (3, {})
    assert loop.ledger_path.read_text() == content

    loop.ledger_path.unlink()
    out = loop.tick()
    assert (out["processed_items"], out["reflection_gaps"]["opened"]) == (3, 1)


def test_a_ledger_that_cannot_be_written_opens_no_gap_and_keeps_the_queue(loop, monkeypatch):
    real_write = server._atomic_write_text

    def write(path, data):
        if path == loop.ledger_path:
            raise OSError("ledger disk full")
        real_write(path, data)

    monkeypatch.setattr(server, "_atomic_write_text", write)
    for session in ("a", "b", "c"):
        loop.transcript(session, errors=[("Bash", BOOM)])
    loop.seed()

    with pytest.raises(OSError, match="ledger disk full"):
        loop.tick()
    assert (loop.gaps(), len(loop.state()["queue"])) == ([], 3)


@pytest.mark.parametrize("value, status, gaps", [("0", "disabled", 0), ("1", "ok", 1)])
def test_loci_reflection_gaps_switches_the_ledger_off(loop, monkeypatch, value, status, gaps):
    monkeypatch.setenv("LOCI_REFLECTION_GAPS", value)
    out = loop.failing(["a", "b", "c"])

    assert out["reflection_gaps"]["status"] == status
    assert (len(loop.gaps()), loop.ledger_path.exists()) == (gaps, bool(gaps))
    assert len(loop.state()["processed"]) == 3


# ---- requeue limits ----

def test_an_item_gets_three_attempts_and_a_reseed_does_not_start_it_again(loop):
    assert (server.REFLECTION_MAX_ATTEMPTS, server.REFLECTION_QUEUE_MAX) == (3, 5000)
    path = loop.transcript("a")
    loop.seed()
    path.unlink()

    loop.tick(store_item_findings=False)                       # a preview is not an attempt
    assert [item.get("attempts") for item in loop.state()["queue"]] == [None]
    seen = []
    for _ in range(3):
        written = loop.tick(store_item_rows=True)["findings_written"]
        seen.append(([item["attempts"] for item in loop.state()["queue"]], written))

    assert seen == [([1], 1), ([2], 1), ([], 0)]
    assert loop.state()["processed"][f"claude_code_event|{path}"]["abandoned_after_attempts"] == 3
    assert loop.state()["stats"]["items_abandoned"] == 1
    loop.transcript("a2")
    path.write_text("{}\n")
    assert loop.seed()["queued_added"] == 1                     # the new file, not the abandoned one


@pytest.mark.parametrize("cap, queued", [(3, 3), (2, 2)])
def test_nothing_is_requeued_past_the_queue_cap(loop, monkeypatch, cap, queued):
    paths = [loop.transcript(name) for name in ("a", "b", "c")]
    loop.seed()
    for path in paths:
        path.unlink()
    monkeypatch.setattr(server, "REFLECTION_QUEUE_MAX", cap)
    loop.tick(max_items=1)

    assert len(loop.state()["queue"]) == queued
    assert loop.state()["processed"] == {}
    assert loop.state()["stats"].get("requeue_over_cap", 0) == 3 - queued
