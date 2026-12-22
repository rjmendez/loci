"""scripts/pr_review_latency.py: hours from PR open to first non-author review.

Only ``subprocess.run`` (the gh call) is replaced, by a recording stub; the module's own logic runs for real.
The script is loaded by path: putting scripts/ on sys.path would let scripts/llm_local.py shadow mcp/llm_local.py.
"""
import importlib.util
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "pr_review_latency.py"
_spec = importlib.util.spec_from_file_location("pr_review_latency", _SCRIPT)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

MARKER = re.compile(P.DEFAULT_MARKER, re.IGNORECASE)
SHA = "b03942fd153e5c95394d61077050ee059efd4a44"


def pr(number, created="2026-12-20T10:00:00Z", author="rjmendez", reviews=(), comments=(), state="OPEN", draft=False):
    return {"number": number, "createdAt": created, "author": {"login": author}, "state": state, "isDraft": draft,
            "reviews": [{"author": {"login": who}, "submittedAt": at} for who, at in reviews],
            "comments": [{"createdAt": at, "body": body} for at, body in comments]}


# --- first_review ---------------------------------------------------------------------------------------------------

def test_formal_review_by_another_login_counts():
    when, kind = P.first_review(pr(1, reviews=[("octocat", "2026-12-20T12:30:00Z")]), MARKER)
    assert (when.isoformat(), kind) == ("2026-12-20T12:30:00+00:00", "review")


def test_formal_review_by_the_author_does_not_count():
    assert P.first_review(pr(1, reviews=[("rjmendez", "2026-12-20T12:30:00Z")]), MARKER) == (None, None)


def test_review_comment_with_the_marker_counts_and_plain_comments_do_not():
    counted = pr(1, comments=[("2026-12-20T11:00:00Z", f"Review at {SHA}: **CHANGES**\n\ndetails")])
    plain = pr(1, comments=[("2026-12-20T11:00:00Z", "looks good to me"),
                            ("2026-12-20T11:05:00Z", "I will review at some point")])
    when, kind = P.first_review(counted, MARKER)
    assert (when.isoformat(), kind) == ("2026-12-20T11:00:00+00:00", "comment")
    assert P.first_review(plain, MARKER) == (None, None)


def test_delta_re_review_marker_counts():
    when, kind = P.first_review(pr(1, comments=[("2026-12-20T13:00:00Z", f"Delta re-review at {SHA}: MERGE")]), MARKER)
    assert (when.isoformat(), kind) == ("2026-12-20T13:00:00+00:00", "comment")


def test_marker_only_matches_the_first_line():
    body = f"thanks\nReview at {SHA}"
    assert P.first_review(pr(1, comments=[("2026-12-20T11:00:00Z", body)]), MARKER) == (None, None)


def test_marker_is_matched_against_the_first_line_alone():
    strict = re.compile(r"^LGTM$", re.IGNORECASE)
    multi = pr(1, comments=[("2026-12-20T11:00:00Z", "LGTM\nbut see the nit below")])
    other_line = pr(1, comments=[("2026-12-20T11:00:00Z", "nit below\nLGTM")])
    assert P.first_review(multi, strict)[1] == "comment"
    assert P.first_review(other_line, strict) == (None, None)


def test_earliest_signal_wins_whichever_kind():
    review_first = pr(1, reviews=[("octocat", "2026-12-20T11:00:00Z")],
                      comments=[("2026-12-20T12:00:00Z", f"Review at {SHA}")])
    comment_first = pr(1, reviews=[("octocat", "2026-12-20T12:00:00Z")],
                       comments=[("2026-12-20T11:00:00Z", f"Review at {SHA}")])
    assert P.first_review(review_first, MARKER)[1] == "review"
    assert P.first_review(comment_first, MARKER)[1] == "comment"


# --- rows and summary -----------------------------------------------------------------------------------------------

def test_hours_are_exact_and_rows_are_newest_first():
    rows = P.latency_rows([
        pr(5, created="2026-12-20T10:00:00Z", reviews=[("octocat", "2026-12-20T12:30:00Z")]),
        pr(9, created="2026-12-20T08:00:00Z", state="MERGED"),
        pr(7, created="2026-12-20T10:00:00Z", draft=True, comments=[("2026-12-21T10:00:00Z", f"Review at {SHA}")]),
    ], MARKER)
    assert rows == [
        {"number": 9, "state": "MERGED", "draft": False, "hours": None, "via": None},
        {"number": 7, "state": "OPEN", "draft": True, "hours": 24.0, "via": "comment"},
        {"number": 5, "state": "OPEN", "draft": False, "hours": 2.5, "via": "review"},
    ]


def test_a_review_stamped_before_the_pr_opened_is_zero_hours_not_negative():
    rows = P.latency_rows([pr(1, created="2026-12-20T10:00:00Z", reviews=[("octocat", "2026-12-20T09:00:00Z")])], MARKER)
    assert rows[0]["hours"] == 0.0


def test_summary_median_of_an_even_count_and_unreviewed_are_exact():
    rows = [{"hours": h} for h in (1.0, 2.0, 3.0, 10.0)] + [{"hours": None}, {"hours": None}]
    assert P.summarize(rows) == {"prs": 6, "reviewed": 4, "unreviewed": 2, "median_hours": 2.5, "max_hours": 10.0}


def test_summary_of_nothing_reviewed_has_no_median():
    assert P.summarize([{"hours": None}]) == {"prs": 1, "reviewed": 0, "unreviewed": 1,
                                              "median_hours": None, "max_hours": None}


def test_render_is_exact():
    rows = P.latency_rows([pr(5, reviews=[("octocat", "2026-12-20T12:30:00Z")]),
                           pr(4, state="MERGED", draft=False)], MARKER)
    text = P.render(rows, P.summarize(rows), "2026-12-22T00:00:00Z", "o/r")
    assert text.split("\n") == [
        "PR review latency, o/r, read 2026-12-22T00:00:00Z",
        "#5     OPEN          2.5 h (review)",
        "#4     MERGED        none",
        "2 PRs; 1 reviewed, 1 none; median 2.5 h, max 2.5 h",
    ]


# --- gh call and main -----------------------------------------------------------------------------------------------

class _Gh:
    def __init__(self, stdout="[]", returncode=0, stderr=""):
        self.calls = []
        self.result = SimpleNamespace(stdout=stdout, returncode=returncode, stderr=stderr)

    def __call__(self, cmd, **kwargs):
        self.calls.append({"cmd": list(cmd), "kwargs": kwargs})
        return self.result


def test_fetch_asks_gh_for_all_states_with_the_needed_fields():
    gh = _Gh(stdout=json.dumps([pr(1)]))
    assert P.fetch("o/r", 12, run=gh) == [pr(1)]
    assert gh.calls[0]["cmd"] == ["gh", "pr", "list", "--repo", "o/r", "--state", "all", "--limit", "12",
                                  "--json", "number,createdAt,author,reviews,comments,state,isDraft"]


def test_fetch_failure_names_the_exit_code_and_stderr():
    with pytest.raises(RuntimeError, match=r"gh pr list failed \(4\): not logged in"):
        P.fetch("o/r", 5, run=_Gh(returncode=4, stderr="not logged in\n"))


def test_main_json_end_to_end(monkeypatch, capsys):
    gh = _Gh(stdout=json.dumps([pr(2, reviews=[("octocat", "2026-12-20T14:00:00Z")]), pr(1)]))
    monkeypatch.setattr(P.subprocess, "run", gh)
    assert P.main(["--repo", "o/r", "--limit", "2", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["repo"] == "o/r"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", out["read_at"])
    assert out["rows"] == [{"number": 2, "state": "OPEN", "draft": False, "hours": 4.0, "via": "review"},
                           {"number": 1, "state": "OPEN", "draft": False, "hours": None, "via": None}]
    assert out["summary"] == {"prs": 2, "reviewed": 1, "unreviewed": 1, "median_hours": 4.0, "max_hours": 4.0}
    assert gh.calls[0]["cmd"][:5] == ["gh", "pr", "list", "--repo", "o/r"]


def test_main_custom_marker_changes_what_counts(monkeypatch, capsys):
    data = [pr(1, comments=[("2026-12-20T11:00:00Z", "LGTM from reviewer-2")])]
    monkeypatch.setattr(P.subprocess, "run", _Gh(stdout=json.dumps(data)))
    assert P.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"][0]["hours"] is None
    monkeypatch.setattr(P.subprocess, "run", _Gh(stdout=json.dumps(data)))
    assert P.main(["--json", "--marker", r"^LGTM"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"][0]["hours"] == 1.0


def test_main_gh_failure_exits_1_with_the_reason(monkeypatch, capsys):
    monkeypatch.setattr(P.subprocess, "run", _Gh(returncode=1, stderr="rate limited"))
    assert P.main([]) == 1
    captured = capsys.readouterr()
    assert captured.err == "gh pr list failed (1): rate limited\n"
    assert captured.out == ""


def test_main_bad_marker_exits_2_before_calling_gh(monkeypatch, capsys):
    gh = _Gh()
    monkeypatch.setattr(P.subprocess, "run", gh)
    assert P.main(["--marker", "("]) == 2
    assert capsys.readouterr().err.startswith("bad --marker: ")
    assert gh.calls == []


def test_main_gh_timeout_exits_1(monkeypatch, capsys):
    def hang(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 120)

    monkeypatch.setattr(P.subprocess, "run", hang)
    assert P.main([]) == 1
    assert "timed out after 120 seconds" in capsys.readouterr().err
