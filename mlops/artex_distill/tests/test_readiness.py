"""readiness.py: which goals are narrow enough, and why not. Names are synthetic.

Proving mutations (each run on its own, each turned the named test red, each reverted):
  test_each_reason_is_reported_alone
      each of the ten reasons of ``assess`` switched off; _SECOND without ", and"; _ASKED_LIST off; _PARTS off;
      evidence clause not reported; _restates always false; _NEGATIVE matches anything; a "(Cite ...)" clause
      not read as the acceptance.
  test_a_narrow_goal_is_ready
      a second verb without ", and" counts; a file without extension is no file; a symbol does not bound an
      open-ended verb; a numbered name ("K07") does not bound it; a "(Cite ...)" clause not read as the
      acceptance; a question about a tool is an order; "line" + negative restates.
  test_each_reason_is_reported_alone (round 2)
      parentheses with a question dropped; tail after the question mark not read.
  test_a_narrow_goal_is_ready (round 2)
      an evidence clause after the question read as a request; a file name ends the object of an open verb.
  test_each_reason_is_reported_alone (round 5)
      the nouns of the negative clause counted as asked-for evidence.
  test_each_reason_is_reported_alone (round 4)
      "list the" always an evidence clause; evidence only checked when a Negative: label leaves nothing before
      it; apostrophes read as quotes.
  test_each_reason_is_reported_alone (round 3)
      parenthetical requests dropped; report/list not request verbs; no_question before the "(Quote ...)" clause
      is taken out; acceptance_no_evidence off; inconclusive outcomes off.
  test_a_narrow_goal_is_ready (round 3)
      "List the line." read as a request; a literal UNKNOWN or 'unknown' read as inconclusive.
  test_what_counts_as_a_clear_negative
      empty or unverified Negative: clause accepted; unverified words missing; a bare "negative" counts.
  test_a_bare_name_is_the_same_file_as_its_path
      any path folds into a longer one; a bare name folds into one of several paths.
  test_plain_lookup
      a binary counts as text; several questions allowed.
"""
import pytest

from mlops.artex_distill import readiness as R

Q = "Which constant sets the pad length?"
P = "flow/pad.py:PAD_LEN"
A = "Quote the assignment line of PAD_LEN. Negative: PAD_LEN is not defined in the file."


def codes(q=Q, p=P, a=A, staged=None):
    return [c for c, _ in R.assess(q, p, a, staged)]


@pytest.mark.parametrize("q, p, a", [
    (Q, P, A),
    (Q, "images/core.ldr:sw:0001a2b0", "Quote the instruction at sw:0001a2b0. Negative: no store is decoded there."),
    (Q, "carved/part_7:0x40", "Quote the bytes at 0x40. Negative: the bytes differ."),            # no extension
    ("Does the loop exit when the counter is zero and the flag is set?", P, A),
    ("Is the pad covered by a test, or is it undocumented?", P, A),
    ("Do the pad symbols exist and are they loaded?", P, A),
    ("Analyze FUN_0004a0: which register holds the index?", P, A),
    ("How does the job use systemd-run?", P, A),                              # about the target, not an order
    (Q, P, "Quote the line. Negative: no line sets it."),
    ("Analyze the entry path into the K07 dispatcher: which slot is read?", P, A),   # a numbered name bounds it
    (Q + " (Cite the assignment line of PAD_LEN, or say it is not defined.)", P, ""),  # acceptance in parentheses
    ("Analyze pad.py: which value is assigned?", P, A),                      # a file name bounds it
    (Q + " (See the loader.)", P, A),                                         # an aside asks nothing
    (Q + " Quote the line.", P, A),                                           # an evidence clause after the question
    (Q + " List the line.", P, A),
    (Q, P, "Quote the line. Negative: the value is UNKNOWN."),                 # a literal value under test
    (Q, P, "Quote the line. Negative: it reads 'unknown'."),
    (Q, P, "Quote the assignment. Negative: no assignment exists."),            # twin of "No assignment exists."
    (Q, P, "Quote the assignment, or no assignment exists."),
    (Q, P, "If none exists, say so; otherwise quote the assignment."),          # the negative clause ends at ";"
    (Q, P, "The assignment line; none if absent."),                              # a place in its own clause
])
def test_a_narrow_goal_is_ready(q, p, a):
    assert R.assess(q, p, a) == []


@pytest.mark.parametrize("change, code, why", [
    ({"p": ""}, "no_staged_file", "Path names no single file"),
    ({"p": "flow/:PAD_LEN"}, "no_staged_file", "Path names no single file"),
    ({"p": "the pad module"}, "no_staged_file", "Path names no single file"),
    ({"p": "flow/pad.py"}, "no_symbol", "only flow/pad.py is named: add the symbol, address or section"),
    ({"staged": {"flow/other.py"}}, "file_not_staged", "flow/pad.py is not in the staging manifest"),
    ({"a": A + " Compare flow/other.py."}, "several_files", "2 files: flow/pad.py, flow/other.py"),
    ({"q": Q + " Who reads it?"}, "several_questions", "more than one question mark"),
    ({"q": "Which constant sets the pad, and what reads it?"}, "several_questions", 'a second request: "and what"'),
    ({"q": "Which constant sets the pad, and does the loader check it?"}, "several_questions",
     'a second request: ", and does"'),
    ({"q": "Which constant sets the pad; describe its users"}, "several_questions", 'a second request: "; describe"'),
    ({"q": "Report the pad (1) length (2) value"}, "several_questions", "numbered parts"),
    ({"q": Q + " (Who reads it?)"}, "several_questions", "more than one question mark"),
    ({"q": Q + " List all callers."}, "several_questions", 'a request after the question: "List"'),
    ({"q": Q + " List callers."}, "several_questions", 'a request after the question: "List"'),
    ({"q": Q + " Report all callers."}, "several_questions", 'a request after the question: "Report"'),
    ({"q": Q + " (List all callers.)"}, "several_questions", 'a request after the question: "List"'),
    ({"q": "(Quote the assignment line of PAD_LEN, or say it is not defined.) ", "a": ""}, "no_question", "the goal asks nothing but its acceptance"),
    ({"a": "Negative: PAD_LEN is not defined."}, "acceptance_no_evidence",
     "it names no output that answers the question (quote, cite, show ...)"),
    ({"a": "No assignment exists."}, "acceptance_no_evidence",              # an evidence noun inside the negative
     "it names no output that answers the question (quote, cite, show ...)"),
    ({"a": "No setter exists."}, "acceptance_no_evidence",
     "it names no output that answers the question (quote, cite, show ...)"),
    ({"a": "OK. Negative: no setter exists."}, "acceptance_no_evidence",
     "it names no output that answers the question (quote, cite, show ...)"),
    ({"a": "Quote the line. Negative: if it isn't found report unverified or don't answer."}, "acceptance_no_negative",
     "it allows an inconclusive result (unverified, not reached ...): name a definite negative"),
    ({"q": Q + " List the callers."}, "several_questions", 'a request after the question: "List"'),
    ({"q": Q + " (List the callers.)"}, "several_questions", 'a request after the question: "List"'),
    ({"a": "Quote the line or report unverified if not reached."}, "acceptance_no_negative",
     "it allows an inconclusive result (unverified, not reached ...): name a definite negative"),
    ({"q": Q + " Then describe its users."}, "several_questions", 'a request after the question: "describe"'),
    ({"a": A + " Compare flow/vendor/flow/pad.py."}, "several_files", "2 files: flow/pad.py, flow/vendor/flow/pad.py"),
    ({"a": "Quote the line. Negative: none."}, "acceptance_no_negative",
     "the Negative: clause names no result (none, unverified ...)"),
    ({"a": "Quote the line. Negative: unverified."}, "acceptance_no_negative",
     "it allows an inconclusive result (unverified, not reached ...): name a definite negative"),
    ({"a": "Quote a negative integer."}, "acceptance_no_negative",
     'say which result is a clear negative ("Negative: ...")'),
    ({"q": "What are the width, length, and ratio of the frame?"}, "several_questions", "asks for a list of things"),
    ({"q": "Report the pad, including its length and value"}, "several_questions",
     'asks for several parts: "including ... and"'),
    ({"a": ""}, "no_acceptance", "none"),
    ({"a": "", "q": Q + " Quote the line."}, "no_acceptance",
     'none; the question holds an evidence clause that belongs there: "Quote the line."'),
    ({"a": "", "q": Q + " (Cite the assignment line of PAD_LEN.)"}, "acceptance_no_negative",
     'say which result is a clear negative ("Negative: ...")'),
    ({"a": "The constant that sets the pad length is confirmed. Negative: not confirmed"},
     "acceptance_restates_question", "it names no output, place or value the question does not"),
    ({"a": "Quote the assignment line of PAD_LEN."}, "acceptance_no_negative",
     'say which result is a clear negative ("Negative: ...")'),
    ({"q": "Analyze the entry path into the dispatcher: which slot is read?"}, "open_ended_verb",
     '"analyze" of something with no name or address'),
    ({"q": "Analyze the padding of the image"}, "open_ended_verb", '"analyze" of something with no name or address'),
    ({"q": "Determine the role by reviewing the main loop"}, "open_ended_verb",
     '"reviewing" of something with no name or address'),
    ({"q": "Which constant sets the pad? Use systemd-run."}, "mechanism_not_constraint",
     "orders systemd-run; state the constraint instead (bounded memory, CPU or time)"),
    ({"a": A + " Run only grep on it."}, "mechanism_not_constraint",
     "orders grep; state the constraint instead (which output settles the question)"),
])
def test_each_reason_is_reported_alone(change, code, why):
    base = {"q": Q, "p": P, "a": A}
    assert codes(**base, staged={"flow/pad.py"}) == []
    args = {**base, **change}
    assert R.assess(args["q"], args["p"], args["a"], args.get("staged")) == [(code, why)]


def test_a_broad_goal_gets_every_reason_in_order():
    got = R.assess("Analyze the boot path, and what does it load? See boot.c and load.c", "", "")
    assert got == [
        ("no_staged_file", "Path names no single file (the text mentions boot.c, load.c)"),
        ("several_files", "2 files: boot.c, load.c"), ("several_questions", 'a second request: "and what"'),
        ("no_acceptance", "none"), ("open_ended_verb", '"analyze" of something with no name or address')]
    assert [c for c, _ in got] == [c for c in R.CODES if c in dict(got)]


@pytest.mark.parametrize("acceptance, ok", [
    ("Quote it. Otherwise state that it is absent.", True), ("The line, or 'not stated'.", True),
    ("Quote both and say whether they match.", True), ("Quote the line; no such line is the other answer.", True),
    ("Quote the line and the negative examples in the test.", False), ("Quote the declaration line.", False),
    ("Quote it. Negative: PAD_LEN is not defined.", True), ("Quote it. Negative: n/a", False),
    ("Quote it. Negative: -", False), ("Quote it. Negative: inconclusive", False),
    ("Quote it. Negative: not reached.", False), ("Quote a negative offset.", False)])
def test_what_counts_as_a_clear_negative(acceptance, ok):
    assert ("acceptance_no_negative" not in codes(a=acceptance)) is ok


def test_a_bare_name_is_the_same_file_as_its_path():
    assert R.files_named("flow/pad.py and pad.py", "/flow/pad.py:4, app.bin.v5 a.b.c x.pyc") == [
        "flow/pad.py", "app.bin.v5", "a.b.c"]
    assert R.files_named("a/pad.py b/pad.py") == ["a/pad.py", "b/pad.py"]
    assert R.files_named("src/pad.py vendor/src/pad.py") == ["src/pad.py", "vendor/src/pad.py"]   # two paths
    assert R.files_named("pad.py a/pad.py b/pad.py") == ["pad.py", "a/pad.py", "b/pad.py"]       # which one?


@pytest.mark.parametrize("q, p, a, why", [
    (Q, P, "PAD_LEN is 8 (flow/pad.py:12). Negative: PAD_LEN differs.", "the acceptance already names the lines of a text file"),
    ("What is the default pad length?", P, A, "asks for a value or a presence in one text file"),
    ("What is the default pad length?", "img/core.ldr:0x40", "Quote it. Negative: the bytes differ.", ""),              # a binary
    ("How does the loader reject a short pad?", P, A, ""),
    ("What is the default pad length, and who reads it?", P, A, ""),
    (Q, "", "", "")])
def test_plain_lookup(q, p, a, why):
    assert R.plain_lookup(q, p, a) == why
