# artex_distill: goals, slates and staging for ARTEX

Zero-LLM tools around ARTEX: SELECT-only extracts, recall into Loci, the scorecard, and `next-slate`, which turns
goals left open or weakly proven into a draft slate for a person to review. Nothing here submits a goal to ARTEX.
stdout carries counts and hashes only; text goes into files under the data dir.

## When earlier evidence can close a goal

An unchanged file alone cannot satisfy a revised criterion. Keep the original
`acceptance_id` with each finding and the current `acceptance` with the goal.
The ID is `v1:` plus SHA-256 of the trimmed, single-line UTF-8 criterion. Case,
punctuation and internal whitespace are significant. An editor changing the
criterion must leave the historical ID alone. Missing, placeholder, malformed,
ambiguous or different criteria require review. A stable claim key never
overrides that check. The triage input records only the match result.

Ingest v4 reads the historical goal text and checks the registry criterion
when present. Never backfill old findings from a newer slate. Preview changes
before writing because the ingest key has changed. Older coverage without an
ID remains useful for reference and cannot auto-close a goal with this gate.
Update consumers before regenerating coverage. Check the gate digest on each
consumer, including standalone copies. N-numbered rewrite requests stay out
of submitted goals. The gate is a reuse check, not independent verification
that the underlying evidence was sufficient.

Run the acceptance and mutation fixtures before rollout. For each changed
criterion, hold the artifact fixed and require review. Pair it with an
unchanged positive control. Track false closures, missing criteria and
unparsed goal IDs separately.

## Which tool for which work

| Work | Tool |
|---|---|
| Running or decoding untrusted files (binaries, images, a staged source tree) in isolation | ARTEX |
| Combining or checking results that are already recorded: comparing two answers, judging a proof, writing narrower goals | an ordinary agent session with shared grounding (Loci), reading the recorded facts |
| A plain lookup: one value, constant or line from one text file | a script (`grep`, `sed -n`) |

`next-slate` marks a goal `PLAIN LOOKUP` when a script could answer it: a text file plus a value or presence
question, or an acceptance that already cites the lines. The mark is advice only, and the goal is still proposed.

## Narrow goals

A goal is ready when it asks one question about one staged file, at one place in it (`Path: file:symbol` or
`file:address`), and its acceptance says which output answers the question and which result is a clear negative.
`readiness.py` checks this with text rules only and gives every reason a goal falls short:

| Code | Meaning |
|---|---|
| no_question | there is no question, also once a `(Quote ...)` clause is taken out as the acceptance |
| no_staged_file | Path names no file |
| no_symbol | Path names a file, but no symbol, address or section in it |
| file_not_staged | the file is not in the lane's staging manifest (`<data-dir>/inputs/staging/<lane>.jsonl`, or `--stage-manifest LANE=FILE` for next-slate) |
| several_files | the goal names more than one file |
| several_questions | two questions, one that asks for a list of things, or a request after the question mark or in a parenthesis ("Report all callers.") |
| no_acceptance | no acceptance. A `(Cite ...)` or `(Quote ...)` clause in the question counts as one |
| acceptance_restates_question | the acceptance names no output, place or value that the question does not |
| acceptance_no_evidence | the acceptance names only the negative, not the output that answers the question |
| acceptance_no_negative | no clear negative result: `Negative: none` names none; "unverified", "not reached" and the like allow an inconclusive one (in capitals or quotes, such as `UNKNOWN`, it is a literal value and counts) |
| open_ended_verb | assess / analyze / review ... of something with no name, address or numbered name (`K07`) |
| mechanism_not_constraint | the goal orders a tool ("use systemd-run") where it means a limit ("bounded memory") |

The check reads exactly what the slate line will hold: the `Path:` field and the text after any cut. A field cut to
fit is `too_long`.

Goals that are not ready leave the slate:

- They are listed in `not_ready_<lane>.txt` as N1, N2 ..., which the slate gate does not read.
- `rewrite.jsonl` holds one request per goal, with the question, the reasons, the files named by recorded facts,
  and the known facts.
- A person or a Claude session writes the narrower goals. No code invents a narrower question.

Write them to `<data-dir>/inputs/rewrites/<name>.jsonl`, one line per narrow goal:

```json
{"original": 12, "question": "...", "path": "file:symbol", "acceptance": "... Negative: ...", "note": "..."}
```

What happens to a rewrite:

- It must pass the same check (`rewrites.problems`, used by next-slate, recall and the scorecard alike, all with
  the lane's staging manifest from `<data-dir>/inputs/staging/<lane>.jsonl`). If it does not, it is listed under
  `returned` with its reasons and a template naming its own original, and is never linked to anything.
- The original gets disposition `split` and is never proposed again. It counts as answered once every rewrite is
  proven.
- An ARTEX goal with the rewrite's claim key (before or right after its label, never in the prose), or the same
  question, is linked to the original only when both are known, in the same lane, the goal was created after the
  original, and every place it names (`Path:`, `Source:`, an authored anchor) is the rewrite's. Recall stores that link as
  `rewrite_of`, next-slate uses it to avoid re-proposing or pairing the pieces, and the scorecard counts what
  became of each rewrite (`rewrites` section; returned rewrites are counted apart).
- Any other proven goal that asks the same question (older, in another lane, at another place) never closes a
  rewrite: the slate marks it `CHECK FIRST` for a person, and the rewrite counts as `check`.

### Review list and proposals

Each draft also holds `review_top.jsonl`, at most 10 items: the `label` rows first, then the rewrite requests that name
exactly one candidate file, fewest reasons first. Each item carries `paste`, the line to paste, with the judgement left
empty (`is`, `why`, `question`, `acceptance`, `proposed_by`, and the symbol after the file name): pasted unfilled, it
is refused.

A narrow goal written by an agent session is a proposal until a person accepts it:

1. Write `<data-dir>/proposed/rewrites/<draft>.jsonl`, at most 10 lines, each a rewrite line with `proposed_by`, for
   requests of that draft. next-slate, recall and the scorecard never read this folder.
2. `python -m mlops.artex_distill next-slate --data-dir D --check-proposed <draft>` checks every line
   (`rewrites.problems` and `readiness.assess` against `<data-dir>/inputs/staging/<lane>.jsonl`). stdout carries line
   numbers and codes. Exit 0 all pass, 1 one is refused. A lane without a manifest refuses with `no_staging_manifest`;
   write one with `stage-manifest` from the source folder first.
3. A person reads them and runs
   `python -m mlops.artex_distill rewrites accept <draft> --data-dir D --lines 1 3 --by NAME`. The checks run again;
   the passing lines are copied to `<data-dir>/inputs/rewrites/<draft>.jsonl` with `accepted_by`. A refused line is
   never copied (exit 1).

Besides the codes above, a proposal is refused with `bad_line`, `no_proposed_by`, `not_requested` (its `original` is
no request of the draft), `no_staging_manifest`, `duplicate_question`, `not_plain_text` or `no_such_line`. None of
these commands runs an extract or submits a goal.

`<data-dir>/next_slate/history.jsonl` gets a row per draft, and another when checking or accepting changes its counts
(the last row of a draft is its state): `draft`, `ready`, `labels_open`, `labels_answered`, `rewrites_requested`,
`eligible_one_file`, `lanes_with_manifest`, `proposed`, `accepted`, `rejected_by_readiness` (proposed lines refused,
for any reason) and `unanswered_worse` (recorded worse scorecard verdicts without a `[[response]]`).

Known limits of the word rules, found by reading the live candidates:

- "Report X, including A and B" reads as several questions, even when it is one listing question.
- An acceptance that implies a negative without stating one ("quote both lines") is flagged
  acceptance_no_negative.
- Not caught as several questions: "What X and Y ... on each path", and "Are A consistent across B and C".
- A file without an extension counts as a file only in `Path:`, so it is missed by several_files.

## Inconclusive goals

A goal may end `inconclusive`, with what was tried and why it cannot be answered. Such a goal:

- is neither met nor not met: the scorecard counts it as `goals_inconclusive` (only present when above 0, so older
  history rows are unchanged), and its tokens still count;
- is held by next-slate until a person records a `[[change]]` for its reason class, newer than the ending, in
  `config/next_slate.toml`. A `rerun` verdict does not lift it; an `answered` verdict is a person closing it, and
  does.

The ARTEX fields are not final. The assumption is read in one place, `sql/recall_nodes.sql`: goal
`state = 'inconclusive'`, `payload.reason_class` (data_absent, tooling_gap, policy_blocked, resource_exhausted),
`payload.precondition` (what must change first) and `completed_at`. A missing or unknown class reads as
`inconclusive_unstated`.

## Staging check

A staged file is a copy, and a copy can be wrong without any error. Two cases have happened: a 10 KB stub was
staged under the name of the 148 MB original, and a hard link to a file outside the folder stopped ARTEX from
starting. So the manifest is taken from the source, never from the staged copy:

```
python -m mlops.artex_distill stage-manifest --from SOURCE_DIR --source REPO@COMMIT --out MANIFEST.jsonl [--path REL ...]
python -m mlops.artex_distill stage-check --staged STAGE_DIR --manifest MANIFEST.jsonl [--slate SLATE.txt --goal-root DIR]
```

stage-check exit codes: 0 accepted, 1 refused, 2 bad input. It refuses the folder for any of these:

- missing
- size
- hash
- unlisted
- link_leaves_folder
- hard_link_outside
- hard_links_unknown
- not_a_file
- changed_during_check: a file replaced, added, removed or relinked while it was checked
- goal_file_not_listed
- goal_names_no_file
- no_goals

The problems are written to a new file, `<manifest>.problems.N.jsonl` (or `--report`, which must be a new file
outside the staged folder); stdout carries counts only. Run it where ARTEX will read the folder: inside WSL for a WSL
folder. Containment is decided by file identity (device and file number), never by path text.

What stage-check guarantees: at check time it detects accidental corruption, a wrong, truncated or stub file, a
missing or unlisted file, and links or hard links that leave the folder. With `--snapshot` it also hands ARTEX exactly
the bytes it hashed:

```
python -m mlops.artex_distill stage-check --staged STAGE_DIR --manifest MANIFEST.jsonl --snapshot NEW_DIR
```

Each listed file is copied to `NEW_DIR` from the same reads that are hashed, written in full: a short write is
completed with further writes, and only a write that fails or makes no progress refuses the snapshot
(`snapshot_write_failed`). `NEW_DIR` must not exist; it is made read-only when accepted
and removed when refused or on any error. A file system that keeps it writable (a Windows drive seen from WSL ignores
modes), or a part of it that cannot be read, refuses it: `snapshot_not_read_only`.

What it does not guarantee: it is no defense against a writer who can write `STAGE_DIR`, `NEW_DIR` or the parent of
`NEW_DIR`, during the check or after it. No check inside one process can close that. Requirement: the stager that
runs stage-check is trusted, the untrusted worker cannot write any of those folders, and ARTEX consumes `NEW_DIR`
from a folder only the trusted stager can write. Never point ARTEX at `STAGE_DIR`.
