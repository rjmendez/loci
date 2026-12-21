# artex_distill: goals, slates and staging for ARTEX

Zero-LLM tools around ARTEX: SELECT-only extracts, recall into Loci, the scorecard, and `next-slate`, which turns
goals left open or weakly proven into a draft slate for a person to review. Nothing here submits a goal to ARTEX.
stdout carries counts and hashes only; text goes into files under the data dir.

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
| no_staged_file | Path names no file |
| no_symbol | Path names a file, but no symbol, address or section in it |
| file_not_staged | the file is not in the lane's staging manifest (`--stage-manifest LANE=FILE`) |
| several_files | the goal names more than one file |
| several_questions | two questions, or one question that asks for a list of things |
| no_acceptance | no acceptance. A `(Cite ...)` or `(Quote ...)` clause in the question counts as one |
| acceptance_restates_question | the acceptance names no output, place or value that the question does not |
| acceptance_no_negative | the acceptance does not say which result is a clear negative |
| open_ended_verb | assess / analyze / review ... of something with no name, address or numbered name (`K07`) |
| mechanism_not_constraint | the goal orders a tool ("use systemd-run") where it means a limit ("bounded memory") |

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

- It must pass the same check. If it does not, it is listed under `returned` with its reasons.
- The original gets disposition `split` and is never proposed again. It counts as answered once every rewrite is
  proven.
- A later ARTEX goal with the rewrite's claim key, or the same question, is linked to the original. Recall stores
  that link as `rewrite_of`, next-slate uses it to avoid re-proposing or pairing the pieces, and the scorecard
  counts what became of the rewrites (`rewrites` section).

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
  `config/next_slate.toml`. A `[[verdict]]` does not lift it.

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
- goal_file_not_listed
- goal_names_no_file
- no_goals

The problems are written to `<manifest>.problems.jsonl`. Run it where ARTEX will read the folder: inside WSL for a
WSL folder.
