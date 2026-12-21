"""Trainer rows in ``format_sft``'s shape: user = json(input), assistant = json(target).

No system prompt, no tool descriptions, no prose template: the only text is the row's own admissible
fields, serialised with sorted keys. ``goal_next_action`` rows feed SFT only when the goal was met
(``met_eligible`` / ``met``); every row still goes to eval with its label through the splits.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .reuse import format_sft
from .rows_common import Accounting, dumps

SFT_TYPE1_LABELS = ("met_eligible", "met")


def sft_pair(row: dict) -> dict:
    return {"messages": [{"role": "user", "content": dumps(row["input"])},
                         {"role": "assistant", "content": dumps(row["target"])}],
            "source": row["row_type"], "session_id": row["group_id"]}


def build(rows: Sequence[dict], split: str, acct: Accounting) -> list[dict]:
    """SFT pairs for one split; every row not turned into a pair is counted under ``sft_<split>``."""
    fs = format_sft()
    rt = f"sft_{split}"
    kept: list[tuple[dict, dict]] = []
    for r in rows:
        acct.candidate(rt, r["row_type"])
        if r["row_type"] == "goal_next_action" and r["label"]["value"] not in SFT_TYPE1_LABELS:
            acct.exclude(rt, r["row_type"], "label_eval_only", [r["row_id"]])
            continue
        pair = sft_pair(r)
        if any(len(m["content"]) < fs.MIN_CONTENT_LEN for m in pair["messages"]):
            acct.exclude(rt, r["row_type"], "min_content", [r["row_id"]])
            continue
        kept.append((r, pair))
    unique, _ = fs.deduplicate_pairs([p for _, p in kept])
    survivors = {id(p) for p in unique}
    for r, p in kept:
        if id(p) in survivors:
            acct.emit(rt, r["row_type"])
        else:
            acct.exclude(rt, r["row_type"], "duplicate", [r["row_id"]])
    return unique


def write(path: Path, pairs: Sequence[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p in pairs:
            f.write(dumps(p) + "\n")
