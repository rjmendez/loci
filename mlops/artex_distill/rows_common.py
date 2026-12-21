"""Row envelope, per-field provenance enforcement and the exclusion accounting shared by builders."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from typing import Any, Iterator, Mapping

from .errors import ArtexDistillError
from .provenance import ADMISSIBLE

SCHEMA = "artex-distill/v1"


def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def sha_json(obj: Any) -> str:
    return hashlib.sha256(dumps(obj).encode("utf-8")).hexdigest()


def _esc(k: str) -> str:
    return str(k).replace("~", "~0").replace("/", "~1")


def leaf_pointers(obj: Any, base: str) -> Iterator[str]:
    if isinstance(obj, dict) and obj:
        for k, v in obj.items():
            yield from leaf_pointers(v, f"{base}/{_esc(k)}")
    elif isinstance(obj, list) and obj:
        for i, v in enumerate(obj):
            yield from leaf_pointers(v, f"{base}/{i}")
    else:
        yield base


def prov(cls: str, producer: str, source_ref: str, model_sha256: str | None = None) -> dict:
    return {"class": cls, "producer": producer, "model_sha256": model_sha256, "source_ref": source_ref}


def check_provenance(row: Mapping) -> None:
    """Every leaf of input and target is covered by an admissible provenance entry (itself or an
    ancestor pointer). A miss is a builder bug: raise rather than emit unattributed text."""
    pv = row["provenance"]
    for ptr, p in pv.items():
        if p.get("class") not in ADMISSIBLE:
            raise ArtexDistillError(f"{row['row_id']}: provenance {ptr} has non-admissible class {p.get('class')!r}")
    for part in ("input", "target"):
        for leaf in leaf_pointers(row[part], f"/{part}"):
            node, ok = leaf, False
            while node:
                if node in pv:
                    ok = True
                    break
                node = node.rsplit("/", 1)[0]
            if not ok:
                raise ArtexDistillError(f"{row['row_id']}: field {leaf} has no provenance")


def make_row(row_type: str, group_id: str, k: Any, inp: dict, target: dict, label_value: str, rule: str,
             provenance: dict, source: dict) -> dict:
    row = {"schema": SCHEMA, "row_type": row_type, "row_id": f"{group_id}#{row_type}#{k}",
           "group_id": group_id, "input": inp, "target": target,
           "label": {"value": label_value, "rule": rule, "rule_version": 1, "inputs_sha256": sha_json(inp)},
           "provenance": provenance, "source": source}
    check_provenance(row)
    return row


class Accounting:
    """Per (row_type, source): candidates == emitted + sum(excluded[reason]). Nothing drops silently."""

    def __init__(self) -> None:
        self.candidates: Counter = Counter()
        self.emitted: Counter = Counter()
        self.excluded: dict[tuple[str, str], Counter] = defaultdict(Counter)
        self.field_dropped: dict[str, Counter] = defaultdict(Counter)
        self.excluded_ids: dict[str, list[dict]] = defaultdict(list)

    def candidate(self, rt: str, src: str, n: int = 1) -> None:
        self.candidates[(rt, src)] += n

    def emit(self, rt: str, src: str) -> None:
        self.emitted[(rt, src)] += 1

    def exclude(self, rt: str, src: str, reason: str, ids: list[str], n: int = 1) -> None:
        self.excluded[(rt, src)][reason] += n
        self.excluded_ids[reason].append({"row_type": rt, "source": src, "ids": list(ids), "n": n})

    def retract(self, rt: str, src: str, reason: str, ids: list[str]) -> None:
        """Move an already emitted row to an exclusion (duplicate, cross_split_duplicate)."""
        if self.emitted[(rt, src)] <= 0:
            raise ArtexDistillError(f"accounting: retract from {rt}/{src} with nothing emitted")
        self.emitted[(rt, src)] -= 1
        self.exclude(rt, src, reason, ids)

    def drop_field(self, rt: str, reason: str, n: int = 1) -> None:
        self.field_dropped[rt][reason] += n

    def check(self) -> None:
        keys = set(self.candidates) | set(self.emitted) | set(self.excluded)
        bad = []
        for k in sorted(keys):
            ex = sum(self.excluded[k].values()) if k in self.excluded else 0
            if self.candidates[k] != self.emitted[k] + ex:
                bad.append(f"{k[0]}/{k[1]}: {self.candidates[k]} != {self.emitted[k]} + {ex}")
        if bad:
            raise ArtexDistillError("accounting invariant failed: " + "; ".join(bad))

    def summary(self) -> dict:
        def by_type(counter: Counter) -> dict:
            out: Counter = Counter()
            for (rt, _), n in counter.items():
                out[rt] += n
            return dict(sorted(out.items()))
        excl: dict[str, Counter] = defaultdict(Counter)
        for (rt, _), c in self.excluded.items():
            excl[rt].update(c)
        by_source: dict[str, dict] = {}
        for k in sorted(set(self.candidates) | set(self.emitted) | set(self.excluded)):
            by_source.setdefault(k[0], {})[k[1]] = {
                "candidates": self.candidates[k], "emitted": self.emitted[k],
                "excluded": dict(sorted(self.excluded[k].items())) if k in self.excluded else {}}
        emitted = {rt: 0 for rt in by_type(self.candidates)} | by_type(self.emitted)
        return {"candidates": by_type(self.candidates), "emitted": dict(sorted(emitted.items())),
                "excluded": {rt: dict(sorted(c.items())) for rt, c in sorted(excl.items())},
                "field_dropped": {rt: dict(sorted(c.items())) for rt, c in sorted(self.field_dropped.items())},
                "by_source": by_source}
