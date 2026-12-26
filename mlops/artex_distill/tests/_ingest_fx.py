"""Synthetic ingest scenario (marker ZQX) and a recording, never-raising fake Loci store."""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from mlops.artex_distill import fixtures as F
from mlops.artex_distill import ingest
from mlops.artex_distill.ingest import SlateEntry

from ._util import source

M = F.MARKER
COMMIT = "65e11051aaaa" + "0" * 28
QD1 = F.QUESTION_D1
QD2 = f"{M} is wire mode read only through the accessor in every egress build variant"
QD3 = f"{M} does the missing symbol exist"
QE1 = f"{M} does core one fill the table at 0x40 with default 0x99"
A1 = "zynq/egress/demo_clock.c:demo_clock_rate"
A2 = "zynq/egress/demo_wire.c:demo_wire_mode"
A3 = "zynq/egress/demo_clock.c:no_such_symbol"
AE = "sharc_image/demo.ldr:core1:0x10"
IMAGE_SHA = hashlib.sha256(F.IMAGE).hexdigest()


def reg_row(gid, ck, anchor, question, spans, eligible=True):
    return {"gid": gid, "claim_key": ck, "anchor": anchor, "question": question, "pre_close_eligible": eligible,
            "span_shas": spans, "commit": "65e11051aaaa", "repo": "fixture-fw"}


def d_rows():
    return [reg_row("G1", "a1b2c3d4", A1, QD1, [["zynq/egress/demo_clock.c", "3-5", F.span_sha(F.CLOCK_C, 3, 5)]]),
            reg_row("G2", "b2c3d4e5", A2, QD2, [["zynq/egress/demo_wire.c", "2", F.span_sha(F.WIRE_C, 2, 2)]]),
            reg_row("G3", "c3d4e5f6", A3, QD3, [["zynq/egress/demo_clock.c", "1", F.span_sha(F.CLOCK_C, 1, 1)]])]


def e_rows():
    return [reg_row("G1", "d4e5f6a7", AE, QE1, [["sharc_image/demo.ldr", "image", IMAGE_SHA]])]


def goal(i, q, anchor, state="met", expl=150, prefix=""):
    return {"id": i, "exploration_id": expl, "kind": "goal", "state": state, "created_at": F.T0,
            "goal_text": f"{prefix}{q} Path: {anchor}. Acceptance: {M} cite the lines."}


def intent(i, goals, expl=150):
    tag = "goal " if len(goals) == 1 else "goals "
    return {"id": i, "exploration_id": expl, "kind": "intent", "state": "done", "created_at": F.T0,
            "summary": f"serves {tag}" + " ".join(f"#{g}" for g in goals) + f": {M} audit at the pinned commit"}


def fact(i, act, summary, expl=150, state="confirmed", detail=None, evidence=None):
    return {"id": i, "exploration_id": expl, "kind": "fact", "state": state, "created_at": F.T0,
            "provenance_activity_id": str(act), "summary": summary, "detail": detail, "evidence": evidence}


def link(i, node, expl=150):
    return {"id": i, "exploration_id": expl, "node_id": node, "kind": "tool_use"}


def tables():
    return {
        "tasks": [{"id": 12, "exploration_id": 120, "status": "done"}, {"id": 15, "exploration_id": 150, "status": "done"}],
        "ingest_nodes": [
            goal(1501, QD1, A1), goal(1502, QD2, A2), goal(1503, QD3, A3),
            goal(1504, f"{M} an open question nobody registered", "zynq/x.c:y", state="open"),
            intent(1601, [1501]), intent(1602, [1502]), intent(1603, [1503]),
            fact(1701, 9001, f"{M} the clock divides 48000 by div"),
            fact(1702, 9002, f"{M} wire mode is only read through the accessor"),
            fact(1703, 9003, f"{M} the missing symbol is absent"),
        ],
        "activity_links": [link(9001, 1601), link(9002, 1602), link(9003, 1603)],
    }


@dataclass
class Scenario:
    tree: Path
    regs: dict
    tables: dict
    entries: list = field(default_factory=list)
    goal_map: dict = field(default_factory=dict)

    def nodes(self) -> list:
        return self.tables["ingest_nodes"]

    def compute(self) -> list[dict]:
        regs = {n: source(n, rows) for n, rows in self.regs.items()}
        return [r for res in ingest.compute(self.entries, regs, self.tables, self.goal_map) for r in res.records]

    def results(self):
        regs = {n: source(n, rows) for n, rows in self.regs.items()}
        return ingest.compute(self.entries, regs, self.tables, self.goal_map)


def write_tree(d: Path) -> Path:
    F.write_pinned(d)
    (d / "SOURCE_COMMIT.txt").write_text(f"{COMMIT} origin/master (fixture)\n", encoding="utf-8")
    return d


def build(tmp_path: Path, image: bool = False) -> Scenario:
    tree = write_tree(tmp_path / "trees" / "15")
    sc = Scenario(tree, {"T-FW-D": d_rows(), "T-FW-E": e_rows()}, tables(),
                  [SlateEntry("T-FW-D", 15, "text", tree)])
    if image:
        sc.entries.append(SlateEntry("T-FW-E", 12, "image", tree))
    return sc


def by_goal(records, g, kind=None):
    hits = [r for r in records if r["artex_goal"] == g and (kind is None or r["verdict_kind"] == kind)]
    assert len(hits) == 1, [(r["artex_goal"], r["verdict_kind"]) for r in records]
    return hits[0]


class FakeLoci:
    """Records every call; keeps append-only findings / updates / retractions; never raises.

    ``drop_resolves`` records a resolve without applying it (a crash before the update landed)."""

    def __init__(self):
        self.findings, self.updates, self.retractions = [], [], []
        self.calls, self.stores, self.resolves = [], [], []
        self.drop_resolves = False

    def start(self, inv, title):
        self.calls.append(("start", inv, title))

    def export(self, inv):
        self.calls.append(("export", inv))
        return {"schema_version": "1.1", "findings": copy.deepcopy(self.findings),
                "finding_updates": list(self.updates), "retractions": list(self.retractions),
                "finding_verifications": []}

    def store(self, **kw):
        fid = f"fid-{len(self.findings) + 1:03d}"
        self.calls.append(("store", fid))
        self.stores.append(kw)
        self.findings.append({"id": fid, "ts": f"2026-12-21T00:00:{len(self.findings):02d}+00:00",
                              "tags": kw["tags"].split(","), "metadata": copy.deepcopy(kw["metadata"]),
                              "resolution": "open", "source": kw["source"], "text": kw["text"],
                              "derived_from": list(kw.get("derived_from") or [])})
        return fid

    def resolve(self, inv, fid, resolution, note):
        self.calls.append(("resolve", fid, resolution, note))
        self.resolves.append((fid, resolution, note))
        if not self.drop_resolves:
            self.updates.append({"record_type": "resolution", "finding_id": fid, "resolution": resolution,
                                 "note": note})

    def reset_calls(self):
        self.calls, self.stores, self.resolves = [], [], []
