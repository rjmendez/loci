"""Deterministic ARTEX -> Loci coverage stamps (port of Cairn's ingest_build3 / phase2 / build_known).

Zero LLM. Pure: the inputs are the registry rows, the ingest map, three ARTEX extracts (``tasks``,
``ingest_nodes``, ``activity_links``) and the staged trees; nothing is written. The CLI
(``python -m mlops.artex_distill ingest``) fetches the extracts read-only and hands the records to
:mod:`.loci_write`.

What a record may carry
  * Stamped fields (claim_key, anchor, claim = the registry question, span_shas) come from the
    registry row only. A claim key is never derived and never read from ARTEX text.
  * ARTEX text is only matched: the goal prose against the registry question (slate_gate's
    ``normalize_claim``), the intent summary's ``serves goal #<id>``, a fact's ``path:line`` and hex
    tokens. The one ARTEX text that reaches a record is the goal-level fact summary, as ``verdict``.
  * The join is the registry question vs the goal prose, except goals listed in ``config/goal_map.toml``
    (hand-verified ARTEX goal node -> registry gid, for goals the decomposer rewrote): those join by gid,
    claim that row, and never fall back to similarity. Anything unmapped and unmatched stays join_none.
  * The registry's own ``pre_close_eligible`` is ANDed in, never trusted alone: the spans, the anchor
    symbol and the commit are re-verified against the slate's tree here.

Trees: the repo a task read (``/root/ARTEX/data/tasks/<t>/main/bma360dx-firmware`` in WSL Debian) is
copied once by the operator, bounded, into ``<data-dir>/inputs/trees/<t>/``::

    mkdir -p D:/artex_distill/inputs/trees/15 && cd D:/artex_distill/inputs/trees/15 && \\
    MSYS_NO_PATHCONV=1 timeout 400 wsl -d Debian -e tar -C /root/ARTEX/data/tasks/15/main/bma360dx-firmware \\
        -cf - . | timeout 400 tar -xf -

The ingest never runs that copy. It reads ``<tree>/SOURCE_COMMIT.txt`` (first token) for the commit
and records ``export.tree_digest(tree)``.
"""
from __future__ import annotations

import hashlib
import re
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from . import gate as G
from .anchors import parse_goal_anchor, repo_file, subsystem_of, verify_anchor
from .errors import ArtexDistillError
from .extract_loci import JsonlSource
from .rows_common import dumps

MAP_SCHEMA = "artex-distill/ingest-map/v1"
GOAL_MAP_SCHEMA = "artex-distill/goal-map/v1"
KEY_SCHEMA = "artex-ingest/v4"
TABLES = ("tasks", "ingest_nodes", "activity_links")
KINDS = ("text", "image")
VERDICT_KINDS = ("stamped", "recall_ambiguous", "evidence_unlinked", "recall_unreproduced", "divergence")
INCONCLUSIVE = "inconclusive"      # a goal ending that is neither met nor not met
JOINS = ("unique", "ambiguous", "none")
VERDICT_CHARS = 400

GID_PREFIX = re.compile(r"^\s*G(\d+):\s*")
CITE = re.compile(r"([A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*):(\d+)(?:-(\d+))?")
HEX = re.compile(r"0x[0-9a-f]+")
RANGE = re.compile(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?")
COMMIT = re.compile(r"[0-9a-f]{7,40}")


# ------------------------------------------------------------------ config

@dataclass(frozen=True)
class SlateEntry:
    registry: str
    task_id: int
    kind: str
    tree: Path


def load_ingest_map(path: Path, data_dir: Path) -> tuple[list[SlateEntry], str]:
    """(entries, sha256 of the file). Any malformed entry is a config error."""
    path = Path(path)
    try:
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ArtexDistillError(f"ingest map {path.name}: cannot load ({type(e).__name__})") from e
    if data.get("schema") != MAP_SCHEMA:
        raise ArtexDistillError(f"ingest map {path.name}: schema must be {MAP_SCHEMA!r}")
    slates = data.get("slate", [])
    if not isinstance(slates, list):
        raise ArtexDistillError(f"ingest map {path.name}: [[slate]] must be an array of tables")
    out, seen = [], set()
    for n, s in enumerate(slates, start=1):
        where = f"ingest map {path.name} slate {n}"
        if not isinstance(s, dict) or not isinstance(s.get("registry"), str) or not s["registry"]:
            raise ArtexDistillError(f"{where}: registry (string) is required")
        tid = s.get("task_id")
        if not isinstance(tid, int) or isinstance(tid, bool) or tid <= 0:
            raise ArtexDistillError(f"{where}: task_id must be a positive integer")
        if s.get("kind") not in KINDS:
            raise ArtexDistillError(f"{where}: kind must be one of {KINDS}")
        if s["registry"] in seen:
            raise ArtexDistillError(f"{where}: duplicate registry {s['registry']!r}")
        seen.add(s["registry"])
        tree = Path(s["tree"]) if s.get("tree") else Path(data_dir) / "inputs" / "trees" / str(tid)
        out.append(SlateEntry(s["registry"], tid, s["kind"], tree))
    return out, hashlib.sha256(raw).hexdigest()


def slate_registries(slate_task_map: Path) -> frozenset[str]:
    """Every registry slate_task_map.toml names: the universe a goal-map entry may refer to."""
    try:
        regs = tomllib.loads(Path(slate_task_map).read_text(encoding="utf-8")).get("registries", {})
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ArtexDistillError(f"slate_task_map: cannot load ({type(e).__name__})") from e
    return frozenset(regs)


def load_goal_map(path: Path, known_registries: set[str] | frozenset[str]) -> tuple[dict[str, dict[int, str]], str]:
    """({registry: {ARTEX goal node id: registry gid}}, sha256 of the file).

    The hand-verified join for goals whose prose ARTEX's decomposer rewrote (see ``config/goal_map.toml``).
    Static rules only: a node mapped twice, or two nodes mapped to one gid, is an error; so is a registry
    slate_task_map.toml does not name. Whether the nodes and gids exist is checked against the extract by
    :func:`validate_goal_map`.
    """
    path = Path(path)
    try:
        raw = path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ArtexDistillError(f"goal map {path.name}: cannot load ({type(e).__name__})") from e
    if data.get("schema") != GOAL_MAP_SCHEMA:
        raise ArtexDistillError(f"goal map {path.name}: schema must be {GOAL_MAP_SCHEMA!r}")
    pairs = data.get("goal", [])
    if not isinstance(pairs, list):
        raise ArtexDistillError(f"goal map {path.name}: [[goal]] must be an array of tables")
    out: dict[str, dict[int, str]] = {}
    gid_node: dict[tuple[str, str], int] = {}
    for n, p in enumerate(pairs, start=1):
        where = f"goal map {path.name} goal {n}"
        if not isinstance(p, dict) or not isinstance(p.get("registry"), str) or not p["registry"]:
            raise ArtexDistillError(f"{where}: registry (string) is required")
        reg = p["registry"]
        if reg not in known_registries:
            raise ArtexDistillError(f"{where}: registry {reg!r} is not a known slate registry")
        node = p.get("node")
        if not isinstance(node, int) or isinstance(node, bool) or node <= 0:
            raise ArtexDistillError(f"{where}: node must be a positive integer ARTEX goal node id")
        gid = p.get("gid")
        if not isinstance(gid, str) or not re.fullmatch(r"G\d+", gid):
            raise ArtexDistillError(f"{where}: gid must look like 'G<n>'")
        if not isinstance(p.get("why"), str) or not p["why"].strip():
            raise ArtexDistillError(f"{where}: why (the hand-verification justification) is required")
        if node in out.get(reg, {}):
            raise ArtexDistillError(f"{where}: node {node} is mapped twice in {reg} "
                                    f"({out[reg][node]} and {gid})")
        if (reg, gid) in gid_node:
            raise ArtexDistillError(f"{where}: gid {gid} of {reg} is mapped from two nodes "
                                    f"({gid_node[(reg, gid)]} and {node})")
        out.setdefault(reg, {})[node] = gid
        gid_node[(reg, gid)] = node
    return out, hashlib.sha256(raw).hexdigest()


def validate_goal_map(goal_map: Mapping[str, Mapping[int, str]], explorations: Mapping[str, int],
                      registries: Mapping[str, JsonlSource], nodes: list[Mapping]) -> None:
    """Startup check against the extract: every mapped node is a goal of that registry's task, every gid
    is exactly one registry row. Raises on the first registry (sorted) that fails, listing all its faults."""
    goals = {_int(n.get("id")): n for n in nodes if n.get("kind") == "goal"}
    for reg in sorted(goal_map):
        if reg not in explorations:
            continue                                   # registry not part of this run (--registry filter)
        faults = []
        gids = Counter(r.get("gid") for r in registries[reg].rows)
        for node, gid in sorted(goal_map[reg].items()):
            n = goals.get(node)
            if n is None:
                faults.append(f"node {node} is not a goal in the extract")
            elif _int(n.get("exploration_id")) != explorations[reg]:
                faults.append(f"node {node} belongs to exploration {_int(n.get('exploration_id'))}, "
                              f"not task exploration {explorations[reg]}")
            if gids[gid] != 1:
                faults.append(f"gid {gid} matches {gids[gid]} registry rows (need exactly 1)")
        if faults:
            raise ArtexDistillError(f"goal map {reg}: " + "; ".join(faults))


def map_mismatches(slate_task_map: Path, entries: list[SlateEntry]) -> list[str]:
    """Every registry where slate_task_map.toml and the ingest map name different tasks."""
    try:
        regs = tomllib.loads(Path(slate_task_map).read_text(encoding="utf-8")).get("registries", {})
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ArtexDistillError(f"slate_task_map: cannot load ({type(e).__name__})") from e
    return [f"{e.registry}: slate_task_map {regs.get(e.registry)!r} != ingest_map 'task:{e.task_id}'"
            for e in entries if regs.get(e.registry) != f"task:{e.task_id}"]


def resolve_explorations(entries: list[SlateEntry], tasks: list[Mapping]) -> dict[str, int]:
    expl = {_int(t.get("id")): _int(t.get("exploration_id")) for t in tasks}
    out = {}
    for e in entries:
        x = expl.get(e.task_id)
        if x is None:
            raise ArtexDistillError(f"ingest map: task {e.task_id} ({e.registry}) is not an ARTEX task "
                                    "with an exploration")
        out[e.registry] = x
    return out


def source_commit(tree: Path) -> str | None:
    f = Path(tree) / "SOURCE_COMMIT.txt"
    try:
        tok = f.read_text(encoding="utf-8", errors="replace").split()
    except OSError:
        return None
    return tok[0].lower() if tok and COMMIT.fullmatch(tok[0].lower()) else None


# ------------------------------------------------------------------ helpers

def _int(v) -> int | None:
    if isinstance(v, bool):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _range(r) -> tuple[int, int] | None:
    m = RANGE.fullmatch(str(r))
    if not m:
        return None
    a = int(m.group(1))
    return a, int(m.group(2)) if m.group(2) else a


def anchor_file(tree: Path, anchor: str) -> str:
    """The file part of ``file:symbol``: the longest prefix that is a file in the tree, else up to ':'."""
    cuts = [i for i, ch in enumerate(anchor) if ch == ":"]
    for i in reversed(cuts):
        if repo_file(tree, anchor[:i]) is not None:
            return anchor[:i]
    return anchor.split(":", 1)[0]


def _fact_text(f: Mapping) -> str:
    return "\n".join(str(f.get(k) or "") for k in ("summary", "detail", "evidence"))


def serves(summary: str | None, goal_id: int) -> bool:
    return re.search(rf"\bgoals? (?:#\d+[ ,/&]*(?:and )?)*#{goal_id}(?![0-9])", summary or "", re.I) is not None


def ingest_key(rec: Mapping) -> str:
    body = {"schema": KEY_SCHEMA, "acceptance_id": rec.get("acceptance_id"),
            "repo": rec["repo"], "commit": rec["commit"], "registry": rec["registry"],
            "claim_key": rec["claim_key"], "anchor": rec["anchor"],
            "span_shas": sorted(rec["span_shas"]), "artex_task": rec["artex_task"],
            "artex_goal": rec["artex_goal"], "pre_close_eligible": rec["pre_close_eligible"],
            "verdict_kind": rec["verdict_kind"], "fact_ids": rec["fact_ids"],
            "recall_fact_ids": rec["recall_fact_ids"]}
    return hashlib.sha256(dumps(body).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ evidence graph

class Evidence:
    """Facts of one exploration, by how they reach a goal.

    fact.provenance_activity_id -> activity.node_id -> intent; the intent summary names the goals it
    serves. One goal: the fact is goal-level. Several: over-linked, recall-only for every goal it
    touches. An activity attached to the goal node itself is the goal's own (fallback) evidence.
    """

    def __init__(self, exploration: int, nodes: list[Mapping], links: list[Mapping], goal_ids: list[int]):
        mine = [n for n in nodes if _int(n.get("exploration_id")) == exploration]
        node_of = {_int(a.get("id")): _int(a.get("node_id")) for a in links}
        intent_goals = {}
        for n in mine:
            if n.get("kind") == "intent":
                intent_goals[_int(n["id"])] = {g for g in goal_ids if serves(n.get("summary"), g)}
        self.facts = {_int(n["id"]): n for n in mine if n.get("kind") == "fact" and n.get("state") == "confirmed"}
        self.level: dict[int, set] = {}
        self.over: dict[int, set] = {}
        self.own: dict[int, set] = {}
        goals = set(goal_ids)
        for fid, f in self.facts.items():
            node = node_of.get(_int(f.get("provenance_activity_id")))
            if node in intent_goals:
                served = intent_goals[node]
                if len(served) == 1:
                    self.level.setdefault(next(iter(served)), set()).add(fid)
                else:
                    for g in served:
                        self.over.setdefault(g, set()).add(fid)
            elif node in goals:
                self.own.setdefault(node, set()).add(fid)

    def goal_level(self, g: int) -> list[int]:
        return sorted(self.level.get(g) or self.own.get(g) or ())

    def over_linked(self, g: int) -> list[int]:
        return sorted(self.over.get(g, ()))

    def by_citation(self, path: str, spans: list) -> list[int]:
        """Facts citing ``path:line[-line]`` overlapping a text span of the same path (evidence_unlinked)."""
        ranges = [_range(s[1]) for s in spans if isinstance(s, list) and len(s) >= 2 and s[0] == path
                  and s[1] != "image"]
        ranges = [r for r in ranges if r]
        out = []
        for fid, f in self.facts.items():
            for m in CITE.finditer(_fact_text(f)):
                if m.group(1) != path:
                    continue
                a = int(m.group(2))
                b = int(m.group(3)) if m.group(3) else a
                if any(a <= rb and b >= ra for ra, rb in ranges):
                    out.append(fid)
                    break
        return sorted(out)

    def summaries(self, ids: list[int]) -> str:
        return " || ".join(str(self.facts[i].get("summary") or "")[:VERDICT_CHARS] for i in ids[:2])


# ------------------------------------------------------------------ join

def _candidates(text: str, rows: list[Mapping], gnorm) -> tuple[list[int], str]:
    """(row indexes, via). A ``G<n>:`` prefix picks the row by gid, which the prose must confirm."""
    m = GID_PREFIX.match(text)
    body = text[m.end():] if m else text
    q = body.split(" Path:", 1)[0]
    anchor_txt = parse_goal_anchor(body)[0]

    def prose_ok(r: Mapping) -> bool:
        return gnorm(q) == gnorm(str(r.get("question") or "")) and \
            (anchor_txt is None or anchor_txt == r.get("anchor"))

    if m:
        by_gid = [i for i, r in enumerate(rows) if r.get("gid") == f"G{m.group(1)}"]
        if len(by_gid) == 1 and prose_ok(rows[by_gid[0]]):
            return by_gid, "gid"
        return ([-1, -2] if by_gid else []), "gid"     # unconfirmed gid -> ambiguous; no such gid -> none
    return [i for i, r in enumerate(rows) if prose_ok(r)], "prose"


def join_goals(goals: list[Mapping], rows: list[Mapping],
               mapped: Mapping[int, str] | None = None) -> dict[int, tuple[int | None, str, str]]:
    """{goal id: (row index | None, join, via)} with bidirectional uniqueness over met-or-open goals.

    ``mapped`` ({goal node id: gid}, already validated) is the hand-verified join: a mapped goal takes its
    row by gid (via ``map``) without any prose comparison, and that row is claimed: no other goal may join
    it. An unmapped goal still joins by gid prefix or prose, but never to a claimed row (join none)."""
    mapped = mapped or {}
    gnorm = G.load_gate().normalize_claim
    claimed = {}
    for i, r in enumerate(rows):
        for node, gid in mapped.items():
            if r.get("gid") == gid:
                claimed[node] = i
    claimed_rows = set(claimed.values())
    cands = {}
    for g in goals:
        node = _int(g["id"])
        if node in mapped:
            cands[node] = ([claimed[node]] if node in claimed else [], "map")
        else:
            c, via = _candidates(str(g.get("goal_text") or ""), rows, gnorm)
            cands[node] = ([i for i in c if i not in claimed_rows], via)
    hits = Counter(i for c, _ in cands.values() for i in set(c) if i >= 0)
    out = {}
    for gid, (c, via) in cands.items():
        if not c:
            out[gid] = (None, "none", via)
        elif len(c) == 1 and hits[c[0]] == 1:
            out[gid] = (c[0], "unique", via)
        else:
            out[gid] = (None, "ambiguous", via)
    return out


# ------------------------------------------------------------------ records

@dataclass
class SlateResult:
    entry: SlateEntry
    exploration: int
    commit: str | None
    tree_digest: str | None
    goals: Counter = field(default_factory=Counter)
    join: Counter = field(default_factory=Counter)
    join_via: Counter = field(default_factory=Counter)
    records: list[dict] = field(default_factory=list)

    def aggregates(self, registry: JsonlSource) -> dict:
        elig = sum(1 for r in self.records if r["pre_close_eligible"])
        reasons = Counter(x for r in self.records for x in r["ineligible_reasons"])
        return {"task": self.entry.task_id, "exploration": self.exploration, "kind": self.entry.kind,
                "goals": self.goals["total"], "met": self.goals["met"], "open": self.goals["open"],
                "inconclusive": self.goals["inconclusive"],
                "join": {j: self.join[j] for j in JOINS}, "join_via": dict(sorted(self.join_via.items())),
                "records": len(self.records), "eligible": elig,
                "ineligible_reasons": dict(sorted(reasons.items())),
                "verdict_kind": {k: sum(1 for r in self.records if r["verdict_kind"] == k) for k in VERDICT_KINDS},
                "inputs": {"registry_sha256": registry.sha256, "registry_rows": len(registry.rows),
                           "registry_bad_json": registry.bad_lines, "tree_digest": self.tree_digest,
                           "source_commit": self.commit}}


def _image_check(row: Mapping, facts: list[int], ev: Evidence) -> tuple[bool, list[int]]:
    """(reproduced, divergent fact ids). The hypothesis is the first two DISTINCT hex tokens of the registry
    acceptance (else question): an address and its value, compared lowercase as whole tokens. A text that
    names one distinct token (even twice, e.g. a default that is also the address) has no address/value
    pair to reproduce: recall-only."""
    hyp = str(row.get("acceptance") or row.get("question") or "").lower()
    toks = list(dict.fromkeys(HEX.findall(hyp)))
    if len(toks) < 2:
        return False, []
    addr, val = toks[0], toks[1]
    ok, div = False, []
    for fid in facts:
        ft = set(HEX.findall(_fact_text(ev.facts[fid]).lower()))
        if addr in ft and val in ft:
            ok = True
        elif addr in ft and ft - {addr}:
            div.append(fid)
    return ok, div


def _slate(entry: SlateEntry, exploration: int, rows: list[Mapping], nodes: list[Mapping],
           links: list[Mapping], mapped: Mapping[int, str] | None = None) -> SlateResult:
    g = G.load_gate()
    tree = Path(entry.tree)
    from .export import tree_digest
    res = SlateResult(entry, exploration, source_commit(tree), tree_digest(tree) if tree.is_dir() else None)
    goals = sorted((n for n in nodes if n.get("kind") == "goal" and _int(n.get("exploration_id")) == exploration),
                   key=lambda n: _int(n["id"]))
    res.goals.update(total=len(goals), met=sum(n.get("state") == "met" for n in goals),
                     open=sum(n.get("state") == "open" for n in goals),
                     inconclusive=sum(n.get("state") == INCONCLUSIVE for n in goals))
    # an inconclusive goal still claims its row, so another goal with the same question stays ambiguous
    live = [n for n in goals if n.get("state") in ("met", "open", INCONCLUSIVE)]
    joins = join_goals(live, rows, mapped)
    ev = Evidence(exploration, nodes, links, [_int(n["id"]) for n in goals])
    repos = {r.get("repo") for r in rows}
    reg_repo = next(iter(repos)) if len(repos) == 1 else None

    for goal in (n for n in goals if n.get("state") == "met"):
        gid = _int(goal["id"])
        idx, join, via = joins[gid]
        res.join[join] += 1
        res.join_via[via] += 1
        level, over = ev.goal_level(gid), ev.over_linked(gid)
        base = {"registry": entry.registry, "artex_task": entry.task_id, "artex_exploration": exploration,
                "artex_goal": gid, "join": join, "commit": res.commit, "span_fail": []}
        if idx is None:
            reasons = [f"join_{join}", "no_spans"] + ([] if level else ["no_goal_level_fact"])
            res.records.append(dict(base, gid=None, claim_key=None, anchor=None, claim=None, span_shas=[],
                                    repo=reg_repo, subsystem=None, fact_ids=level, recall_fact_ids=over,
                                    over_linked=bool(over), verdict_kind="recall_ambiguous", verdict="",
                                    pre_close_eligible=False, ineligible_reasons=reasons))
            continue
        row = rows[idx]
        anchor = str(row.get("anchor") or "")
        spans = [list(s) for s in (row.get("span_shas") or []) if isinstance(s, (list, tuple))]
        span_fail = [list(s[:2]) for s in spans if not g.verify_span(tree, s)]
        anchor_ok = verify_anchor(tree, anchor) is not None
        rc = str(row.get("commit") or "").lower()
        commit_ok = bool(rc and res.commit) and (res.commit.startswith(rc) or rc.startswith(res.commit))
        recall = list(over)
        kind = "stamped"
        if not level:
            cited = ev.by_citation(anchor_file(tree, anchor), spans)
            if cited:
                kind = "evidence_unlinked"
                recall = sorted(set(recall) | set(cited))
        divergent: list[int] = []
        image_ok = True
        if entry.kind == "image":
            has_image = any(len(s) >= 2 and s[1] == "image" for s in spans)
            reproduced, divergent = _image_check(row, level, ev)
            image_ok = has_image and reproduced
            if kind == "stamped" and not (image_ok and not span_fail):
                kind = "recall_unreproduced"
        reasons = []
        # Bind the criterion actually asked. Never backfill missing evidence from today's registry.
        parts = re.split(r"(?<!\S)Acceptance:", str(goal.get("goal_text") or ""))
        criterion = g.acceptance_id(parts[1]) if len(parts) == 2 else None
        if not criterion:
            reasons.append("missing_acceptance")
        elif "acceptance" in row and criterion != g.acceptance_id(row["acceptance"]):
            reasons.append("acceptance_mismatch")
        if span_fail:
            reasons.append("span_mismatch")
        if not anchor_ok:
            reasons.append("anchor_unverified")
        if not commit_ok:
            reasons.append("commit_mismatch")
        if row.get("pre_close_eligible") is not True:
            reasons.append("registry_not_eligible")
        if not spans:
            reasons.append("no_spans")
        if not level:
            reasons.append("no_goal_level_fact")
        if not image_ok:
            reasons.append("image_not_reproduced")
        stamped = dict(base, acceptance_id=criterion, gid=row.get("gid"), claim_key=row.get("claim_key"), anchor=anchor,
                       claim=row.get("question"), span_shas=spans, repo=row.get("repo"),
                       subsystem=subsystem_of(anchor_file(tree, anchor)) if anchor else None)
        stamped["span_fail"] = span_fail
        res.records.append(dict(stamped, fact_ids=level, recall_fact_ids=recall, over_linked=bool(over),
                                verdict_kind=kind, verdict=ev.summaries(level) if kind == "stamped" else "",
                                pre_close_eligible=not reasons, ineligible_reasons=reasons))
        if divergent:
            res.records.append(dict(stamped, fact_ids=divergent, recall_fact_ids=[], over_linked=False,
                                    verdict_kind="divergence", verdict=ev.summaries(divergent),
                                    pre_close_eligible=False, ineligible_reasons=["divergence"]))
    for r in res.records:
        r["ingest_key"] = ingest_key(r)
    return res


def compute(entries: list[SlateEntry], registries: Mapping[str, JsonlSource],
            tables: Mapping[str, list[Mapping]],
            goal_map: Mapping[str, Mapping[int, str]] | None = None) -> list[SlateResult]:
    """One SlateResult per ingest-map entry. Raises on a registry or task the inputs do not hold, or a goal
    map the extract does not bear out."""
    missing = [e.registry for e in entries if e.registry not in registries]
    if missing:
        raise ArtexDistillError(f"ingest: no registry file for {missing}")
    expl = resolve_explorations(entries, tables["tasks"])
    goal_map = goal_map or {}
    validate_goal_map(goal_map, expl, registries, tables["ingest_nodes"])
    return [_slate(e, expl[e.registry], registries[e.registry].rows, tables["ingest_nodes"],
                   tables["activity_links"], goal_map.get(e.registry)) for e in entries]
