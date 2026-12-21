"""All-task ARTEX -> Loci recall ingest: every goal, confirmed fact, finding and task run, no slate needed.

``ingest`` stamps only the tasks that have a slate registry. This lane lands the rest, in its own
investigation (``artex-results``), so nothing here can reach the slate gate: records carry no claim_key,
no span_shas and no pre_close_eligible. Zero LLM.

  * goal, met   -> inferred. Proof = the facts on its ``proves`` edges (an exact join, no text match).
                   ``weak_proof`` when no proving fact has outcome verified or negative: ARTEX called the
                   goal met on a fact that itself says incomplete, blocked or nothing.
  * goal, other -> gap.
  * fact        -> inferred. Facts ARTEX tied to a recorded tool output are tier warm (indexed); the rest
                   are tier cold (searchable by investigation, kept out of semantic recall).
  * finding     -> inferred.
  * task        -> observed. Run statistics, once the task has been quiet for an hour.

Idempotence needs no ledger. A record's slot is (task, kind, node, creation time) and its key hashes its
content. A key Loci already holds is skipped, including when a person retracted or closed that finding:
the pipeline never re-adds what someone removed. A changed record supersedes the older one, and a
supersede cut short by a crash shows up as two open findings in one slot and is finished on the next run.

ARTEX text is model output quoting target data. It is stored as data, with credentials redacted.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Iterable, Mapping

from .errors import ArtexDistillError
from .ingest import _int, serves
from .loci_write import LociClient, LociError, _meta, fold
from .rows_common import dumps

INVESTIGATION = "artex-results"
SOURCE = "artex-recall-v1"
TAG = "recall-v1"
KEY_SCHEMA = "artex-recall/v1"
TABLES = ("recall_tasks", "recall_nodes", "exploration_edges")
STRONG = ("verified", "negative")
TEXT_CHARS = 1800
MAX_CONSECUTIVE_FAILURES = 5

REDACTIONS = (
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S)),
    ("jwt", re.compile(r"\beyJ[\w-]{10,}\.[\w-]{10,}(?:\.[\w-]*)?")),
    ("bearer", re.compile(r"(?i)\bbearer [\w.~+/-]{16,}=*")),
    ("api_key", re.compile(r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_\w{20,}|github_pat_\w{20,}|sk-[\w-]{16,})")),
    ("password_hash", re.compile(r"\$(?:1|5|6|y|2[aby])\$[./\w$]{10,}")),
    ("url_credentials", re.compile(r"(?<=://)[^\s/:@]+:[^\s/@]+(?=@)")),
    ("credential", re.compile(r"(?i)(?<![a-z])(?:password|passwd|secret|api_?key|psk)[\"']?\s*[:=]\s*"
                              r"(?:\"[^\"\n]{6,}\"|'[^'\n]{6,}'|[^\s\"',;(){}\[\]]{8,})")),
)


def redact(s: str | None) -> tuple[str, Counter]:
    s, hits = str(s or ""), Counter()
    for name, rx in REDACTIONS:
        s, n = rx.subn(f"[REDACTED:{name}]", s)
        if n:
            hits[name] += n
    return s, hits


def _one_line(s: str) -> str:
    return " ".join(s.split())


def slot(m: Mapping) -> tuple:
    return (m.get("artex_task"), m.get("kind"), m.get("node"), m.get("created_epoch"))


def _record(task: Mapping, kind: str, node: int, epoch, finding_type: str, confidence: str, tier: str,
            text: str, body: dict, tags: Iterable[str] = ()) -> dict:
    hits: Counter = Counter()

    def clean(v):
        if isinstance(v, str):
            out, h = redact(v)
            hits.update(h)
            return out
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        return v

    # redact before the cut: a credential split by the cut would no longer match its pattern
    text, body = _one_line(clean(text))[:TEXT_CHARS], clean(body)
    meta = {"artex_task": _int(task["id"]), "kind": kind, "node": node, "created_epoch": epoch, **body}
    key = hashlib.sha256(dumps({"schema": KEY_SCHEMA, "type": finding_type, "confidence": confidence,
                                "tier": tier, "text": text, "meta": meta}).encode("utf-8")).hexdigest()
    return {"finding_type": finding_type, "confidence": confidence, "tier": tier, "text": text,
            "tags": ["artex", TAG, f"task-{meta['artex_task']}", kind, *tags],
            "metadata": dict(meta, ingest_key=key), "redactions": dict(hits)}


def compute(tables: Mapping[str, list[Mapping]]) -> list[dict]:
    """Records in task then node order. Raises when a node belongs to no task."""
    tasks = {_int(t["exploration_id"]): t for t in tables["recall_tasks"] if t.get("exploration_id") is not None}
    nodes = {_int(n["id"]): n for n in tables["recall_nodes"]}
    orphans = sorted({_int(n["exploration_id"]) for n in nodes.values()} - set(tasks))
    if orphans:
        raise ArtexDistillError(f"recall: {len(orphans)} exploration(s) belong to no task: {orphans[:5]}")
    goals_of: dict[int, list[int]] = {}
    for i, n in nodes.items():
        if n["kind"] == "goal":
            goals_of.setdefault(_int(n["exploration_id"]), []).append(i)
    proofs: dict[int, list[int]] = {}
    intent_of: dict[int, int] = {}
    for e in tables["exploration_edges"]:
        s, d = _int(e["src_id"]), _int(e["dst_id"])
        sk, dk = nodes.get(s, {}).get("kind"), nodes.get(d, {}).get("kind")
        if e["rel"] == "proves" and (sk, dk) == ("fact", "goal"):
            proofs.setdefault(d, []).append(s)
        elif e["rel"] == "yields" and (sk, dk) == ("intent", "fact"):
            intent_of[d] = s

    out, stats = [], {}
    for i, n in sorted(nodes.items(), key=lambda kv: (_int(tasks[_int(kv[1]["exploration_id"])]["id"]), kv[0])):
        x = _int(n["exploration_id"])
        task, kind = tasks[x], n["kind"]
        st = stats.setdefault(x, Counter())
        head = f"[ARTEX t{task['id']} {kind} {i}"
        if kind == "intent":
            st[f"intents_{n['state']}"] += 1
        elif kind == "goal":
            if n["state"] == "met":
                facts = [nodes[f] for f in sorted(set(proofs.get(i, [])))]
                weak = not any(f.get("outcome") in STRONG for f in facts)
                st["goals_met"] += 1
                st["goals_weak_proof"] += weak
                proof = " || ".join(f"({f.get('outcome') or 'no outcome'}, {f.get('provenance') or 'no provenance'}) "
                                    f"{f.get('title') or ''}" for f in facts)
                out.append(_record(task, kind, i, n["created_epoch"], "inferred", "low" if weak else "medium", "warm",
                                   f"{head} met{' WEAK PROOF' if weak else ''}] {n.get('title') or ''} => {proof}",
                                   {"state": "met", "weak_proof": weak, "question": n.get("title") or "",
                                    "proof_facts": [_int(f["id"]) for f in facts]},
                                   ["weak-proof"] if weak else []))
            else:
                st["goals_not_met"] += 1
                out.append(_record(task, kind, i, n["created_epoch"], "gap", "medium", "warm",
                                   f"{head} {n['state']}] {n.get('title') or ''}",
                                   {"state": n["state"], "question": n.get("title") or ""}, ["not-met"]))
        elif kind == "fact":
            recorded = n.get("provenance") == "recorded_activity"
            st["facts_recorded" if recorded else "facts_unverified"] += 1
            src = nodes.get(intent_of.get(i, -1), {})
            served = [g for g in goals_of.get(x, []) if serves(src.get("title"), g)]
            out.append(_record(task, kind, i, n["created_epoch"], "inferred",
                               "medium" if recorded and n.get("outcome") in STRONG else "low",
                               "warm" if recorded else "cold",
                               f"{head} {n.get('outcome') or 'no outcome'}, "
                               f"{n.get('provenance') or 'no provenance'}] {n.get('title') or ''}",
                               {"outcome": n.get("outcome"), "provenance": n.get("provenance"), "goals": served,
                                "summary": n.get("title") or "", "detail": n.get("detail") or "",
                                "evidence": n.get("evidence") or ""}, [f"goal-{g}" for g in served]))
        elif kind == "finding":
            st["findings"] += 1
            out.append(_record(task, kind, i, n["created_epoch"], "inferred", "low", "warm",
                               f"{head} {n.get('severity') or '-'}] {n.get('title') or ''} | {n.get('detail') or ''}",
                               {"state": n["state"], "severity": n.get("severity"), "name": n.get("title") or "",
                                "summary": n.get("detail") or "", "evidence": n.get("evidence") or ""}))
    for x, t in sorted(tasks.items(), key=lambda kv: _int(kv[1]["id"])):
        if t.get("settled") is not True:
            continue
        st = {**{k: _int(t[k]) for k in ("tool_calls", "tool_errors", "llm_calls", "llm_failed", "tokens_in",
                                         "tokens_out", "denied_calls")}, **stats.get(x, {})}
        out.append(_record(t, "task", _int(t["id"]), t["created_epoch"], "observed", "high", "warm",
                           f"[ARTEX t{t['id']} run {t['status']}] {t.get('name') or ''} | "
                           + ", ".join(f"{k}={v}" for k, v in sorted(st.items())),
                           {"status": t["status"], "name": t.get("name") or "", "stats": st}))
    return out


def summary(records: list[dict]) -> dict:
    """Aggregates only: no ARTEX text."""
    red: Counter = Counter()
    for r in records:
        red.update(r["redactions"])
    kinds = Counter(r["metadata"]["kind"] for r in records)
    return {"records": len(records), "by_kind": dict(sorted(kinds.items())),
            "by_tier": dict(sorted(Counter(r["tier"] for r in records).items())),
            "weak_proof": sum(r["metadata"].get("weak_proof") is True for r in records),
            "tasks": len({r["metadata"]["artex_task"] for r in records}), "redactions": dict(sorted(red.items()))}


def plan(records: list[dict], bundle: Mapping) -> tuple[list[tuple[str, dict, list[str]]], list[tuple[str, str]]]:
    """([(store | supersede | skip, record, old ids)], [(old, new) supersedes a crash left unfinished])."""
    folded = fold(bundle)
    settled_keys = set()                    # keys Loci holds, except ones a newer version replaced
    for f in bundle.get("findings") or []:
        m = _meta(f)
        if TAG in (f.get("tags") or []) and m.get("ingest_key") and \
                folded.resolution.get(str(f.get("id"))) != "superseded":
            settled_keys.add(m["ingest_key"])
    live: dict[tuple, list[dict]] = {}
    for f in sorted(folded.live(), key=lambda f: str(f.get("ts") or "")):
        if TAG in (f.get("tags") or []):
            live.setdefault(slot(_meta(f)), []).append(f)
    unfinished = [(str(f["id"]), str(fs[-1]["id"])) for fs in live.values() for f in fs[:-1]]
    acts = []
    for r in records:
        m = r["metadata"]
        old = live.get(slot(m), [])
        if m["ingest_key"] in settled_keys:
            acts.append(("skip", r, []))
        elif old:
            acts.append(("supersede", r, [str(old[-1]["id"])]))
        else:
            acts.append(("store", r, []))
    return acts, unfinished


def plan_counts(acts: list, unfinished: list) -> dict:
    c = Counter(a[0] for a in acts)
    return {"store": c["store"], "supersede": c["supersede"], "skip": c["skip"], "reconcile": len(unfinished)}


def write(client: LociClient, records: list[dict], inv: str = INVESTIGATION, limit: int = 500) -> dict:
    """Finish cut-short supersedes, then store at most ``limit`` records. One rejected record does not
    block the rest; five failures in a row stop the run. ``failed`` > 0 must fail the run at the caller."""
    acts, unfinished = plan(records, client.export(inv))
    done = Counter(plan_counts(acts, unfinished))
    for old, new in unfinished:
        client.resolve(inv, old, "superseded", new)
    todo = [a for a in acts if a[0] != "skip"]
    stored = failed = streak = 0
    for _, r, old in todo[:limit]:
        args = {"investigation_id": inv, "finding_type": r["finding_type"], "text": r["text"], "source": SOURCE,
                "confidence": r["confidence"], "tier": r["tier"], "tags": ",".join(r["tags"]), "code_refs": [],
                "metadata": r["metadata"], "evidence_provenance_tier":
                    "deterministic_derived" if r["metadata"]["kind"] == "task" else "model_asserted"}
        if old:
            args["derived_from"] = old
        try:
            fid = client.store(**args)
            stored, streak = stored + 1, 0
            for o in old:
                client.resolve(inv, o, "superseded", fid)
        except LociError:
            failed, streak = failed + 1, streak + 1
            if streak == MAX_CONSECUTIVE_FAILURES:
                break
    return {"planned": dict(done), "stored": stored, "failed": failed, "remaining": len(todo) - stored}
