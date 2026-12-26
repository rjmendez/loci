"""Idempotent writer of ingest records into Loci investigation ``bma360-firmware-coverage``.

The client talks to the running Loci MCP server over streamable HTTP (``mcp`` SDK). HTTP, not an
in-process import: ``inv_store`` needs fcntl (Linux only), and the server binds caller identity and
indexes what it stores. The URL and headers come from ``~/.claude.json`` ``mcpServers.loci`` and are
never printed or logged; an error names the tool and the exception class only. Every call is bounded.

Plan, from the folded export (retracted ids dropped; resolution = the finding's own, then
``finding_updates`` last-write-wins):

  * the record's ingest_key is already live (open)            -> skip (no-op)
  * a live ingest-v3 finding holds the same goal slot
    (artex_task, artex_goal, divergence?) with another key    -> store(derived_from=[old]) then
                                                                 resolve(old, "superseded", note=new)
  * otherwise                                                 -> store

Crash ledger: ``{ingest_key, finding_id, superseded_id, ts}`` is appended right after each store,
before its resolve. At startup a ledger entry whose new finding is live but whose superseded finding
is still open is finished first. :func:`write` is the only function that calls store or resolve.
"""
from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from .errors import ArtexDistillError

INVESTIGATION = "bma360-firmware-coverage"
SOURCE = "artex-ingest-v3"
TAG = "ingest-v3"
RESOLUTIONS = ("open", "fixed", "intentional", "wontfix", "superseded")
TIMEOUT_S = 30.0


class LociError(ArtexDistillError):
    """A Loci call failed. The message holds the tool name and an exception class, nothing else."""


class LociClient(Protocol):
    def start(self, inv: str, title: str) -> None: ...
    def export(self, inv: str) -> dict: ...
    def store(self, **kwargs: Any) -> str: ...
    def resolve(self, inv: str, fid: str, resolution: str, note: str) -> None: ...


# ------------------------------------------------------------------ HTTP client

class LociImportError(ArtexDistillError):
    """The MCP client SDK cannot be imported (or has neither known transport name).

    Deliberately NOT a :class:`LociError`: a LociError means "Loci did not answer" and the CLI turns it into
    ``loci_unreachable``. A broken SDK install is a different fault and must stop the run loudly.
    """


def _load_transport():
    """(ClientSession, open_streams(url, headers, timeout_s)) for the installed mcp SDK.

    mcp 2.x renamed ``streamablehttp_client`` to ``streamable_http_client`` and replaced its ``headers`` /
    ``timeout`` arguments by an ``http_client``; mcp 1.x has both names. The new name is preferred and the
    old one is the fallback. Any import failure raises :class:`LociImportError`.
    """
    try:
        from mcp import ClientSession
    except ImportError as e:
        raise LociImportError(f"mcp SDK not importable: ClientSession ({type(e).__name__})") from None
    try:
        import mcp.client.streamable_http as sh
    except ImportError as e:
        raise LociImportError(f"mcp SDK not importable: mcp.client.streamable_http ({type(e).__name__})") from None
    new = getattr(sh, "streamable_http_client", None)
    if new is not None:
        try:
            import httpx2 as httpx              # mcp 2.x
        except ImportError:
            try:
                import httpx                    # mcp 1.x
            except ImportError as e:
                raise LociImportError(f"mcp SDK not importable: httpx ({type(e).__name__})") from None

        @asynccontextmanager
        async def open_new(url, headers, timeout_s):
            async with httpx.AsyncClient(headers=headers or None,
                                         timeout=httpx.Timeout(timeout_s, read=timeout_s)) as client:
                async with new(url, http_client=client) as streams:
                    yield streams
        return ClientSession, open_new
    old = getattr(sh, "streamablehttp_client", None)
    if old is None:
        raise LociImportError("mcp SDK has neither streamable_http_client nor streamablehttp_client")

    @asynccontextmanager
    async def open_old(url, headers, timeout_s):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cm = old(url, headers=headers or None, timeout=timeout_s, sse_read_timeout=timeout_s)
        async with cm as streams:
            yield streams
    return ClientSession, open_old


@asynccontextmanager
async def http_session(url: str, headers: dict, timeout_s: float):
    client_session, open_streams = _load_transport()
    async with open_streams(url, headers, timeout_s) as (read, write, *_):
        async with client_session(read, write) as s:
            await s.initialize()
            yield s


def _leaf(e: BaseException) -> str:
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return type(e).__name__


class McpHttpClient:
    def __init__(self, config_path: Path | None = None, server: str = "loci", timeout_s: float = TIMEOUT_S,
                 session_factory: Callable = http_session):
        self.config_path = Path(config_path) if config_path else Path(os.path.expanduser("~")) / ".claude.json"
        self.server, self.timeout_s, self._factory = server, timeout_s, session_factory

    def _endpoint(self) -> tuple[str, dict]:
        try:
            cfg = json.loads(self.config_path.read_text(encoding="utf-8"))["mcpServers"][self.server]
            url, headers = cfg["url"], dict(cfg.get("headers") or {})
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise LociError(f"loci config: mcpServers.{self.server} unreadable ({type(e).__name__})") from None
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise LociError(f"loci config: mcpServers.{self.server}.url is not http(s)")
        return url, headers

    def _call(self, tool: str, args: dict) -> dict:
        url, headers = self._endpoint()

        async def go():
            async with self._factory(url, headers, self.timeout_s) as s:
                return await s.call_tool(tool, args)
        try:
            res = asyncio.run(asyncio.wait_for(go(), self.timeout_s))
        except LociImportError:
            raise
        except Exception as e:  # noqa: BLE001 -- the message can quote the URL or headers: class only
            raise LociError(f"loci {tool}: {_leaf(e)}") from None
        if getattr(res, "isError", False):
            raise LociError(f"loci {tool}: tool error")
        text = "".join(getattr(c, "text", "") or "" for c in (getattr(res, "content", None) or []))
        try:
            out = json.loads(text)
        except ValueError:
            raise LociError(f"loci {tool}: non-JSON response") from None
        if not isinstance(out, dict) or "error" in out:
            raise LociError(f"loci {tool}: error response")
        return out

    def start(self, inv: str, title: str) -> None:
        """Create the investigation; an existing one is returned unchanged by the server."""
        out = self._call("investigation_start", {"investigation_id": inv, "title": title})
        if out.get("status") not in ("created", "resumed"):
            raise LociError("loci investigation_start: not started")

    def export(self, inv: str) -> dict:
        b = self._call("investigation_export", {"investigation_id": inv}).get("bundle")
        if not isinstance(b, dict) or not isinstance(b.get("findings"), list):
            raise LociError("loci investigation_export: no bundle")
        return b

    def store(self, **kwargs: Any) -> str:
        out = self._call("investigation_store", kwargs)
        if out.get("stored") is not True or not out.get("finding_id"):
            raise LociError("loci investigation_store: not stored")
        return str(out["finding_id"])

    def resolve(self, inv: str, fid: str, resolution: str, note: str) -> None:
        out = self._call("finding_resolve", {"investigation_id": inv, "finding_id": fid,
                                             "resolution": resolution, "note": note})
        if out.get("resolved") is not True:
            raise LociError("loci finding_resolve: not resolved")


# ------------------------------------------------------------------ fold

def _meta(f: Mapping) -> dict:
    m = f.get("metadata")
    return m if isinstance(m, dict) else {}


def slot(rec: Mapping) -> tuple:
    return (rec.get("artex_task"), rec.get("artex_goal"), rec.get("verdict_kind") == "divergence")


@dataclass
class Folded:
    findings: dict[str, dict] = field(default_factory=dict)        # not retracted
    resolution: dict[str, str] = field(default_factory=dict)
    live_by_key: dict[str, dict] = field(default_factory=dict)
    live_by_goal: dict[tuple, dict] = field(default_factory=dict)

    def is_open(self, fid: str) -> bool:
        return fid in self.findings and self.resolution.get(fid, "open") == "open"

    def live(self) -> list[dict]:
        return [f for fid, f in self.findings.items() if self.is_open(fid)]

    def reindex(self) -> None:
        self.live_by_key, self.live_by_goal = {}, {}
        for f in sorted(self.live(), key=lambda f: str(f.get("ts") or "")):     # newest wins
            m = _meta(f)
            if m.get("ingest_key"):
                self.live_by_key[m["ingest_key"]] = f
            if TAG in (f.get("tags") or []):
                self.live_by_goal[slot(m)] = f

    def set_resolution(self, fid: str, res: str) -> None:
        self.resolution[fid] = res
        self.reindex()


def fold(bundle: Mapping) -> Folded:
    retracted: dict[str, bool] = {}
    for e in bundle.get("retractions") or []:
        if isinstance(e, dict) and e.get("finding_id"):
            retracted[str(e["finding_id"])] = bool(e.get("active", True))      # last entry wins
    out = Folded()
    for f in bundle.get("findings") or []:
        if isinstance(f, dict) and f.get("id") and not retracted.get(str(f["id"]), False):
            out.findings[str(f["id"])] = f
            out.resolution[str(f["id"])] = str(f.get("resolution") or "open").lower()
    for u in bundle.get("finding_updates") or []:
        if not isinstance(u, dict) or u.get("record_type") != "resolution":
            continue
        fid, res = str(u.get("finding_id") or ""), str(u.get("resolution") or "").lower()
        if fid in out.findings and res in RESOLUTIONS:
            out.resolution[fid] = res
    out.reindex()
    return out


# ------------------------------------------------------------------ plan

@dataclass
class Action:
    kind: str                     # store | skip_noop | supersede
    record: dict
    old_id: str | None = None


def plan(records: list[dict], folded: Folded) -> list[Action]:
    out = []
    for r in records:
        if r["ingest_key"] in folded.live_by_key:
            out.append(Action("skip_noop", r))
            continue
        old = folded.live_by_goal.get(slot(r))
        if old is not None and _meta(old).get("ingest_key") != r["ingest_key"]:
            out.append(Action("supersede", r, str(old["id"])))
        else:
            out.append(Action("store", r))
    return out


def plan_counts(actions: list[Action]) -> dict:
    return {k: sum(a.kind == k for a in actions) for k in ("store", "skip_noop", "supersede")}


def read_ledger(path: Path) -> list[dict]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    out = []
    for ln in text.split("\n"):
        try:
            e = json.loads(ln) if ln.strip() else None
        except ValueError:
            e = None
        if isinstance(e, dict):
            out.append(e)
    return out


def pending_supersedes(ledger: list[dict], folded: Folded) -> list[tuple[str, str]]:
    """(old, new) pairs whose resolve never landed.

    Two sources: the ledger (a store whose ledger line was written), and Loci itself (a live ingest-v3
    finding whose ``derived_from`` names a still-live ingest-v3 finding of the same goal slot with another
    key). The second closes the window where the process died between the store and the ledger append.
    """
    out = []
    for e in ledger:
        old, new = e.get("superseded_id"), e.get("finding_id")
        if old and new and str(new) in folded.findings and folded.is_open(str(old)) \
                and (str(old), str(new)) not in out:
            out.append((str(old), str(new)))
    for new_f in sorted(folded.live(), key=lambda f: str(f.get("ts") or "")):
        nm = _meta(new_f)
        if TAG not in (new_f.get("tags") or []) or not nm.get("ingest_key"):
            continue
        for old in new_f.get("derived_from") or []:
            of = folded.findings.get(str(old))
            if of is None or not folded.is_open(str(old)) or TAG not in (of.get("tags") or []):
                continue
            om = _meta(of)
            if slot(om) == slot(nm) and om.get("ingest_key") != nm["ingest_key"] \
                    and (str(old), str(new_f["id"])) not in out:
                out.append((str(old), str(new_f["id"])))
    return out


def store_args(rec: Mapping, inv: str, derived_from: list[str] | None = None) -> dict:
    vk, anchor = rec["verdict_kind"], rec.get("anchor")
    text = (f"[{rec['registry']} t{rec['artex_task']} g{rec['artex_goal']} {vk}] {rec.get('claim') or '-'} | "
            f"{anchor or '-'} | {rec.get('verdict') or vk} | {len(rec.get('span_shas') or [])} spans")
    tags = ["artex", TAG, rec["registry"], f"task-{rec['artex_task']}", f"goal-{rec['artex_goal']}",
            f"ik:{rec['ingest_key'][:16]}"]
    if rec.get("claim_key"):
        tags.append(f"ck-{rec['claim_key']}")
    refs = []
    for p in ([anchor.split(":", 1)[0]] if anchor else []) + [s[0] for s in rec.get("span_shas") or []]:
        if p not in refs:
            refs.append(p)
    args = {"investigation_id": inv, "finding_type": "gap" if vk == "divergence" else "inferred",
            "text": text, "source": SOURCE, "confidence": "medium" if rec["pre_close_eligible"] else "low",
            "tags": ",".join(tags), "code_refs": refs, "metadata": dict(rec)}
    if derived_from:
        args["derived_from"] = list(derived_from)
    return args


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write(client: LociClient, records: list[dict], ledger_path: Path, inv: str = INVESTIGATION,
          now: Callable[[], str] = _now) -> dict:
    """Reconcile the ledger, then store / supersede per the plan. The only caller of store and resolve."""
    folded = fold(client.export(inv))
    reconciled = 0
    for old, new in pending_supersedes(read_ledger(ledger_path), folded):
        client.resolve(inv, old, "superseded", new)
        folded.set_resolution(old, "superseded")
        reconciled += 1
    actions = plan(records, folded)
    Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
    for a in actions:
        if a.kind == "skip_noop":
            continue
        fid = client.store(**store_args(a.record, inv, [a.old_id] if a.old_id else None))
        with open(ledger_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"ingest_key": a.record["ingest_key"], "finding_id": fid,
                                "superseded_id": a.old_id, "ts": now()}, sort_keys=True) + "\n")
        if a.old_id:
            client.resolve(inv, a.old_id, "superseded", fid)
    return dict(plan_counts(actions), reconciled=reconciled)


def legacy_plan(folded: Folded) -> dict:
    """``ingest --sweep-legacy``: live findings without an ingest_key (v1/v2 rows). Counts only; a live
    v3 finding with the same claim_key tag is the candidate replacement. Nothing is resolved."""
    v3_cks = {t for f in folded.live() if _meta(f).get("ingest_key") for t in (f.get("tags") or [])
              if str(t).startswith("ck-")}
    legacy = [f for f in folded.live() if not _meta(f).get("ingest_key")]
    covered = sum(1 for f in legacy if any(str(t) in v3_cks for t in (f.get("tags") or [])))
    by_source: dict[str, int] = {}
    for f in legacy:
        s = str(f.get("source") or "?")
        by_source[s] = by_source.get(s, 0) + 1
    return {"legacy_live": len(legacy), "superseded_by_v3_ck": covered, "keep": len(legacy) - covered,
            "by_source": dict(sorted(by_source.items())), "action": "plan_only"}
