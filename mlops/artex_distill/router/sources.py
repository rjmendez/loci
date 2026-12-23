"""Router inputs: ARTEX extracts, the Loci cost ledger, colony shadow rows, the governor audit and the
coverage export. Every file is COPIED into ``raw/`` and hashed; the originals are only ever opened for
reading. Bad JSON lines are counted (``extract_loci.read_jsonl_counted``), never dropped silently.

SpendLogs is optional and never a join input: one read-only SELECT through a DSN held in an env var
whose value is never printed, refused when the role is a superuser. Any failure is reported as
``unavailable:<class>`` and the run goes on.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import unquote, urlparse

from ..errors import ArtexDistillError
from ..extract_artex import ROUTER_TABLES, Runner, extract, read_extract
from ..extract_loci import JsonlSource, read_jsonl_counted

# llm_context only enriches features; a bad line is counted (context_bad_json), every other table is fail-loud.
TOLERATE_BAD = ("llm_context",)
ARTEX_TABLES = ("tasks", "activity", "exploration_nodes", "exploration_edges") + ROUTER_TABLES


@dataclass
class RouterSources:
    artex: dict[str, list[dict]] = field(default_factory=dict)
    artex_meta: dict[str, dict] = field(default_factory=dict)       # {table: {rows, extract_sha256}}
    ledger: JsonlSource | None = None
    ledger_rotations: list[JsonlSource] = field(default_factory=list)   # rotated-out siblings, oldest first
    shadow: list[JsonlSource] = field(default_factory=list)
    governor: JsonlSource | None = None
    coverage: JsonlSource | None = None
    absent: list[str] = field(default_factory=list)                 # optional inputs that did not exist

    def ledger_rows(self) -> list[dict]:
        """The ledger join pool: current file plus every rotated-out sibling read this run."""
        rows = list(self.ledger.rows) if self.ledger is not None else []
        for r in self.ledger_rotations:
            rows.extend(r.rows)
        return rows

    def ledger_bad_lines(self) -> int:
        n = self.ledger.bad_lines if self.ledger is not None else 0
        return n + sum(r.bad_lines for r in self.ledger_rotations)

    def manifest(self) -> dict:
        def m(s: JsonlSource | None) -> dict | None:
            return None if s is None else {"file": s.path.name, "lines": s.lines, "rows": len(s.rows),
                                           "bad_json": s.bad_lines, "sha256": s.sha256}
        return {"artex": self.artex_meta, "ledger": m(self.ledger),
                "ledger_rotations": [m(s) for s in self.ledger_rotations],
                "shadow": [m(s) for s in self.shadow],
                "governor_audit": m(self.governor), "coverage": m(self.coverage), "absent": sorted(self.absent)}


def _copy(src: Path, raw: Path, name: str) -> Path:
    dst = raw / name
    if dst.exists():
        raise ArtexDistillError(f"raw/{name} already exists")
    shutil.copyfile(src, dst)          # read-only on the source
    return dst


def _rotation_siblings(path: Path, max_rotations: int) -> list[Path]:
    """Numbered rotation siblings of ``path`` (``<path>.1``, ``<path>.2``, ...), the standard logrotate
    scheme observed on the live litellm cost ledger. Stops at the first missing number, so a gap in the
    numbering (which logrotate never produces) is not read past."""
    found = []
    for i in range(1, max_rotations + 1):
        p = path.with_name(path.name + f".{i}")
        if not p.is_file():
            break
        found.append(p)
    return found


def load_sources(raw: Path, runner: Runner, psql: Sequence[str] | None, timeout_s: float, *,
                 ledger: Path, shadows: Sequence[Path], governor: Path | None,
                 coverage: Path | None, ledger_max_rotations: int = 5) -> RouterSources:
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    out = RouterSources()
    out.artex_meta = extract(raw, runner, psql, timeout_s, tables=ARTEX_TABLES, tolerate_bad=TOLERATE_BAD)
    out.artex = {t: read_extract(raw, t) for t in ARTEX_TABLES}
    if not Path(ledger).is_file():
        raise ArtexDistillError("ledger: file not found")
    out.ledger = read_jsonl_counted(_copy(Path(ledger), raw, "loci_cost_ledger.jsonl"), "cost_ledger")
    for i, p in enumerate(_rotation_siblings(Path(ledger), ledger_max_rotations), start=1):
        out.ledger_rotations.append(read_jsonl_counted(
            _copy(p, raw, f"loci_cost_ledger.jsonl.{i}"), f"cost_ledger.{i}"))
    for i, p in enumerate(shadows):
        if not Path(p).is_file():
            out.absent.append(f"shadow[{i}]")
            continue
        out.shadow.append(read_jsonl_counted(_copy(Path(p), raw, f"colony_shadow_{i}_{Path(p).name}"),
                                             f"shadow[{i}]"))
    if governor is not None and Path(governor).is_file():
        out.governor = read_jsonl_counted(_copy(Path(governor), raw, "governor_audit.jsonl"), "governor_audit")
    else:
        out.absent.append("governor_audit")
    if coverage is not None and Path(coverage).is_file():
        out.coverage = read_jsonl_counted(_copy(Path(coverage), raw, "loci_coverage.jsonl"), "coverage")
    else:
        out.absent.append("coverage")
    return out


def raw_hashes(raw: Path) -> dict[str, str]:
    return {p.relative_to(raw).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(raw).rglob("*")) if p.is_file()}


# ------------------------------------------------------------------ SpendLogs (optional cross-check)

SPENDLOGS_KEY_ALIAS = "artex-owasp-runner"
SPENDLOGS_SQL = (
    "SELECT row_to_json(t)::text FROM (SELECT request_id AS litellm_call_id, model_id, model_group, spend, "
    "prompt_tokens, completion_tokens, \"startTime\", \"endTime\", status FROM \"LiteLLM_SpendLogs\" "
    "WHERE metadata->>'user_api_key_alias' = '" + SPENDLOGS_KEY_ALIAS + "') t;")
SUPERUSER_SQL = "SELECT rolsuper FROM pg_roles WHERE rolname = current_user;"


@dataclass(frozen=True)
class SpendResult:
    rows: list[dict] | None        # None when unavailable
    error_class: str | None        # refused | superuser | timeout | no_psql | error


# connector(dsn, sql, timeout_s) -> SpendResult. The DSN never leaves the connector.
Connector = Callable[[str, str, float], SpendResult]


def _dsn_env(dsn: str) -> dict[str, str]:
    """A postgres URL split into libpq env vars, so it never sits on a command line."""
    u = urlparse(dsn)
    env = {"PGHOST": u.hostname or "", "PGPORT": str(u.port or 5432), "PGUSER": unquote(u.username or ""),
           "PGPASSWORD": unquote(u.password or ""), "PGDATABASE": (u.path or "/").lstrip("/")}
    return {k: v for k, v in env.items() if v}


def psql_connector(dsn: str, sql: str, timeout_s: float) -> SpendResult:
    psql = shutil.which("psql")
    if psql is None:
        return SpendResult(None, "no_psql")
    env = dict(os.environ, **_dsn_env(dsn), PGCONNECT_TIMEOUT="10",
               PGOPTIONS="-c default_transaction_read_only=on -c statement_timeout=60000")
    try:
        p = subprocess.run([psql, "-X", "-At", "-v", "ON_ERROR_STOP=1", "-c", sql], env=env,
                           capture_output=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return SpendResult(None, "timeout")
    except OSError:
        return SpendResult(None, "no_psql")
    if p.returncode != 0:
        err = p.stderr.decode("utf-8", "replace").lower()
        return SpendResult(None, "refused" if ("connection" in err or "authentication" in err
                                               or "slots" in err) else "error")
    rows = []
    for ln in p.stdout.decode("utf-8", "replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln in ("t", "f"):
            rows.append({"rolsuper": ln == "t"})
            continue
        try:
            obj = json.loads(ln)
        except ValueError:
            return SpendResult(None, "error")
        rows.append(obj if isinstance(obj, dict) else {"value": obj})
    return SpendResult(rows, None)


def spendlogs(env_var: str | None, connector: Connector, timeout_s: float) -> tuple[str, list[dict]]:
    """("available" | "unavailable:<class>", rows). The env var's value is never returned or printed."""
    if not env_var:
        return "unavailable:not_requested", []
    dsn = os.environ.get(env_var, "")
    if not dsn:
        return "unavailable:absent", []
    su = connector(dsn, SUPERUSER_SQL, timeout_s)
    if su.rows is None:
        return f"unavailable:{su.error_class or 'error'}", []
    if any(r.get("rolsuper") is True for r in su.rows):
        return "unavailable:superuser", []
    res = connector(dsn, SPENDLOGS_SQL, timeout_s)
    if res.rows is None:
        return f"unavailable:{res.error_class or 'error'}", []
    return "available", res.rows


def spendlogs_crosscheck(ledger_rows: list[dict], spend_rows: list[dict]) -> dict:
    """Ledger rows (keyed by call_id) whose group or token counts disagree with SpendLogs.
    SpendLogs carries a deployment hash (model_id), not the name, so the group stands for the deployment."""
    by_id = {str(r.get("litellm_call_id")): r for r in spend_rows}
    seen = disagree = 0
    for r in ledger_rows:
        s = by_id.get(str(r.get("call_id")))
        if s is None:
            continue
        seen += 1
        if (str(s.get("model_group") or "") != str(r.get("group") or "")
                or int(s.get("prompt_tokens") or 0) != int(r.get("prompt_tokens") or 0)
                or int(s.get("completion_tokens") or 0) != int(r.get("completion_tokens") or 0)):
            disagree += 1
    return {"spendlogs_rows": len(spend_rows), "ledger_rows_found": seen, "disagree": disagree}
