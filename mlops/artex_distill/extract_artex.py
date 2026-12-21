"""Read-only extracts from the ARTEX Postgres container: one JSON object per line into raw/.

The SQL files under ``sql/`` select explicit columns only (never ``SELECT *``, never
``llm_profiles.api_key*`` / ``custom_headers`` / ``extra_body`` or ``llm_records`` bodies). Each runs
as ``psql -At`` inside the container with ``default_transaction_read_only=on``, bounded by a timeout.
Output goes straight to a file; nothing from stdout or stderr is echoed.

The runner is injected: ``runner(argv, stdin_bytes, timeout_s) -> RunResult``. Production uses
:func:`subprocess_runner`; tests pass a recording fake.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .errors import ArtexDistillError

SQL_DIR = Path(__file__).resolve().parent / "sql"
TABLES = ("meta", "tasks", "activity", "llm_usage", "exploration_nodes", "exploration_edges",
          "intercept_pending", "intercept_rules", "target_pins", "provider_text")
# Extracts of the router dataset (``router/sql``). Kept apart so the export's TABLES are unchanged.
ROUTER_SQL_DIR = Path(__file__).resolve().parent / "router" / "sql"
ROUTER_TABLES = ("llm_usage_router", "llm_context")
FORBIDDEN_SQL = ("select *", "api_key", "custom_headers", "extra_body", "request_body", "response_body",
                 "raw_request", "raw_response", "tool_input", "password")


@dataclass(frozen=True)
class RunResult:
    returncode: int
    stdout: bytes
    stderr: bytes


Runner = Callable[[Sequence[str], bytes, float], RunResult]


def psql_argv(distro: str = "Debian", container: str = "artex-postgres-1") -> list[str]:
    # wsl -e: no shell on the WSL side, so the $POSTGRES_* references reach the container's sh.
    return ["wsl", "-d", distro, "-e", "docker", "exec", "-i",
            "-e", "PGOPTIONS=-c default_transaction_read_only=on", container,
            "sh", "-c", 'exec psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -v ON_ERROR_STOP=1 -f -']


def subprocess_runner(argv: Sequence[str], stdin: bytes, timeout_s: float) -> RunResult:
    try:
        p = subprocess.run(list(argv), input=stdin, capture_output=True, timeout=timeout_s)
    except subprocess.TimeoutExpired as e:
        raise ArtexDistillError(f"psql timed out after {timeout_s:.0f}s") from e
    except OSError as e:
        raise ArtexDistillError(f"cannot start {argv[0]} ({e.strerror or e})") from e
    return RunResult(p.returncode, p.stdout, p.stderr)


def load_sql(table: str) -> bytes:
    base = ROUTER_SQL_DIR if table in ROUTER_TABLES else SQL_DIR
    text = (base / f"{table}.sql").read_text(encoding="utf-8")
    low = " ".join(line.split("--", 1)[0] for line in text.lower().splitlines())
    bad = [w for w in FORBIDDEN_SQL if w in low]
    if bad or not text.startswith(f"-- extract: {table}\n"):
        raise ArtexDistillError(f"sql/{table}.sql: forbidden column or bad header ({bad})")
    return text.encode("utf-8")


def _fetch_counted(runner: Runner, argv: Sequence[str], timeout_s: float, table: str,
                   tolerate_bad: bool) -> tuple[list[dict], bytes, int]:
    """Run one extract in memory: (rows, normalized JSONL bytes, non-object lines left out). Writes nothing.

    Raises on a non-zero exit, or on a line that is not a JSON object (fail-loud: a dropped row would
    change the candidate set). The one decision otherwise: with ``tolerate_bad`` (enrichment-only tables,
    where a missing row just leaves a join at ``none``) non-object lines are left out and counted.
    The error names the table and the exit code only -- psql's stderr can quote values, so it is never
    included.
    """
    res = runner(list(argv), load_sql(table), timeout_s)
    if res.returncode != 0:
        raise ArtexDistillError(f"extract {table}: psql exit {res.returncode} "
                                f"({len(res.stderr)} bytes on stderr, not shown)")
    body = res.stdout.replace(b"\r\n", b"\n")
    lines = [ln for ln in body.split(b"\n") if ln.strip()]
    rows, good, bad = [], [], 0
    for n, ln in enumerate(lines, start=1):
        try:
            obj = json.loads(ln)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            rows.append(obj)
            good.append(ln)
        elif tolerate_bad:
            bad += 1
        else:
            raise ArtexDistillError(f"extract {table}: line {n} is not a JSON object")
    return rows, b"".join(ln + b"\n" for ln in good), bad


def fetch(runner: Runner, argv: Sequence[str], timeout_s: float, table: str) -> tuple[list[dict], bytes]:
    """Strict in-memory extract of one table: (rows, normalized JSONL bytes). Writes nothing."""
    rows, data, _ = _fetch_counted(runner, argv, timeout_s, table, False)
    return rows, data


def extract(raw_dir: Path, runner: Runner, argv: Sequence[str] | None = None,
            timeout_s: float = 120.0, tables: Sequence[str] = TABLES,
            tolerate_bad: Sequence[str] = ()) -> dict[str, dict]:
    """Run every extract; write ``raw/artex_<table>.jsonl``. Returns {table: {rows, extract_sha256}}.

    A table named in ``tolerate_bad`` also reports ``bad_json`` (the key is present only for those tables).
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    argv = list(argv or psql_argv())
    out: dict[str, dict] = {}
    for table in tables:
        rows, data, bad = _fetch_counted(runner, argv, timeout_s, table, table in tolerate_bad)
        (raw_dir / f"artex_{table}.jsonl").write_bytes(data)
        out[table] = {"rows": len(rows), "extract_sha256": hashlib.sha256(data).hexdigest()}
        if table in tolerate_bad:
            out[table]["bad_json"] = bad
    return out


def read_extract(raw_dir: Path, table: str) -> list[dict]:
    path = Path(raw_dir) / f"artex_{table}.jsonl"
    # split on LF only: str.splitlines() also breaks on U+2028 / U+0085 inside JSON strings
    return [json.loads(ln) for ln in path.read_bytes().decode("utf-8").split("\n") if ln.strip()]
