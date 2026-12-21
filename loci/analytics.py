"""
DuckDB-powered analytics over Loci's existing JSONL investigation files.

Zero migration cost: queries existing JSONL files directly using
DuckDB's read_ndjson_auto() function.

Install optional dep: pip install duckdb  (or pip install loci[analytics])
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import duckdb
    _DUCKDB_AVAILABLE = True
except ImportError:
    _DUCKDB_AVAILABLE = False


def _get_memory_dir() -> Path:
    """Get Loci memory directory from environment or default."""
    env = os.getenv("LOCI_MEMORY_DIR") or os.getenv("MEMORY_DIR")
    if env:
        return Path(env)
    return Path.home() / ".loci" / "memory-sessions"


def _findings_glob(memory_dir: Path) -> str:
    """Return glob pattern for all findings.jsonl files under memory_dir."""
    return str(memory_dir / "*" / "findings.jsonl")


def is_available() -> bool:
    return _DUCKDB_AVAILABLE


# The only fields the queries below read.
_FIELDS = ("id", "type", "text", "confidence", "numeric_confidence", "created_at", "created_at_ts", "ts",
           "resolution", "source", "record_type")


def _source(glob: str) -> str:
    """Every JSON object line of the matched files, each parsed on its own.

    DuckDB's NDJSON reader parses across newlines, so a truncated line swallowed the good record after it, and one
    bad file failed the query for every investigation. Reading whole lines as text avoids both, and needs no schema
    sampling. Every field comes back as VARCHAR (NULL when absent); unreadable and non-object lines are left out.
    """
    fields = ", ".join(f"json_extract_string(obj, '$.{f}') AS {f}" for f in _FIELDS)
    # The delimiter is a control byte that valid JSON cannot contain, so each line is one value. `obj` is the line
    # only when it parses: DuckDB may evaluate the fields before the filter, so they must never see a bad line.
    lines = (f"read_csv('{glob}', columns={{'line': 'VARCHAR'}}, delim='\x01', quote='', escape='', header=false, "
             "auto_detect=false, strict_mode=false, ignore_errors=true, max_line_size=33554432, filename=true)")
    parsed = f"(SELECT filename, CASE WHEN json_valid(line) THEN line END AS obj FROM {lines})"
    return f"(SELECT filename, {fields} FROM {parsed} WHERE json_type(obj) = 'OBJECT')"


def _is_no_files(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "no files found" in msg or "no such file" in msg or "could not open" in msg


# A finding's creation time as a naive UTC TIMESTAMP, from whichever field it has.
# Text timestamps go through TIMESTAMPTZ so an offset is applied, not dropped (needs _connect's UTC session).
_CREATED = ("COALESCE(TRY_CAST(created_at AS TIMESTAMPTZ) AT TIME ZONE 'UTC', "
            "epoch_ms(TRY_CAST(created_at_ts AS BIGINT) * 1000), TRY_CAST(ts AS TIMESTAMPTZ) AT TIME ZONE 'UTC')")


def _connect() -> Any:
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone='UTC'")  # a time with no offset is UTC, not this machine's local time
    return con


def _not_access_row() -> str:
    # findings.jsonl also holds record_type='access' rows (a read log, not findings).
    # A quarantine investigation (directory q__*, any case) is never searchable.
    return ("COALESCE(record_type, '') <> 'access' AND NOT starts_with(lower(regexp_extract("
            "replace(filename, '\\', '/'), '([^/]+)/[^/]+$', 1)), 'q__')")


def cross_investigation_search(
    query_text: str | None = None,
    min_confidence: float | None = None,
    finding_type: str | None = None,
    days: int | None = None,
    limit: int = 50,
    memory_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Search findings across ALL investigations using DuckDB.

    Much faster than Python JSONL iteration for cross-investigation queries:
    DuckDB applies columnar pushdown instead of full-file Python scans.

    Falls back gracefully if duckdb not installed (raises ImportError so
    callers can surface a clear install message).

    Returns list of finding dicts with ``investigation_id`` injected.
    """
    if not _DUCKDB_AVAILABLE:
        raise ImportError("duckdb not installed: pip install duckdb")

    mdir = memory_dir or _get_memory_dir()
    glob = _findings_glob(mdir)

    con = _connect()
    try:
        conditions: list[str] = [_not_access_row()]
        params: list[Any] = []
        if min_confidence is not None:
            conditions.append("TRY_CAST(numeric_confidence AS DOUBLE) >= ?")
            params.append(min_confidence)
        if finding_type is not None:
            conditions.append('"type" = ?')
            params.append(finding_type)
        if days is not None:
            # days is validated as int before interpolation — no injection risk.
            conditions.append(f"{_CREATED} >= (CURRENT_TIMESTAMP AT TIME ZONE 'UTC') - INTERVAL {int(days)} DAY")
        if query_text is not None:
            conditions.append("text ILIKE ?")
            params.append(f"%{query_text}%")

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
        params.append(limit)

        sql = f"""
            SELECT
                filename,
                id,
                "type",
                text,
                confidence,
                TRY_CAST(numeric_confidence AS DOUBLE) AS numeric_confidence,
                strftime({_CREATED}, '%Y-%m-%dT%H:%M:%SZ') AS created_at,
                resolution,
                source
            FROM {_source(glob)}
            {where_clause}
            ORDER BY TRY_CAST(numeric_confidence AS DOUBLE) DESC NULLS LAST, {_CREATED} DESC NULLS LAST
            LIMIT ?
        """
        rows = con.execute(sql, params).fetchall()
        cols = [d[0] for d in con.description]
    except Exception as exc:  # noqa: BLE001
        # Glob matched no files (empty memory_dir) or DuckDB I/O error.
        if _is_no_files(exc):
            return []
        raise
    finally:
        con.close()

    results = []
    for row in rows:
        d = dict(zip(cols, row))
        fname = d.pop("filename", "")
        try:
            d["investigation_id"] = Path(fname).parent.name
        except Exception:  # noqa: BLE001
            d["investigation_id"] = None
        results.append(d)

    return results


def cross_investigation_stats(
    memory_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Aggregate statistics across all investigations.

    Returns total findings count, distinct investigation count,
    average confidence, and counts by resolution state.
    """
    if not _DUCKDB_AVAILABLE:
        raise ImportError("duckdb not installed: pip install duckdb")

    mdir = memory_dir or _get_memory_dir()
    glob = _findings_glob(mdir)

    con = _connect()
    try:
        # COUNT(DISTINCT filename) counts distinct investigation directories
        # because each investigation contributes exactly one findings.jsonl.
        sql = f"""
            SELECT
                COUNT(*) AS total_findings,
                COUNT(DISTINCT filename) AS investigation_count,
                AVG(TRY_CAST(numeric_confidence AS DOUBLE)) AS avg_confidence,
                COUNT(*) FILTER (WHERE resolution = 'open') AS open_count,
                COUNT(*) FILTER (WHERE resolution = 'resolved') AS resolved_count
            FROM {_source(glob)}
            WHERE {_not_access_row()}
        """
        row = con.execute(sql).fetchone()
        cols = [d[0] for d in con.description]
        return dict(zip(cols, row))
    except Exception as exc:  # noqa: BLE001
        if _is_no_files(exc):
            return {"total_findings": 0, "investigation_count": 0}
        return {"error": str(exc), "available": False}
    finally:
        con.close()
