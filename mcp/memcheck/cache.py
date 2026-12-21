"""Persistent cache for the LLM contradiction pass: finding embeddings and judge replies.

Findings are append-only, so the same texts and the same pairs come back on every
memory_self_check run. Without a cache each run re-embedded every finding (~0.25 s a
text on the live host) and re-judged every same-subject pair (5-31 s a call).

Keys are sha256 over the model and the exact input (the text, or the full judge
prompt), so a changed finding, prompt or model is a miss. The judge "model" is the
whole provider chain call_llm would try (``memcheck.llm.judge_chain``), because the
reply may come from any provider in it; each judge row also stores ``answered_by``,
the provider and model that wrote it. The key cannot see a LiteLLM proxy remapping
an alias (e.g. ``loci-local``) to another model behind it: the chain names the alias.
A reply from llm_gateway's direct-Ollama fallback (proxy unreachable) is therefore
never cached (contradiction_llm skips it). Stdlib sqlite3. Fail-open: any cache error,
or a row that does not decode, reads as a miss; a bad row is deleted and a failed
write is dropped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from array import array
from pathlib import Path
from typing import Optional

__all__ = ["MemcheckCache"]

_log = logging.getLogger("memcheck.cache")


def _key(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", "surrogatepass"))
        h.update(b"\x00")
    return h.hexdigest()


class MemcheckCache:
    def __init__(self, path: Path, *, embed_model: str, judge_model: str,
                 judge_retry_s: float = 6 * 3600.0):
        self.path = Path(path)
        # A pair the judge failed on (every provider timed out or declined) is not
        # retried until this many seconds have passed: each failure costs a full call
        # timeout, and a pair that fails tends to fail again on the same backends.
        self.judge_retry_s = judge_retry_s
        self.embed_model = embed_model
        self.judge_model = judge_model
        self._lock = threading.Lock()
        self._db: Optional[sqlite3.Connection] = None

    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(str(self.path), timeout=10, check_same_thread=False)
            db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS judge (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            db.commit()
            self._db = db
        return self._db

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def get_vectors(self, texts: list[str]) -> list[Optional[list[float]]]:
        keys = [_key("emb", self.embed_model, t) for t in texts]
        found: dict = {}
        try:
            with self._lock:
                db = self._conn()
                for i in range(0, len(keys), 500):
                    chunk = keys[i:i + 500]
                    q = "SELECT k, v FROM emb WHERE k IN (%s)" % ",".join("?" * len(chunk))
                    found.update(db.execute(q, chunk).fetchall())
        except Exception as exc:  # noqa: BLE001 - fail-open: a cache error is a miss
            _log.warning("memcheck cache read failed, treating as miss: %r", exc)
            return [None] * len(texts)
        out: list[Optional[list[float]]] = []
        bad: list = []
        for k in keys:
            blob = found.get(k)
            vec = None
            if blob is not None:
                try:
                    vec = array("d", blob).tolist()
                except (TypeError, ValueError) as exc:
                    _log.warning("memcheck cache: corrupt embedding row, treating as miss: %r", exc)
                    bad.append((k,))
                if vec == []:          # an empty blob decodes, but is no vector: a bad row
                    bad.append((k,))
            out.append(vec or None)
        self._write("DELETE FROM emb WHERE k = ?", bad)
        return out

    def put_vectors(self, texts: list[str], vectors: list[list[float]]) -> None:
        rows = [(_key("emb", self.embed_model, t), array("d", v).tobytes())
                for t, v in zip(texts, vectors) if v]
        self._write("INSERT OR REPLACE INTO emb (k, v) VALUES (?, ?)", rows)

    def get_judgement(self, prompt: str) -> Optional[dict]:
        k = _key("judge", self.judge_model, prompt)
        try:
            with self._lock:
                row = self._conn().execute("SELECT v FROM judge WHERE k = ?", (k,)).fetchone()
        except Exception as exc:  # noqa: BLE001
            _log.warning("memcheck cache read failed, treating as miss: %r", exc)
            return None
        if not row:
            return None
        try:
            value = json.loads(row[0])
        except (TypeError, ValueError) as exc:
            value = exc
        if not isinstance(value, dict):
            _log.warning("memcheck cache: corrupt judge row, treating as miss: %r", value)
            self._write("DELETE FROM judge WHERE k = ?", [(k,)])
            return None
        return value

    def judge_failed_recently(self, entry: Optional[dict]) -> bool:
        """True if ``entry`` is a failure marker still inside the retry window."""
        if not entry or not entry.get("failed"):
            return False
        return time.time() - float(entry.get("at", 0)) < self.judge_retry_s

    def put_judge_failure(self, prompt: str) -> None:
        self.put_judgement(prompt, {"failed": True, "at": time.time()})

    def put_judgement(self, prompt: str, parsed: dict) -> None:
        self._write("INSERT OR REPLACE INTO judge (k, v) VALUES (?, ?)",
                    [(_key("judge", self.judge_model, prompt), json.dumps(parsed))])

    def _write(self, sql: str, rows: list) -> None:
        if not rows:
            return
        try:
            with self._lock:
                db = self._conn()
                db.executemany(sql, rows)
                db.commit()
        except Exception as exc:  # noqa: BLE001 - a lost cache write only costs a recompute
            _log.warning("memcheck cache write failed, dropped: %r", exc)
