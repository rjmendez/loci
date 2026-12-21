"""Tool verification of anchors and span paths against the pinned tree.

An anchor string ``file:symbol`` was written by a provider. It may enter a row only as what the
pinned tree confirms: the file exists there and, for a text file, the symbol occurs in it. For a
binary image the symbol (a disassembly location) cannot be confirmed by the bytes, so only the file
is kept and the symbol is dropped.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

PATH_MARKER = re.compile(r"Path:\s*(\S+)")
CK_MARKER = re.compile(r"\[ck:([0-9a-fA-F]{6,})\]")
HEX_KEY = re.compile(r"[0-9a-f]{6,64}")
RANGE_RE = re.compile(r"\d+(?:-\d+)?|image")


def safe_rel(path: str) -> bool:
    if not isinstance(path, str) or not path or "\\" in path or ":" in path:
        return False
    p = PurePosixPath(path)
    return not p.is_absolute() and ".." not in p.parts


def repo_file(repo_root: Path | None, rel: str) -> Path | None:
    if repo_root is None or not safe_rel(rel):
        return None
    f = Path(repo_root) / rel
    return f if f.is_file() else None


def file_sha8(f: Path) -> str:
    return hashlib.sha256(f.read_bytes()).hexdigest()[:8]


def is_binary(data: bytes) -> bool:
    return b"\0" in data[:4096]


def subsystem_of(file: str | None) -> str | None:
    """The top-level directory of a repo path; None for a file with no directory (the whole name is not one)."""
    head, sep, _ = (file or "").partition("/")
    return head if sep and head else None


@dataclass(frozen=True)
class Anchor:
    file: str
    symbol: str | None          # None when the file is a binary image (symbol dropped)
    file_sha8: str

    @property
    def text(self) -> str:
        return f"{self.file}:{self.symbol}" if self.symbol else self.file

    @property
    def subsystem(self) -> str | None:
        return subsystem_of(self.file)


def verify_anchor(repo_root: Path | None, anchor: str | None) -> Anchor | None:
    """The longest-prefix split ``file:symbol`` whose file exists; None when unverifiable."""
    if not anchor or repo_root is None:
        return None
    cuts = [i for i, ch in enumerate(anchor) if ch == ":"]
    for i in reversed(cuts):
        f = repo_file(repo_root, anchor[:i])
        if f is None:
            continue
        sym, data = anchor[i + 1:], f.read_bytes()
        if is_binary(data):
            return Anchor(anchor[:i], None, file_sha8(f))
        if sym and sym.encode("utf-8") in data:
            return Anchor(anchor[:i], sym, file_sha8(f))
        return None
    return None


def parse_goal_anchor(goal_text: str | None) -> tuple[str | None, str | None]:
    """(anchor, claim_key) parsed from a goal line by marker; values are verified separately."""
    if not goal_text:
        return None, None
    m = PATH_MARKER.search(goal_text)
    anchor = m.group(1).rstrip(".,;|") if m else None
    k = CK_MARKER.search(goal_text)
    return anchor, (k.group(1).lower() if k else None)
