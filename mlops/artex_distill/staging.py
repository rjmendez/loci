"""Check a staging folder against a manifest before ARTEX is started on it, and write that manifest.

A staged file is a copy, and a copy can be wrong without an error: a 10 KB stub was once staged under the name of
the 148 MB original, and a hard link to a file outside the folder once stopped ARTEX from starting. So the manifest
is taken from the source, never from the staged copy, and the folder is refused unless it holds exactly that.

  stage-manifest   source folder -> JSONL, one {"path", "sha256", "size", "source"} per file
  stage-check      staging folder + manifest (+ slate) -> accepted, or refused with every problem found:
                     missing, size, hash        a listed file is not there, or is not the source's
                     unlisted                   a file or link the manifest does not name
                     link_leaves_folder         a symbolic link or junction that ends outside the folder
                     hard_link_outside          the file has another name outside the folder
                     hard_links_unknown         the file system does not report link counts
                     not_a_file                 a pipe, socket or device, or a listed path that is no regular file
                     goal_file_not_listed       a goal of the slate names a file the manifest does not
                     goal_names_no_file         a goal of the slate names no file
                     no_goals                   the slate holds no goal line at all

Run stage-check where ARTEX will read the folder (inside WSL for a folder there): a network view of the folder need
not show links. stdout carries counts and hashes; the paths are in the report file. Nothing is changed or followed.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Iterable

from .anchors import safe_rel
from .errors import ArtexDistillError
from .gate import load_gate
from .readiness import path_file

KEYS = {"path", "sha256", "size", "source"}
CHUNK = 1 << 20


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def _is_link(entry: os.DirEntry) -> bool:
    """A symbolic link, or a Windows junction (DirEntry.is_junction needs Python 3.12)."""
    return entry.is_symlink() or \
        getattr(os.lstat(entry.path), "st_reparse_tag", 0) == getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def walk(root: Path) -> tuple[list[Path], list[Path]]:
    """(every entry that is no folder, links to folders included; every link). A link is never entered."""
    files, links, todo = [], [], [Path(root)]
    while todo:
        with os.scandir(todo.pop()) as it:
            for e in it:
                if _is_link(e):
                    links.append(Path(e.path))
                if e.is_dir(follow_symlinks=False) and not _is_link(e):
                    todo.append(Path(e.path))
                else:
                    files.append(Path(e.path))
    return sorted(files), sorted(links)


def _folder(path: Path, what: str) -> Path:
    p = Path(path)
    if not p.is_dir():
        raise ArtexDistillError(f"{what} is not a folder: {p}")
    return p.resolve()


# ------------------------------------------------------------------ manifest

def build(root: Path, source: str, paths: Iterable[str] = ()) -> list[dict]:
    """Rows for the named files of the source folder, or for all of them."""
    if not source.strip():
        raise ArtexDistillError("stage-manifest: --source must say where the files come from")
    root = _folder(root, "stage-manifest: --from")
    wanted = sorted(set(paths)) or [f.relative_to(root).as_posix() for f in walk(root)[0]]
    rows = []
    for rel in wanted:
        f = root / rel
        if not safe_rel(rel) or not f.is_file() or not f.resolve().is_relative_to(root):
            raise ArtexDistillError(f"stage-manifest: not a file inside the source folder: {rel}")
        rows.append({"path": PurePosixPath(rel).as_posix(), "sha256": _sha256(f), "size": f.stat().st_size,
                     "source": source.strip()})
    if not rows:
        raise ArtexDistillError("stage-manifest: the source folder holds no file")
    return rows


def dump(rows: Iterable[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def load(path: Path) -> dict[str, dict]:
    """{path: row}. A manifest with one bad line is no manifest."""
    try:
        lines = Path(path).read_text(encoding="utf-8").split("\n")
    except (OSError, UnicodeDecodeError) as e:
        raise ArtexDistillError(f"staging manifest {Path(path).name}: cannot read ({type(e).__name__})") from e
    out: dict[str, dict] = {}
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            r = None
        if not (isinstance(r, dict) and set(r) == KEYS and safe_rel(r["path"])
                and PurePosixPath(r["path"]).as_posix() == r["path"] and type(r["size"]) is int and r["size"] >= 0
                and isinstance(r["sha256"], str) and len(r["sha256"]) == 64 and set(r["sha256"]) <= set("0123456789abcdef")
                and isinstance(r["source"], str) and r["source"].strip()):
            raise ArtexDistillError(f"staging manifest {Path(path).name}: line {n} needs a relative path, sha256, size "
                                    "and source, and nothing else")
        if r["path"] in out:
            raise ArtexDistillError(f"staging manifest {Path(path).name}: line {n} repeats a path")
        out[r["path"]] = r
    if not out:
        raise ArtexDistillError(f"staging manifest {Path(path).name}: it lists no file")
    return out


# ------------------------------------------------------------------ check

def check(folder: Path, manifest: dict[str, dict]) -> list[dict]:
    """Every problem, as {"problem", "path", ...}. Empty: the folder holds exactly what the manifest lists."""
    root = _folder(folder, "stage-check: --staged")
    files, links = walk(root)
    names = {f.relative_to(root).as_posix(): f for f in files}
    out = [{"problem": "unlisted", "path": n} for n in names if n not in manifest]
    out += [{"problem": "link_leaves_folder", "path": f.relative_to(root).as_posix()} for f in links
            if not Path(os.path.realpath(f)).is_relative_to(root)]
    linked = {f for f in links}
    stats = {n: os.lstat(f) for n, f in names.items() if f not in linked}
    inside = Counter((s.st_dev, s.st_ino) for s in stats.values())
    for n, s in stats.items():
        if not stat.S_ISREG(s.st_mode):
            out.append({"problem": "not_a_file", "path": n})
        elif s.st_nlink < 1:
            out.append({"problem": "hard_links_unknown", "path": n})
        elif s.st_nlink > inside[s.st_dev, s.st_ino]:
            out.append({"problem": "hard_link_outside", "path": n, "names": s.st_nlink, "inside": inside[s.st_dev, s.st_ino]})
    bad = {p["path"] for p in out if p["problem"] in ("link_leaves_folder", "not_a_file")}
    for n, row in manifest.items():
        f = root / n
        if n in bad:                                # what it leads to is not read
            continue
        if n not in names and not f.exists():
            out.append({"problem": "missing", "path": n})
        elif n not in names or not f.is_file():     # a folder, a link to one, or a path that runs through a link
            out.append({"problem": "not_a_file", "path": n})
        elif f.stat().st_size != row["size"]:
            out.append({"problem": "size", "path": n, "want": row["size"], "got": f.stat().st_size})
        elif _sha256(f) != row["sha256"]:
            out.append({"problem": "hash", "path": n})
    return sorted(out, key=lambda p: (p["path"], p["problem"]))


def check_goals(slate: Path, manifest: dict[str, dict], prefix: str = "") -> tuple[int, list[dict]]:
    """(goal lines read, problems). ``prefix``: the folder of the manifest the goals' paths start from."""
    try:
        goals = load_gate().parse_slate(Path(slate))
    except (OSError, UnicodeDecodeError) as e:
        raise ArtexDistillError(f"slate {Path(slate).name}: cannot read ({type(e).__name__})") from e
    if not goals:
        return 0, [{"problem": "no_goals", "path": Path(slate).name}]
    out = []
    for g in goals:
        file = path_file(g["anchor"])
        if not file:
            out.append({"problem": "goal_names_no_file", "path": "", "gid": g["gid"]})
        elif str(PurePosixPath(prefix) / file) not in manifest:
            out.append({"problem": "goal_file_not_listed", "path": file, "gid": g["gid"]})
    return len(goals), out


# ------------------------------------------------------------------ commands

def add_parser(sub) -> None:
    m = sub.add_parser("stage-manifest", help="list the files to stage, with hash and size, from their source folder")
    m.add_argument("--from", dest="root", required=True, type=Path, help="the source folder, not the staged copy")
    m.add_argument("--source", required=True, help="where the files come from, e.g. repo@commit; kept in every row")
    m.add_argument("--path", action="append", default=[], help="a file below --from (default: all of them)")
    m.add_argument("--out", required=True, type=Path, help="a new file, outside the staging folder")
    c = sub.add_parser("stage-check", help="refuse a staging folder that is not exactly what the manifest lists")
    c.add_argument("--staged", required=True, type=Path)
    c.add_argument("--manifest", required=True, type=Path)
    c.add_argument("--slate", action="append", default=[], type=Path, help="every goal's file must be in the manifest")
    c.add_argument("--goal-root", default="", help="folder of the manifest the goals' paths start from")
    c.add_argument("--report", type=Path, help="problems as JSONL (default <manifest>.problems.jsonl)")


def run_manifest(a) -> dict:
    rows = build(a.root, a.source, a.path)
    data = dump(rows)
    try:
        with open(a.out, "xb") as f:
            f.write(data)
    except OSError as e:
        raise ArtexDistillError(f"stage-manifest: cannot write a new {Path(a.out).name} ({e.strerror})") from e
    return {"schema": "artex-stage-manifest/v1", "files": len(rows), "bytes": sum(r["size"] for r in rows),
            "manifest_sha256": hashlib.sha256(data).hexdigest()}


def run_check(a) -> tuple[dict, int]:
    """(aggregates, exit code): 0 accepted, 1 refused."""
    manifest = load(a.manifest)
    problems, goals = check(a.staged, manifest), 0
    for s in a.slate:
        n, more = check_goals(s, manifest, a.goal_root)
        goals, problems = goals + n, problems + more
    out = {"schema": "artex-stage-check/v1", "accepted": not problems, "files": len(manifest), "goals": goals,
           "manifest_sha256": _sha256(a.manifest), "problems": dict(sorted(Counter(p["problem"] for p in problems).items()))}
    if problems:
        report = a.report or Path(a.manifest).with_name(Path(a.manifest).name + ".problems.jsonl")
        report.write_bytes(dump(problems))
        out["report"] = report.name
    return out, 1 if problems else 0
