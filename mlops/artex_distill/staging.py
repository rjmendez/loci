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
                     changed_during_check       a file replaced, added, removed or relinked while it was checked
                     goal_file_not_listed       a goal of the slate names a file the manifest does not
                     goal_names_no_file         a goal of the slate names no file
                     no_goals                   the slate holds no goal line at all

Containment is decided by file identity (device and file number), never by path text. An accepted folder was as
listed for the whole check, not afterwards: ARTEX must read a snapshot of it (a copy nothing else writes), or the
check must run again where the folder is consumed.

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


def _identity(st: os.stat_result) -> tuple:
    """Which file this is: device and file number (on Windows the volume serial and file id)."""
    return st.st_dev, st.st_ino


def _same(a: os.stat_result, b: os.stat_result) -> bool:
    """The same file with the same content, as far as metadata tells."""
    return _identity(a) == _identity(b) and (a.st_size, a.st_mtime_ns) == (b.st_size, b.st_mtime_ns)


def _open(path: Path, follow: bool = False) -> int:
    """A read-only handle; a link is followed only when ``follow``. Every file this module reads is opened here, and
    its size and hash are read through that handle (tests wrap this to see which files were opened)."""
    return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0) | (0 if follow else getattr(os, "O_NOFOLLOW", 0)))


def _hash_fd(fd: int) -> str:
    h = hashlib.sha256()
    while block := os.read(fd, CHUNK):
        h.update(block)
    return h.hexdigest()


def inside(path: Path, root_id: tuple) -> bool:
    """Is the real location of ``path`` within the folder whose identity is ``root_id``? Decided by the identities of
    its real ancestors, never by path text: Windows compares path text without regard to case, so a sibling folder
    named with another letter that folds to the same one would pass a text test."""
    real = Path(os.path.realpath(path))
    for q in (real, *real.parents):
        try:
            if _identity(os.stat(q)) == root_id:
                return True
        except OSError:
            continue
    return False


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


def _root_id(root: Path) -> tuple:
    return _identity(os.stat(root))


# ------------------------------------------------------------------ manifest

def build(root: Path, source: str, paths: Iterable[str] = ()) -> list[dict]:
    """Rows for the named files of the source folder, or for all of them."""
    if not source.strip():
        raise ArtexDistillError("stage-manifest: --source must say where the files come from")
    root = _folder(root, "stage-manifest: --from")
    wanted = sorted({PurePosixPath(p).as_posix() for p in paths}) or [f.relative_to(root).as_posix() for f in walk(root)[0]]
    rows = []
    for rel in wanted:
        f = root / rel
        if not safe_rel(rel) or not f.is_file() or not inside(f, _root_id(root)):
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
    return read(path)[0]


def read(path: Path) -> tuple[dict[str, dict], str]:
    """({path: row}, sha256 of exactly the bytes parsed): the file is read once."""
    try:
        data = Path(path).read_bytes()
        lines = data.decode("utf-8").split("\n")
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
    return out, hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ check

def _snapshot(root: Path) -> dict[str, tuple]:
    """name -> (link target or '', what lstat says, what stat says or None). Taken before and after the check."""
    files, links = walk(root)
    out = {}
    for f in files:
        name = f.relative_to(root).as_posix()
        try:
            target = os.readlink(f) if f in links else ""
        except OSError:
            target = "?"
        try:
            st = os.stat(f)
        except OSError:
            st = None
        out[name] = (target, os.lstat(f), st)
    return out


def _unchanged(a: tuple, b: tuple) -> bool:
    return a[0] == b[0] and _same(a[1], b[1]) and (a[2] is None) == (b[2] is None) and (a[2] is None or _same(a[2], b[2]))


def check(folder: Path, manifest: dict[str, dict]) -> list[dict]:
    """Every problem, as {"problem", "path", ...}. Empty: the folder holds exactly what the manifest lists.

    Each file is opened once; its identity, size and time are compared with what the folder listing saw, and its
    size and hash are read through that handle, so a file swapped in before the open is never read. Then the folder
    is listed a second time: a file that was replaced, added, removed or relinked during the check is ``changed_during_check``.
    That proves the folder was as listed for the whole check, not afterwards: ARTEX must read a snapshot (a copy made
    after this check that nothing else writes), or this check must run again where it consumes the folder."""
    root = _folder(folder, "stage-check: --staged")
    root_id = _root_id(root)
    before = _snapshot(root)
    links = {n for n, (target, _, _) in before.items() if target}
    out = [{"problem": "unlisted", "path": n} for n in before if n not in manifest]
    out += [{"problem": "link_leaves_folder", "path": n} for n in sorted(links) if not inside(root / n, root_id)]
    inside_count = Counter(_identity(lst) for n, (_, lst, _) in before.items() if n not in links)
    for n, (_, lst, _) in before.items():
        if n in links:
            continue
        if not stat.S_ISREG(lst.st_mode):
            out.append({"problem": "not_a_file", "path": n})
        elif lst.st_nlink < 1:
            out.append({"problem": "hard_links_unknown", "path": n})
        elif lst.st_nlink > inside_count[_identity(lst)]:
            out.append({"problem": "hard_link_outside", "path": n, "names": lst.st_nlink,
                        "inside": inside_count[_identity(lst)]})
    bad = {p["path"] for p in out if p["problem"] in ("link_leaves_folder", "not_a_file")}
    for n, row in manifest.items():
        if n in bad:                                # what it leads to is never opened
            continue
        seen = before.get(n)
        if seen is None:
            out.append({"problem": "missing" if not os.path.lexists(root / n) else "not_a_file", "path": n})
            continue
        if seen[2] is None or not stat.S_ISREG(seen[2].st_mode):   # a link to a folder, or a dangling one
            out.append({"problem": "not_a_file", "path": n})
            continue
        try:
            fd = _open(root / n, follow=n in links)        # a link here stays inside: checked above
        except OSError:
            out.append({"problem": "changed_during_check", "path": n})
            continue
        try:
            first = os.fstat(fd)
            if not _same(first, seen[2]):
                out.append({"problem": "changed_during_check", "path": n})
            elif first.st_size != row["size"]:
                out.append({"problem": "size", "path": n, "want": row["size"], "got": first.st_size})
            else:
                if _hash_fd(fd) != row["sha256"]:
                    out.append({"problem": "hash", "path": n})
        finally:
            os.close(fd)
    after = _snapshot(root)
    flagged = {(p["path"], p["problem"]) for p in out}
    for n in sorted(set(before) | set(after)):
        if (n not in before or n not in after or not _unchanged(before[n], after[n])) \
                and (n, "changed_during_check") not in flagged:
            out.append({"problem": "changed_during_check", "path": n})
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
    manifest, digest = read(a.manifest)
    report = Path(a.report or Path(a.manifest).with_name(Path(a.manifest).name + ".problems.jsonl"))
    _not_an_input(report, [Path(a.manifest), *map(Path, a.slate)], Path(a.staged))
    problems, goals = check(a.staged, manifest), 0
    for s in a.slate:
        n, more = check_goals(s, manifest, a.goal_root)
        goals, problems = goals + n, problems + more
    out = {"schema": "artex-stage-check/v1", "accepted": not problems, "files": len(manifest), "goals": goals,
           "manifest_sha256": digest, "problems": dict(sorted(Counter(p["problem"] for p in problems).items()))}
    if problems:
        report.write_bytes(dump(problems))
    out["report_written"] = bool(problems)          # the path is the caller's: it stays off stdout
    return out, 1 if problems else 0


def _not_an_input(report: Path, inputs: list[Path], staged: Path) -> None:
    """The report must not overwrite an input or land in the folder being checked."""
    rid = _identity(os.stat(report)) if report.exists() else None
    for p in inputs:
        if rid is not None and p.exists() and _identity(os.stat(p)) == rid:
            raise ArtexDistillError("stage-check: --report would overwrite an input")
    if staged.is_dir() and inside(report.parent if not report.exists() else report, _root_id(staged)):
        raise ArtexDistillError("stage-check: --report must be outside the staging folder")
