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
                     changed_during_check       a file replaced, added, removed, relinked or hard-linked while it
                                                was checked
                     snapshot_not_read_only     --snapshot: the file system kept the copy writable (or part of it is
                                                unreadable)
                     snapshot_write_failed      --snapshot: a file could not be copied in full
                     goal_file_not_listed       a goal of the slate names a file the manifest does not
                     goal_names_no_file         a goal of the slate names no file
                     no_goals                   the slate holds no goal line at all

Containment is decided by file identity (device and file number), never by path text.

What it guarantees, and what not. At check time it detects accidental corruption: a wrong, truncated or stub file,
a missing or unlisted one, and links or hard links that leave the folder. With ``--snapshot DIR`` it also hands
ARTEX exactly the bytes it hashed: every listed file is copied to DIR from the same reads that are hashed (written
in full, or the snapshot is refused and removed). DIR must be new; it is made read-only once accepted and removed
when refused or on any error. It does NOT defend against a writer who can write the staged folder, DIR or DIR's
parent while it runs or afterwards: no check inside this process can. So the stager is trusted, the untrusted
worker cannot write there, and ARTEX must consume DIR from a folder only the trusted stager can write.

Run stage-check where ARTEX will read the folder (inside WSL for a folder there): a network view of the folder need
not show links. stdout carries counts and hashes; the paths are in the report file. The staged folder is never
changed and no link in it is followed out of it.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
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


def _read(fd: int) -> bytes:
    return os.read(fd, CHUNK)


def _write_all(fd: int, data: bytes) -> None:
    """os.write may write less than it is given: write the rest, and fail on a write that makes no progress."""
    view = memoryview(data)
    while view:
        n = _write(fd, view)
        if n <= 0:
            raise OSError("a write to the snapshot made no progress")
        view = view[n:]


def _write(fd: int, data) -> int:
    return os.write(fd, data)


def _hash_fd(fd: int, out: Path | None = None) -> str:
    """sha256 of what the handle reads. With ``out``, the very bytes hashed are also written to that new file:
    what was checked is what is copied, whatever happens to the source meanwhile."""
    h = hashlib.sha256()
    dst = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0) |
                  getattr(os, "O_NOFOLLOW", 0), 0o600) if out else None
    try:
        while block := _read(fd):
            h.update(block)
            if dst is not None:
                _write_all(dst, block)
    finally:
        if dst is not None:
            os.close(dst)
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
    wanted = sorted({_canonical(root, p) for p in paths}) or [f.relative_to(root).as_posix() for f in walk(root)[0]]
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


def _canonical(root: Path, rel: str) -> str:
    """The name the folder lists for ``rel``: "./a", "A" on a folder that ignores case and a short 8.3 name all
    become one row. Each part not listed as written is replaced by the listed entry that is the same file; a hard link
    is listed under its own name, so it stays a row of its own."""
    rel = PurePosixPath(rel).as_posix()
    if not safe_rel(rel):
        return rel
    at, out = root, []
    for part in PurePosixPath(rel).parts:
        try:
            names = os.listdir(at)
            if part not in names:
                want = os.lstat(at / part)
                part = next((n for n in names if os.path.samestat(os.lstat(at / n), want)), part)
        except OSError:
            return rel                                   # not there: build says so
        out.append(part)
        at = at / part
    return "/".join(out)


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
    return a[0] == b[0] and _same(a[1], b[1]) and a[1].st_nlink == b[1].st_nlink and (a[2] is None) == (b[2] is None) and (a[2] is None or _same(a[2], b[2]))


def check(folder: Path, manifest: dict[str, dict], snapshot: Path | None = None) -> list[dict]:
    """Every problem, as {"problem", "path", ...}. Empty: the folder holds exactly what the manifest lists.

    Each listed file is opened once; its identity, size and time are compared with the folder listing, and its size
    and hash are read through that handle, so a file swapped in before the open is never read. At the end the folder
    is listed again: a file replaced, added, removed, relinked or given another hard link meanwhile is
    ``changed_during_check``.

    That is an integrity check of the folder, not a lock: a writer that keeps size and time can change a file after
    it was read. ``snapshot`` closes that: the bytes hashed are written, as they are read, to new files below
    ``snapshot`` (an empty folder this process made), so the snapshot holds exactly what was checked. ARTEX must
    consume the snapshot, never the staged folder."""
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
                try:
                    if snapshot is not None:
                        (snapshot / n).parent.mkdir(parents=True, exist_ok=True)
                    digest = _hash_fd(fd, snapshot / n if snapshot is not None else None)
                except OSError:
                    out.append({"problem": "snapshot_write_failed", "path": n})
                else:
                    if digest != row["sha256"]:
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
    c.add_argument("--report", type=Path, help="problems as JSONL, a new file (default <manifest>.problems.N.jsonl)")
    c.add_argument("--snapshot", type=Path, help="a new folder: the checked bytes are copied there as they are read, "
                                                 "read-only once accepted. ARTEX consumes it, never --staged")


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
    staged = Path(a.staged)
    if a.report and os.path.lexists(a.report):
        raise ArtexDistillError("stage-check: --report must be a new file")
    if a.report and staged.is_dir() and inside(Path(a.report).parent, _root_id(staged)):
        raise ArtexDistillError("stage-check: --report must be outside the staging folder")
    if a.snapshot and staged.is_dir() and inside(Path(a.snapshot).parent, _root_id(staged)):
        raise ArtexDistillError("stage-check: --snapshot must be outside the staging folder")
    snap = _new_folder(Path(a.snapshot)) if a.snapshot else None
    try:
        return _check_and_publish(a, manifest, digest, snap)
    except BaseException:
        if snap is not None and os.path.lexists(snap):        # any early exit (a bad --slate ...) leaves nothing
            _writable(snap)
            shutil.rmtree(snap)
        raise


def _check_and_publish(a, manifest: dict, digest: str, snap: Path | None) -> tuple[dict, int]:
    problems, goals = check(a.staged, manifest, snap), 0
    for s in a.slate:
        n, more = check_goals(s, manifest, a.goal_root)
        goals, problems = goals + n, problems + more
    out = {"schema": "artex-stage-check/v1", "accepted": not problems, "files": len(manifest), "goals": goals,
           "manifest_sha256": digest, "problems": dict(sorted(Counter(p["problem"] for p in problems).items()))}
    if snap is not None and not problems:
        try:
            _read_only(snap)
        except OSError:
            pass                                   # then it is not proven read-only below, and refused
        if not _is_read_only(snap):                # a file system that ignores modes (a Windows drive under WSL)
            problems.append({"problem": "snapshot_not_read_only", "path": "."})
            out.update(accepted=False, problems=dict(sorted(Counter(p["problem"] for p in problems).items())))
    if snap is not None:
        if problems:
            _writable(snap)
            shutil.rmtree(snap)                    # made by this run; a refused folder leaves no snapshot
        out["snapshot_written"] = not problems
    if problems:
        _write_new(Path(a.report) if a.report else None, Path(a.manifest), dump(problems))
    out["report_written"] = bool(problems)          # the paths are the caller's: they stay off stdout
    return out, 1 if problems else 0


def _new_folder(path: Path) -> Path:
    try:
        os.mkdir(path, 0o700)
    except OSError as e:
        raise ArtexDistillError(f"stage-check: --snapshot must be a new folder ({e.strerror})") from e
    return Path(os.path.realpath(path))


def _raise(e: OSError) -> None:
    raise e


def _read_only(root: Path) -> None:
    """No write right for anyone on the snapshot: files 0444, folders 0555 (on Windows: read-only files)."""
    for d, dirs, files in os.walk(root, topdown=False, onerror=_raise):
        for f in files:
            os.chmod(os.path.join(d, f), 0o444)
        os.chmod(d, 0o555)


def _is_read_only(root: Path) -> bool:
    """False also when any part of it cannot be read: unread is not proven read-only."""
    try:
        return _all_read_only(root)
    except OSError:
        return False


def _all_read_only(root: Path) -> bool:
    for d, _, files in os.walk(root, onerror=_raise):
        if any(os.stat(os.path.join(d, f)).st_mode & 0o222 for f in files):
            return False
        if os.name == "posix" and os.stat(d).st_mode & 0o222:      # Windows has no write bit on a folder
            return False
    return True


def _writable(root: Path) -> None:
    """Best effort before removing it: what cannot be listed here, rmtree reports."""
    for d, _, files in os.walk(root):
        os.chmod(d, 0o700)
        for f in files:
            os.chmod(os.path.join(d, f), 0o600)


def _write_new(report: Path | None, manifest: Path, data: bytes) -> None:
    """Create the report; never open an existing file (exclusive create), so no input can be overwritten, even if a
    folder on its path is renamed meanwhile."""
    names = [report] if report else [manifest.with_name(f"{manifest.name}.problems.{k}.jsonl") for k in range(1, 1000)]
    for p in names:
        try:
            with open(p, "xb") as f:
                f.write(data)
            return
        except FileExistsError:
            continue
        except OSError as e:
            raise ArtexDistillError(f"stage-check: cannot write the report ({e.strerror})") from e
    raise ArtexDistillError("stage-check: --report must be a new file")
