#!/usr/bin/env python3
"""Read-only report: does what is deployed match main?

Prints one JSON row per component:
  {"component", "path", "sha_or_sha256", "behind_main", "matches_main", "in_repo"}

Components: the server checkout, every hook script a run_hook command in
settings.json launches plus its local imports, the wrapper, the ARTEX ingest
worktree and the cli-bridge checkout.

"main" is --ref as --repo knows it. Nothing is fetched or written, so fetch first.
Files are compared with CRLF normalised to LF.

For a file: sha_or_sha256 is the SHA-256 of its bytes; behind_main is the number
of later commits on main that touched it since the version installed (null if the
installed content is no version on main); in_repo says main has that file.

For a checkout: sha_or_sha256 is HEAD; behind_main counts commits on main that
HEAD lacks; matches_main says the tracked files equal main's; in_repo says HEAD is
part of main's history.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HOOKS_IN_REPO = "scripts/hooks"
WRAPPER_IN_REPO = "scripts/hooks/run_hook_windows.py"
_RUN_HOOK = re.compile(r"""run_hook(?:_windows)?\.py["']?\s+["']?([^\s"']+\.py)""")


def normalise(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def local_imports(source: bytes, siblings: set[str]) -> list[str]:
    """Sibling files ``source`` loads: by import statement, or by naming the file."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] + ".py" for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module.split(".")[0] + ".py"]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value]
        else:
            continue
        found.extend(n for n in names if n in siblings and n not in found)
    return found


def dependency_order(entries, imports_of) -> list[str]:
    """``entries`` and everything they import, each module before its importers."""
    seen: set[str] = set()
    order: list[str] = []

    def visit(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        for dependency in imports_of(name):
            visit(dependency)
        order.append(name)

    for entry in entries:
        visit(entry)
    return order


def _git(where, *args, stdin: bytes | None = None) -> bytes | None:
    """Output of a git command in ``where``, or None if it failed."""
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    try:
        done = subprocess.run(["git", "--no-optional-locks", "-C", str(where), *args],
                              input=stdin, capture_output=True, env=env, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def _line(out: bytes | None) -> str | None:
    return None if out is None else out.decode("utf-8", "replace").strip()


def _read(path) -> bytes | None:
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


class Main:
    """The reference commit and its files."""

    def __init__(self, repo, ref: str):
        self.repo = repo
        self.sha = _line(_git(repo, "rev-parse", "--verify", ref + "^{commit}"))
        if self.sha is None:
            raise SystemExit(f"deploy_manifest: {ref} is not a commit in {repo}")
        listing = _git(repo, "ls-tree", "-r", "-z", "--full-tree", self.sha)
        if listing is None:
            raise SystemExit(f"deploy_manifest: cannot list {self.sha} in {repo}")
        self.blobs: dict[str, str] = {}
        for entry in listing.split(b"\0"):
            if not entry:
                continue
            meta, path = entry.split(b"\t", 1)
            _mode, kind, blob = meta.split()
            if kind == b"blob":
                self.blobs[path.decode("utf-8", "surrogateescape")] = blob.decode()

    def read(self, path: str) -> bytes | None:
        blob = self.blobs.get(path)
        return None if blob is None else _git(self.repo, "cat-file", "blob", blob)

    def versions_behind(self, path: str, data: bytes) -> int | None:
        current = self.read(path)
        if current is not None and normalise(current) == normalise(data):
            return 0
        # --full-history: a version from a side branch whose change the merge did not keep
        # is still a version main has had.
        history = _line(_git(self.repo, "log", "--full-history", "--no-merges", "--format=%H",
                             self.sha, "--", path)) or ""
        for commit in history.split():
            old = _git(self.repo, "cat-file", "blob", f"{commit}:{path}")
            if old is not None and normalise(old) == normalise(data):
                count = _line(_git(self.repo, "rev-list", "--count", "--full-history", "--no-merges",
                                   f"{commit}..{self.sha}", "--", path))
                # 0 here means only a merge changed the file since: still behind.
                return None if count is None else max(int(count), 1)
        return None


def _row(component, path, sha, behind, matches, in_repo) -> dict:
    return {"component": component, "path": str(path), "sha_or_sha256": sha,
            "behind_main": behind, "matches_main": matches, "in_repo": in_repo}


def file_row(main: Main, component: str, path, repo_path: str) -> dict:
    data = _read(path)
    wanted = main.read(repo_path)
    in_repo = repo_path in main.blobs
    matches = data is not None and wanted is not None and normalise(data) == normalise(wanted)
    behind = main.versions_behind(repo_path, data) if data is not None and in_repo else None
    sha = None if data is None else hashlib.sha256(data).hexdigest()
    return _row(component, path, sha, behind, matches, in_repo)


def _tracked_files_match(main: Main, checkout: Path) -> bool:
    listing = _git(checkout, "ls-files", "-z")
    if listing is None:
        return False
    tracked = {p.decode("utf-8", "surrogateescape") for p in listing.split(b"\0") if p}
    if tracked != set(main.blobs):
        return False
    for path in sorted(tracked):
        disk = checkout / path
        data = os.fsencode(os.readlink(disk)) if disk.is_symlink() else _read(disk)
        wanted = main.read(path)
        if data is None or wanted is None or normalise(data) != normalise(wanted):
            return False
    return True


def checkout_row(main: Main, component: str, path) -> dict:
    top = _line(_git(path, "rev-parse", "--show-toplevel"))
    head = None
    # A plain directory inside some other repository is not this component's checkout.
    if top is not None and os.path.samefile(top, path):
        head = _line(_git(path, "rev-parse", "HEAD"))
    if head is None:
        return _row(component, path, None, None, False, False)
    span = f"{head}..{main.sha}"
    count = _line(_git(main.repo, "rev-list", "--count", span))
    if count is None:  # HEAD is a commit --repo does not have; the checkout may have both
        count = _line(_git(path, "rev-list", "--count", span))
    return _row(component, path, head, None if count is None else int(count),
                _tracked_files_match(main, Path(path)),
                _git(main.repo, "merge-base", "--is-ancestor", head, main.sha) is not None)


def launched_scripts(settings: dict) -> list[str]:
    scripts: list[str] = []
    for groups in (settings.get("hooks") or {}).values():
        for group in groups:
            for hook in group.get("hooks", []):
                command = " ".join([str(hook.get("command", "")), *map(str, hook.get("args") or [])])
                for name in _RUN_HOOK.findall(command):
                    if name not in scripts:
                        scripts.append(name)
    return scripts


def hook_files(main: Main, hooks_dir: Path, scripts: list[str]) -> list[str]:
    """The launched scripts plus what the installed or the main copy of each imports."""
    prefix = HOOKS_IN_REPO + "/"
    siblings = {p[len(prefix):] for p in main.blobs
                if p.startswith(prefix) and p.endswith(".py") and "/" not in p[len(prefix):]}
    siblings |= {p.name for p in hooks_dir.glob("*.py")}

    def imports_of(name: str) -> list[str]:
        found: list[str] = []
        for source in (_read(hooks_dir / name), main.read(prefix + name)):
            if source is None:
                continue
            try:
                found.extend(n for n in local_imports(source, siblings) if n not in found)
            except (SyntaxError, ValueError):
                continue  # an unparseable copy still gets its row, and will not match
        return found

    return dependency_order(scripts, imports_of)


def rows(args) -> list[dict]:
    main = Main(args.repo, args.ref)
    try:
        settings = json.loads(Path(args.settings).read_text("utf-8-sig"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"deploy_manifest: cannot read settings {args.settings}: {error}")
    hooks_dir = Path(args.hooks_dir)
    out = [checkout_row(main, "server", args.server)]
    for name in hook_files(main, hooks_dir, launched_scripts(settings)):
        out.append(file_row(main, "hook:" + name, hooks_dir / name, f"{HOOKS_IN_REPO}/{name}"))
    out.append(file_row(main, "wrapper", args.wrapper, WRAPPER_IN_REPO))
    out.append(checkout_row(main, "artex_ingest", args.ingest))
    out.append(checkout_row(main, "cli_bridge", args.cli_bridge))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="loci checkout that holds --ref")
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--server", required=True, help="the checkout the server runs from")
    parser.add_argument("--settings", required=True, help="Claude Code settings.json")
    parser.add_argument("--hooks-dir", required=True, help="where the hook scripts are installed")
    parser.add_argument("--wrapper", required=True, help="the installed wrapper file")
    parser.add_argument("--ingest", required=True, help="the ARTEX ingest worktree")
    parser.add_argument("--cli-bridge", required=True, help="the cli-bridge checkout")
    for row in rows(parser.parse_args(argv)):
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
