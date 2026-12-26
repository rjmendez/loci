#!/usr/bin/env python3
"""Install the hook scripts and the Windows wrapper from this checkout.

  install_live_hooks.py --dest DIR --wrapper-dest FILE           dry run, changes nothing
  install_live_hooks.py --dest DIR --wrapper-dest FILE --apply   write

Installs the hook scripts, every sibling module they load (found by parsing them,
so a new module needs no change here) and run_hook_windows.py as --wrapper-dest.
A file that differs, ignoring CRLF, is first copied to <name>.bak-<YYYYmmddHHMMSS>.
Nothing is deleted. Files are written with LF line endings.

Before installing the wrapper, set [hooks] wsl_home in ~/.loci/backends.toml
(see backends.toml.example); without it every hook reports grounding unavailable.
"""
from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_manifest import dependency_order, local_imports, normalise  # noqa: E402

HOOK_SCRIPTS = ("pre_llm_grounding.py", "pre_tool_grounding.py", "session_end_sync.py",
                "workflow_balanced_models.py")
WRAPPER = "run_hook_windows.py"


def plan(src: Path, dest: Path, wrapper_dest: Path) -> list[tuple[Path, bytes]]:
    """(target, content) for every managed file; imported modules come before importers."""
    siblings = {p.name for p in src.glob("*.py")}
    names = dependency_order(
        HOOK_SCRIPTS, lambda name: local_imports((src / name).read_bytes(), siblings))
    files = [(dest / name, normalise((src / name).read_bytes())) for name in names]
    files.append((wrapper_dest, normalise((src / WRAPPER).read_bytes())))
    return files


def back_up(target: Path, content: bytes, stamp: str) -> Path:
    """Write ``content`` beside ``target`` under a name not already taken."""
    attempt = 0
    while True:
        suffix = f".bak-{stamp}" + (f"-{attempt}" if attempt else "")
        backup = target.with_name(target.name + suffix)
        try:
            with open(backup, "xb") as handle:
                handle.write(content)
            return backup
        except FileExistsError:
            attempt += 1


def main(argv: list[str] | None = None, now: datetime.datetime | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", required=True, type=Path, help="installed hooks directory")
    parser.add_argument("--wrapper-dest", required=True, type=Path, help="installed wrapper file")
    parser.add_argument("--src", type=Path, default=Path(__file__).resolve().parent / "hooks")
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = parser.parse_args(argv)

    # A missing directory usually means an unmounted share: do not create it.
    for directory in (args.dest, args.wrapper_dest.parent):
        if not directory.is_dir():
            print(f"install_live_hooks: no such directory: {directory}", file=sys.stderr)
            return 2
    try:
        files = plan(args.src, args.dest, args.wrapper_dest)
        # Read every target before writing any.
        current = [target.read_bytes() if target.exists() else None for target, _ in files]
    except (OSError, SyntaxError, ValueError) as error:
        print(f"install_live_hooks: {error}", file=sys.stderr)
        return 2

    stamp = (now or datetime.datetime.now()).strftime("%Y%m%d%H%M%S")
    for (target, content), old in zip(files, current):
        if old is not None and normalise(old) == content:
            print(f"unchanged     {target}")
        elif not args.apply:
            print(f"would {'create' if old is None else 'update'}  {target}")
        elif old is None:
            target.write_bytes(content)
            target.chmod(0o755)
            print(f"created       {target}")
        else:
            backup = back_up(target, old, stamp)
            target.write_bytes(content)  # in place: keeps the file's mode
            print(f"updated       {target} (backup {backup.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
