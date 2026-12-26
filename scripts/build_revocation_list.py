#!/usr/bin/env python3
"""Rebuild the recall revocation list from the investigation logs.

    build_revocation_list.py --memory-dir <memory-sessions dir>

Writes ``<memory dir>/../instrumentation/revoked.json``. Exit 2, leaving the previous
file, when the memory dir cannot be listed. See ``mcp/revocation_list.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Appended, not prepended: mcp/fcntl.py is a Windows shim and must not shadow the real one.
sys.path.append(str(Path(__file__).resolve().parent.parent / "mcp"))

from revocation_list import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
