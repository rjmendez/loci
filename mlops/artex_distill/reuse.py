"""Loaders for the pure functions this pipeline reuses.

``mcp/distill.py`` is not in a package (``mcp`` would also shadow the MCP SDK), so it is loaded by
path under a private module name; its CLI is never called. ``format_sft`` is imported normally.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[2]
_DISTILL = "_artex_distill_mcp_distill"


def distill() -> ModuleType:
    if _DISTILL not in sys.modules:
        spec = importlib.util.spec_from_file_location(_DISTILL, REPO / "mcp" / "distill.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_DISTILL] = mod
        spec.loader.exec_module(mod)
    return sys.modules[_DISTILL]


def format_sft() -> ModuleType:
    from mlops.finetune import format_sft as fs
    return fs
