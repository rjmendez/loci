#!/usr/bin/env python3
"""Gate for the `mnemosyne-session-summarizer` cron job: mnemosyne_activity_check with its own state."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mnemosyne_activity_check import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["--job", "mnemosyne-session-summarizer"]))
