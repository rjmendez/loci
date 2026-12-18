"""The file-path citation grammar shared by the server and offline scripts.

`investigation_store` stamps `code_refs` from paths it parses out of finding text
with this pattern; `scripts/merge_reverify.py` reads citations back the same way.
It lives in its own dependency-free module so a script can import it without
importing `server` (which loads env files, sets up logging and the stores).
"""
import re

# Closed extension set, not "letters after a dot": keeps prose like "e.g." from parsing as a file.
CODE_REF_EXTS = (
    "pyi|pyx|py|ipynb|"
    "tsx|ts|jsx|js|mjs|cjs|vue|svelte|"
    "kts|kt|java|scala|sc|groovy|gradle|"
    "cpp|cxx|cc|hpp|hxx|hh|c|h|"
    "rs|go|rb|php|swift|mm|m|cs|dart|lua|"
    "sh|bash|zsh|fish|ps1|"
    "sql|proto|graphql|"
    "html|htm|css|scss|sass|less|"
    "json|jsonl|yaml|yml|toml|ini|cfg|conf|xml|"
    "md|rst|txt|"
    "tf|hcl|dockerfile|mk|cmake|bzl"
)
# Group 1 is the path, group 2 an optional ":LINE" suffix.
# Trailing lookahead stops "file.pyc" from matching on the "py" prefix.
FILE_REF_RE = re.compile(
    r"\b((?:[\w.\-]+/)*[\w.\-]+\.(?:" + CODE_REF_EXTS + r"))(?![\w.\-])(?::(\d+))?",
    re.IGNORECASE,
)
