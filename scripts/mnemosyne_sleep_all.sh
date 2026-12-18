#!/bin/bash
# Mnemosyne sleep across all banks via CLI.
# Silent if nothing to consolidate. Outputs a line only when episodic memories are written.
# Banks come from mnemosyne_banks.py (the list the 20-minute gate watches);
# MNEMOSYNE_DATA_DIR targets each bank's separate DB. Missing bank DBs are skipped.

export MNEMOSYNE_LLM_BASE_URL="http://localhost:11434/v1"
export MNEMOSYNE_LLM_MODEL="${MNEMOSYNE_LLM_MODEL:-llama3.2:latest}"
# The CLI that used to live in the Hermes venv is gone on the reference host;
# name it with MNEMOSYNE_CLI. On Windows the scheduled consolidation runner
# (mnemosyne_consolidate_scheduled.py) replaces this script.
MNEM="${MNEMOSYNE_CLI:-$HOME/.hermes/hermes-agent/venv/bin/mnemosyne}"
PY="${LOCI_PY:-python3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -x "$MNEM" ]; then
    echo "mnemosyne_sleep_all: mnemosyne CLI not found or not executable: $MNEM (set MNEMOSYNE_CLI)" >&2
    exit 1
fi

bank_list=$(MNEMOSYNE_DATA_ROOT="${MNEMOSYNE_DATA_ROOT:-$HOME/.hermes/mnemosyne/data}" \
    "$PY" "$HERE/mnemosyne_banks.py" --paths) || {
    echo "mnemosyne_sleep_all: could not read bank list from $HERE/mnemosyne_banks.py" >&2
    exit 1
}

while IFS=$'\t' read -r bank db_dir; do
    db_dir="${db_dir%$'\r'}"
    [ -z "$bank" ] && continue
    if [ ! -f "$db_dir/mnemosyne.db" ]; then
        continue
    fi
    out=$(MNEMOSYNE_DATA_DIR="$db_dir" "$MNEM" sleep 2>&1)
    if echo "$out" | grep -qiE 'summaries_created.: [1-9]|episodic.*[1-9]'; then
        echo "[$(date +%H:%M)] sleep $bank: $out"
    fi
done <<< "$bank_list"
