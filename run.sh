#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REG_A="${1:-${SCRIPT_DIR}/register_a.csv}"
REG_B="${2:-${SCRIPT_DIR}/register_b.csv}"
OUT_CSV="${3:-${SCRIPT_DIR}/matches.csv}"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "Error: Python 3 is required but not found in PATH." >&2
    exit 1
fi

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/match_companies.py" "${REG_A}" "${REG_B}" "${OUT_CSV}"
