#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

param_module="${1:-params}"
if [[ "$param_module" == *.py ]]; then
  param_module="${param_module%.py}"
fi

export MEINHARDT_PARAMS="$param_module"
python3 Meinhardt_v1.py
