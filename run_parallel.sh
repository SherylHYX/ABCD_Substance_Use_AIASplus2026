#!/usr/bin/env bash
# Shell entry point. Stages run sequentially to avoid cache/split races.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON_BIN:-python}" "${REPO_ROOT}/scripts/reproduce.py" "$@"
