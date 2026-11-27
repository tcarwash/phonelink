#!/usr/bin/env bash
# Local-only browser microphone recording workbench.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=".:${PYTHONPATH:-}"
exec python3 -m phonelink.workbench --host 127.0.0.1 --port "${PORT:-5087}" --data-dir "${PHONELINK_DATA_DIR:-./datasets}"
