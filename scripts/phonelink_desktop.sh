#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

pick_python() {
  if [[ -n "${PHONELINK_PYTHON:-}" && -x "${PHONELINK_PYTHON}" ]]; then
    echo "${PHONELINK_PYTHON}"; return
  fi
  for cand in \
    "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}" \
    "$(command -v python3 || true)" \
    "$ROOT/.venv/bin/python" \
    "$HOME/.local/share/phonelink/f5-venv/bin/python"; do
    if [[ -n "$cand" && -x "$cand" ]]; then
      if "$cand" -c "import torch, PySide6" >/dev/null 2>&1; then
        echo "$cand"; return
      fi
    fi
  done
  echo "ERROR: Could not find a Python with both 'torch' and 'PySide6'." >&2
  echo "Install PyTorch + PySide6 in your venv, or set PHONELINK_PYTHON=/path/to/python." >&2
  exit 1
}

PY="$(pick_python)"
exec env CUDA_VISIBLE_DEVICES="" PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$PY" -m phonelink.desktop_app "$@"
