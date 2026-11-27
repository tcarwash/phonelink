#!/usr/bin/env bash
# Optional NONCOMMERCIAL pretrained F5-TTS runtime for speaker adaptation.
# Installs into .f5-venv; no personal recordings are downloaded or uploaded.
# Run only on a machine with ample resources; pretrained weights downloaded
# separately by F5-TTS at first fine-tune or synthesis.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
F5_CHECKOUT="${PHONELINK_F5_CHECKOUT:-/storage5/dev/f5-tts-phonelink}"
PYENV="${PHONELINK_F5_ENV:-$HERE/.f5-venv}"
if [ ! -f "$F5_CHECKOUT/src/f5_tts/train/finetune_cli.py" ]; then
  echo "Checkout SWivid/F5-TTS (MIT code) in $F5_CHECKOUT first" >&2
  exit 2
fi
if ! command -v uv >/dev/null; then
  echo "uv is required to create the isolated Python 3.11 environment" >&2
  exit 2
fi
uv venv --python 3.11 "$PYENV"
# On RX 6700 ROCm, use your preconfigured compatible ROCm Torch wheel/runtime
# before installing the remaining F5 dependencies. Without a suitable driver,
# this creates a CPU/CUDA default environment (not verified for ROCm).
uv pip install --python "$PYENV/bin/python" -e "$F5_CHECKOUT"
"$PYENV/bin/python" -c 'from f5_tts.api import F5TTS; import torch; print("F5 ready:",torch.__version__,"accelerator:",torch.cuda.is_available())'
touch "$PYENV/.phonelink-ready"
echo "F5-TTS runtime ready. Pretrained *model weights* are CC BY-NC."
