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
# uv defaults to NVIDIA/CUDA wheels on Linux even when the only GPU is AMD.
# Never download gigabytes of useless CUDA libraries automatically on ROCm.
TORCH_BACKEND="${PHONELINK_TORCH_BACKEND:-}"
if [ -e /dev/kfd ] && [ -z "$TORCH_BACKEND" ]; then
  echo "AMD ROCm device detected; PyPI's default CUDA Torch cannot use it." >&2
  echo "Inspect the working ROCm Torch runtime first, then retry with" >&2
  echo "PHONELINK_TORCH_BACKEND=rocm6.3 bash scripts/setup_f5_tts.sh" >&2
  echo "Only if that wheel supports your device/driver. The desktop has" >&2
  echo "a separately working ROCm 7.2 Torch environment; compatibility" >&2
  echo "of the available F5 wheel/runtime is not yet established." >&2
  exit 2
fi
if [ -n "$TORCH_BACKEND" ]; then
  uv pip install --python "$PYENV/bin/python" --torch-backend "$TORCH_BACKEND" -e "$F5_CHECKOUT"
else
  uv pip install --python "$PYENV/bin/python" -e "$F5_CHECKOUT"
fi
# Do not call the environment train-ready if it cannot see an accelerator.
if [ "${PHONELINK_ALLOW_CPU_TTS:-0}" = "1" ]; then
  "$PYENV/bin/python" -c 'from f5_tts.api import F5TTS; import torch; print("F5 runtime:",torch.__version__,"GPU:",torch.cuda.is_available())'
else
  "$PYENV/bin/python" -c 'from f5_tts.api import F5TTS; import torch; print("F5 runtime:",torch.__version__,"GPU:",torch.cuda.is_available()); assert torch.cuda.is_available(), "No GPU visible to F5; CPU fine-tuning is not enabled by default"'
fi
touch "$PYENV/.phonelink-ready"
echo "F5-TTS runtime ready. Pretrained *model weights* are CC BY-NC."
