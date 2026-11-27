#!/usr/bin/env bash
# Optional NONCOMMERCIAL F5-TTS runtime. Never touch another project's venv.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
F5_CHECKOUT="${PHONELINK_F5_CHECKOUT:-/storage5/dev/f5-tts-phonelink}"
PYENV="${PHONELINK_F5_ENV:-$HERE/.f5-venv}"
test -f "$F5_CHECKOUT/src/f5_tts/train/finetune_cli.py" || { echo "Missing F5-TTS checkout $F5_CHECKOUT" >&2; exit 2; }
command -v uv >/dev/null || { echo "uv is required" >&2; exit 2; }
[ -x "$PYENV/bin/python" ] || uv venv --python 3.11 "$PYENV"
rm -f "$PYENV/.phonelink-ready" "$PYENV/.phonelink-runtime.json"

TORCH_BACKEND="${PHONELINK_TORCH_BACKEND:-}"
AMD_PCI_ID=""
for device in /sys/class/drm/renderD*/device; do
  if [ -r "$device/vendor" ] && [ -r "$device/device" ]; then
    vendor="$(cat "$device/vendor")"
    product="$(cat "$device/device")"
    if [ "$vendor" = "0x1002" ]; then
      AMD_PCI_ID="${vendor#0x}:${product#0x}"
      break
    fi
  fi
done

if [ -n "$AMD_PCI_ID" ] && [ -z "$TORCH_BACKEND" ]; then
  if [ "$AMD_PCI_ID" = "1002:73df" ]; then
    TORCH_BACKEND="rocm6.3"
    echo "RX 6700 XT detected; selecting uv ROCm 6.3 backend, not CUDA"
  elif [ "${PHONELINK_ALLOW_CPU_TTS:-0}" = "1" ]; then
    TORCH_BACKEND="cpu"
  else
    echo "Unverified AMD device $AMD_PCI_ID: refusing to install NVIDIA CUDA wheels" >&2
    echo "Set PHONELINK_TORCH_BACKEND after checking hardware support." >&2
    exit 2
  fi
fi

GFX_OVERRIDE="${PHONELINK_HSA_OVERRIDE_GFX_VERSION:-}"
if [ "$AMD_PCI_ID" = "1002:73df" ] && [[ "$TORCH_BACKEND" == rocm* ]]; then
  if [ -z "$GFX_OVERRIDE" ] && [ "${PHONELINK_DISABLE_GFX_OVERRIDE:-0}" != "1" ]; then
    GFX_OVERRIDE="10.3.0"
  fi
  if [ -n "$GFX_OVERRIDE" ]; then
    export HSA_OVERRIDE_GFX_VERSION="$GFX_OVERRIDE"
    echo "Scoped ROCm gfx1031 compatibility override: $GFX_OVERRIDE"
  fi
fi

if [ -n "$TORCH_BACKEND" ]; then
  uv pip install --python "$PYENV/bin/python" --torch-backend "$TORCH_BACKEND" -e "$F5_CHECKOUT"
else
  uv pip install --python "$PYENV/bin/python" -e "$F5_CHECKOUT"
fi

export PHONELINK_F5_RUNTIME_DIR="$PYENV"
export PHONELINK_F5_TORCH_BACKEND="${TORCH_BACKEND:-default}"
export PHONELINK_F5_AMD_PCI_ID="$AMD_PCI_ID"
export PHONELINK_F5_GFX_OVERRIDE="$GFX_OVERRIDE"
"$PYENV/bin/python" - <<'PY'
import json, os, pathlib
import torch
from f5_tts.api import F5TTS
gpu = bool(torch.cuda.is_available())
if gpu:
    try:
        a = torch.arange(256, dtype=torch.float32, device="cuda").reshape(16, 16)
        product = a @ a
        torch.cuda.synchronize()
        assert bool(torch.isfinite(product).all().item())
    except Exception as exc:
        raise SystemExit(f"GPU found but kernel failed: {exc}") from exc
elif os.environ.get("PHONELINK_ALLOW_CPU_TTS", "0") != "1":
    raise SystemExit("No functioning GPU found; CPU fine-tuning disabled by default")
metadata = {
    "schema": 1, "backend": os.environ["PHONELINK_F5_TORCH_BACKEND"],
    "torch_version": str(torch.__version__), "gpu_verified": gpu,
    "device_name": torch.cuda.get_device_name(0) if gpu else None,
    "amd_pci_id": os.environ.get("PHONELINK_F5_AMD_PCI_ID") or None,
    "hsa_override_gfx_version": os.environ.get("PHONELINK_F5_GFX_OVERRIDE") or None,
    "f5_api_import_verified": True,
}
root = pathlib.Path(os.environ["PHONELINK_F5_RUNTIME_DIR"])
config = root / ".phonelink-runtime.json"
config.write_text(json.dumps(metadata, indent=2) + "\n")
config.chmod(0o600)
ready = root / ".phonelink-ready"
ready.touch()
ready.chmod(0o600)
print("F5-TTS runtime verified:", json.dumps(metadata))
PY
echo "F5 runtime ready. F5 pretrained model weights: CC BY-NC 4.0 (noncommercial)."
