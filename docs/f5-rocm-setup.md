# F5-TTS on the AMD RX 6700 XT workstation

The optional F5-TTS model is a separate, pretrained speaker-adaptation
workflow. It does **not** contribute to the LPC or Phonelink symbolic RF
protocol and cannot start training on unreviewed transcripts.

## Why the first "Install optional F5-TTS engine" click failed

The November 27 private setup.log showed a *deliberate safety stop*:
the workstation exposes AMD /dev/kfd but no Torch backend was selected.
Default PyPI Torch on Linux would download CUDA/NVIDIA wheels that are not
usable with this RX 6700 XT. The script exited code 2 **before dependency
installation**. It was not a fine-tune crash or evidence that the recordings
are incompatible.

The local GPU is AMD Navi 22 (PCI 1002:73df, gfx1031). Other local ROCm
experiments have used HSA_OVERRIDE_GFX_VERSION=10.3.0 to run GPU kernels on
this specific card. This is a hardware-specific compatibility override,
not something to set globally on all AMD GPUs.

## What setup now does

Run from the repo root:

~~~sh
bash scripts/setup_f5_tts.sh
~~~

On **this exact** AMD PCI ID, the setup selects uv's ROCm 6.3 index
automatically, instead of the default CUDA wheels. It scopes
HSA_OVERRIDE_GFX_VERSION=10.3.0 to the setup verification process, and saves
that GPU workaround in private .f5-venv/.phonelink-runtime.json. Future
F5 training and speech generation subprocesses use the same validated
override; the rest of the workstation does not inherit it.

For another AMD PCI ID, the script refuses the default CUDA installer. A
different backend may be selected explicitly with
PHONELINK_TORCH_BACKEND=rocm6.3 (or another uv-supported and tested
backend). PHONELINK_DISABLE_GFX_OVERRIDE=1 suppresses the local
gfx1031 workaround for diagnosis.

The setup verifies a real GPU matrix operation and F5 API import before
writing the readiness marker. An import alone, or the presence of
/dev/kfd, is **not** counted as GPU verified.

Setup state stays in isolated .f5-venv and private datasets/tts/setup.log.
On this workstation, .f5-venv is a **gitignored symlink** to
~/.local/share/phonelink/f5-venv: keeping it on the same filesystem as the
uv package cache permits hardlinks instead of copying tens of GiB between
/home and /storage5. The Phonelink venv remains private and separate from
all existing GPU/ML project environments. If relocated, preserve the .f5-venv
link, then rerun setup and verification.

The application status reads verified metadata instead of reporting
gpu_verified=false unconditionally. A setup error surfaces a short
diagnostic, with full details in the private log.

Explicit PHONELINK_ALLOW_CPU_TTS=1 and PHONELINK_TORCH_BACKEND=cpu can
enable the engine for CPU inference experiments, but the service **refuses
fine-tuning** unless a GPU kernel was verified.

## Safety and limitations

- Installation downloads optional third-party packages; use the isolated
  virtualenv only. A ROCm Torch wheel can require multiple GiB on disk.
- F5-TTS pretrained **model weights** are under CC BY-NC 4.0; the source
  code license does not grant commercial rights to those weights.
- The setup does not download pretrained checkpoints, fine-tune a model,
  train from scratch, copy recordings, upload voice data or key the radio.
- The existing 75 training clips have **unverified draft transcripts**.
  Complete clip review/exclusion before attempting fine-tuning, and keep
  source-recording holdouts separate.
- Having an installed F5 Python package is not equivalent to successful
  model checkpoint download, inference, or high-quality personal voice
  output. Those each require separate validation.
