#!/usr/bin/env bash
# Idempotent local AMD ROCm (gfx1151 / Ryzen AI MAX+ PRO 395 / Radeon 8060S) setup for chibi-tts-ko.
#
# Installs a dedicated .venv with uv, the verified official AMD multi-arch gfx1151 wheels
# (torch[device-gfx1151]==2.15.0+rocm10.2.0 and torchaudio==2.11.1+rocm10.2.0 from
# https://stable.repo.amd.com/rocm/whl-next/), the project's data/training dependencies, and then
# verifies a real GPU kernel, bf16 matmul and the torchfcpe CPU load without any HSA preload.
#
# Environment overrides:
#   VENV=/path/to/.venv        PYTHON_VERSION=3.12       TORCH_VERSION=2.15.0+rocm10.2.0
#   TORCHAUDIO_VERSION=2.11.1+rocm10.2.0                  ROCM_ROOT=/opt/rocm
#   ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/  SKIP_GPU_CHECK=1 (skip diagnostics)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${VENV:-$ROOT/.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_VERSION="${TORCH_VERSION:-2.15.0+rocm10.2.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.11.1+rocm10.2.0}"
ROCM_INDEX="${ROCM_INDEX:-https://stable.repo.amd.com/rocm/whl-next/}"
ROCM_ROOT="${ROCM_ROOT:-/opt/rocm}"
TORCH_BASE="${TORCH_VERSION%%+*}"
TORCHAUDIO_BASE="${TORCHAUDIO_VERSION%%+*}"
PYTHON="$VENV/bin/python"

log() { printf '==> %s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'setup_rocm_gfx1151: error: %s\n' "$*" >&2; exit 1; }

log "Host diagnostics (read-only)"
uname -srm || true
if [[ -r /etc/os-release ]]; then
  # shellcheck disable=SC1091
  . /etc/os-release
  printf 'OS: %s\n' "${PRETTY_NAME:-unknown}"
fi
if ! command -v uv >/dev/null 2>&1; then
  die "uv is required (https://docs.astral.sh/uv/): install it, then rerun this script"
fi
printf 'uv: %s\n' "$(uv --version)"
printf 'Project: %s\n' "$ROOT"

if command -v rocminfo >/dev/null 2>&1; then
  arch="$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9a-z]+' || true)"
  gpu_line="$(rocminfo 2>/dev/null | grep -m1 -E 'Marketing Name:[[:space:]]*AMD Radeon' | sed 's/^[[:space:]]*//' || true)"
  printf 'rocminfo: %s%s\n' "${arch:-arch unknown}" "${gpu_line:+ | $gpu_line}"
  if [[ -n "$arch" && "$arch" != "gfx1151" ]]; then
    warn "rocminfo reports $arch (this recipe targets gfx1151 / Radeon 8060S); continuing"
  fi
else
  warn "rocminfo not found; install ROCm tools if the health check below fails"
fi

for version_file in "$ROCM_ROOT/.info/version" "$ROCM_ROOT"/core-*/.info/version; do
  if [[ -f "$version_file" ]]; then
    printf 'System ROCm (%s): %s\n' "$version_file" "$(head -n 1 "$version_file")"
    break
  fi
done
if [[ -e /dev/kfd ]]; then
  printf '/dev/kfd: present\n'
else
  warn "/dev/kfd is missing; the GPU health check will fail"
fi
if [[ -e /dev/dri/renderD128 ]]; then
  printf '/dev/dri/renderD128: present\n'
else
  warn "/dev/dri/renderD128 is missing; check the render/video groups"
fi

log "Creating/updating virtual environment at $VENV (Python $PYTHON_VERSION)"
uv venv --allow-existing --python "$PYTHON_VERSION" "$VENV"

torch_matches() {
  [[ -x "$PYTHON" ]] || return 1
  TARGET_TORCH="$TORCH_BASE" TARGET_TORCHAUDIO="$TORCHAUDIO_BASE" "$PYTHON" - <<'PY' >/dev/null 2>&1
import importlib.metadata as metadata
import os
import torch

if metadata.version("torch").split("+", 1)[0] != os.environ["TARGET_TORCH"]:
    raise SystemExit(1)
if metadata.version("torchaudio").split("+", 1)[0] != os.environ["TARGET_TORCHAUDIO"]:
    raise SystemExit(1)
if torch.version.hip is None:
    raise SystemExit(1)
PY
}

if torch_matches; then
  log "ROCm PyTorch $TORCH_VERSION already installed; leaving it untouched"
else
  log "Installing official AMD ROCm PyTorch $TORCH_VERSION + torchaudio $TORCHAUDIO_VERSION from $ROCM_INDEX"
  # The official multi-arch gfx1151 wheel brings matching rocm[libraries,device-gfx1151] kernels and
  # triton from the AMD index; PyPI only supplies ordinary Python dependencies.
  uv pip install --no-config --python "$PYTHON" --index-url "$ROCM_INDEX" \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
    "torch[device-gfx1151]==${TORCH_VERSION}" "torchaudio==${TORCHAUDIO_VERSION}"
fi

log "Installing PyTorch runtime and chibi-tts-ko data/training dependencies"
uv pip install --no-config --python "$PYTHON" \
  "setuptools<82" "filelock>=3.13" "typing-extensions>=4.10" "sympy>=1.13" "networkx>=3" "jinja2>=3.1" "fsspec>=2024.2"
uv pip install --no-config --python "$PYTHON" \
  "numpy>=1.24,<3" "numba>=0.60" "llvmlite>=0.43" "soundfile>=0.12,<1" "safetensors>=0.4" \
  "scipy>=1.10,<2" "librosa>=0.10.2,<1" "torchfcpe>=0.0.4" \
  "transformers>=4.40,<5" "huggingface-hub>=0.34,<2" \
  "pyarrow>=14" "edge-tts>=6.1" "pytest>=8" "pyyaml>=6" "onnx>=1.17,<2" "onnxruntime==1.22.0"

log "Installing this checkout editable without changing PyTorch"
uv pip install --no-config --python "$PYTHON" --no-deps -e "$ROOT"

if [[ "${SKIP_GPU_CHECK:-0}" == "1" ]]; then
  log "SKIP_GPU_CHECK=1 set; skipping GPU health diagnostics"
  exit 0
fi

log "Verifying official AMD ROCm 10.2 PyTorch on gfx1151 (kernel launch + bf16 matmul + torchfcpe CPU load)"
"$PYTHON" - <<'PY'
import sys
import torch

print(f"Python: {sys.version.split()[0]}")
hip = torch.version.hip
print(f"PyTorch: {torch.__version__} | HIP: {hip}")
available = torch.cuda.is_available()
print(f"torch.cuda.is_available(): {available}")
if hip is None:
    sys.exit("PyTorch is not a ROCm/HIP build (torch.version.hip is None). Re-run setup with a ROCm index.")
if not available:
    sys.exit("PyTorch ROCm cannot see a HIP device (check /dev/kfd, render group, HSA_OVERRIDE_GFX_VERSION).")

name = torch.cuda.get_device_name(0)
props = torch.cuda.get_device_properties(0)
arch = getattr(props, "gcnArchName", "") or ""
total_mib = float(getattr(props, "total_memory", 0) or 0) / (1024 * 1024)
bf16 = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
print(f"torch.cuda.get_device_name(0): {name}")
print(f"gcnArchName: {arch} | total_memory: {total_mib:.0f} MiB | bf16 supported: {bf16}")
try:
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"mem_get_info: {free_b / 1024**2:.0f} MiB free / {total_b / 1024**2:.0f} MiB total")
except Exception as error:  # diagnostics only
    print(f"mem_get_info unavailable: {error}")

# A real kernel catches broken HSA/runtime pairings that is_available() alone hides.
x = torch.ones(4, device="cuda")
torch.cuda.synchronize()
print(f"GPU kernel launch: OK (sum={x.sum().item():.1f})")

a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
value = (a @ a).float().sum().item()
torch.cuda.synchronize()
print(f"bf16 matmul on GPU: OK (sum={value:.2f})")

try:
    from pathlib import Path
    import torchfcpe
    checkpoint_path = Path(torchfcpe.__file__).resolve().parent / "assets" / "fcpe_c_v001.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"bundled checkpoint missing: {checkpoint_path}")
    # Load on CPU first, then move the model to the device (safe across ROCm and CPU).
    bundled = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(bundled, dict) or "model" not in bundled:
        raise ValueError("unexpected torchfcpe checkpoint format")
    print("torchfcpe CPU map_location load: OK (keep map_location='cpu', then move the model with .to(device))")
except Exception as error:
    sys.exit(f"torchfcpe health check failed: {error}")
PY

cat <<'NOTES'

Health notes for gfx1151 (Radeon 8060S, 112 GiB unified memory):
  * torch.cuda.* is the ROCm HIP API; pass --device rocm to chibi-tts-ko (it resolves to PyTorch "cuda").
  * The reported ~112 GiB is shared CPU/GPU memory, not dedicated VRAM. Training defaults should use
    --precision bf16, num_workers=0 and pin_memory=false; leave headroom for the OS and other apps.
  * Opt in to torch.compile explicitly (COMPILE=1 -> --compile) only after a baseline run, because the
    first compilation is slow and adds memory pressure on unified memory.
  * torchfcpe: load its bundled .pt with map_location="cpu" and then move it to the device;
    chibi-tts-ko does this automatically.
  * Check unified memory pressure with `free -h` or `amd-smi`; reduce BATCH_FRAMES/MICRO_BATCH_FRAMES
    if the desktop or other processes stall.

Next steps:
  .venv/bin/python scripts/download_korean_dataset.py --dataset kss --output data/kss --limit 2000
  ./scripts/train_kss_rocm.sh
  See docs/KOREAN_TRAINING.md for teacher distillation, add-voice and evaluation.
NOTES
