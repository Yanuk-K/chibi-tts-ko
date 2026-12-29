#!/usr/bin/env bash
# Idempotent local AMD ROCm 10.2.0 (gfx1151 / Ryzen AI MAX+ PRO 395 / Radeon 8060S) setup for chibi-tts-ko.
#
# Installs the exact official AMD gfx1151 PyTorch wheels:
#   index: https://stable.repo.amd.com/rocm/whl-next/
#   torch[device-gfx1151]==2.15.0+rocm10.2.0
#   torchvision[device-gfx1151]==0.29.2+rocm10.2.0
#   torchaudio==2.11.1+rocm10.2.0
# The [device-gfx1151] extras pull amd-torch-device-gfx1151 / amd-torchvision-device-gfx1151,
# which provide the gfx1151 ROCm 10.2.0 device runtime and kernels.  Generic torch+rocm wheels
# can segfault Python/HSA on this APU, so do not drop the index, the extras or dependency
# resolution, and do not let PyPI replace these wheels with CPU/CUDA ones.
#
# The script creates/updates .venv with uv, installs data/training dependencies, then runs the
# health diagnostics (torch.cuda.is_available, get_device_name, unified memory, torchfcpe CPU
# map_location safety note).
#
# Environment overrides:
#   VENV=/path/to/.venv             PYTHON_VERSION=3.12
#   TORCH_VERSION=2.15.0            TORCHVISION_VERSION=0.29.2       TORCHAUDIO_VERSION=2.11.1
#   ROCM_BUILD=10.2.0               ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/
#   ROCM_ROOT=/opt/rocm             SKIP_GPU_CHECK=1 (install only; skip Python/GPU diagnostics)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV="${VENV:-$ROOT/.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TORCH_VERSION="${TORCH_VERSION:-2.15.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.29.2}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.11.1}"
ROCM_BUILD="${ROCM_BUILD:-10.2.0}"
ROCM_INDEX="${ROCM_INDEX:-https://stable.repo.amd.com/rocm/whl-next/}"
ROCM_ROOT="${ROCM_ROOT:-/opt/rocm}"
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
  TARGET_TORCH="$TORCH_VERSION" TARGET_TORCHVISION="$TORCHVISION_VERSION" \
    TARGET_TORCHAUDIO="$TORCHAUDIO_VERSION" TARGET_BUILD="$ROCM_BUILD" \
    "$PYTHON" - <<'PY' >/dev/null 2>&1
import importlib.metadata as metadata
import os

build = os.environ["TARGET_BUILD"]
expected = {
    "torch": f'{os.environ["TARGET_TORCH"]}+{build}',
    "torchvision": f'{os.environ["TARGET_TORCHVISION"]}+{build}',
    "torchaudio": f'{os.environ["TARGET_TORCHAUDIO"]}+{build}',
    "amd-torch-device-gfx1151": f'{os.environ["TARGET_TORCH"]}+{build}',
    "amd-torchvision-device-gfx1151": f'{os.environ["TARGET_TORCHVISION"]}+{build}',
}
for name, version in expected.items():
    if metadata.version(name) != version:
        raise SystemExit(1)
PY
}

if torch_matches; then
  log "Official AMD gfx1151 ROCm ${ROCM_BUILD} PyTorch already installed; leaving it untouched"
else
  log "Installing official AMD gfx1151 ROCm ${ROCM_BUILD} wheels from ${ROCM_INDEX}"
  # Keep dependency resolution enabled: the [device-gfx1151] extras install the device runtime/kernels.
  uv pip install --no-config --python "$PYTHON" --index-url "$ROCM_INDEX" \
    "torch[device-gfx1151]==${TORCH_VERSION}+${ROCM_BUILD}" \
    "torchvision[device-gfx1151]==${TORCHVISION_VERSION}+${ROCM_BUILD}" \
    "torchaudio==${TORCHAUDIO_VERSION}+${ROCM_BUILD}"
fi

log "Installing chibi-tts-ko data/training dependencies"
uv pip install --no-config --python "$PYTHON" \
  "numpy>=1.24,<3" "numba>=0.60" "llvmlite>=0.43" "soundfile>=0.12,<1" "safetensors>=0.4" \
  "scipy>=1.10,<2" "librosa>=0.10.2,<1" "torchfcpe>=0.0.4" \
  "transformers>=4.40,<5" "huggingface-hub>=0.34,<2" \
  "pyarrow>=14" "edge-tts>=6.1" "pytest>=8" "pyyaml>=6"

log "Installing this checkout editable without changing PyTorch"
uv pip install --no-config --python "$PYTHON" --no-deps -e "$ROOT"

if [[ "${SKIP_GPU_CHECK:-0}" == "1" ]]; then
  log "SKIP_GPU_CHECK=1 set; skipping GPU health diagnostics"
  exit 0
fi

log "Verifying official AMD ROCm PyTorch on gfx1151"
"$PYTHON" - <<'PY'
import sys
import torch

print(f"Python: {sys.version.split()[0]}")
hip = torch.version.hip
print(f"PyTorch: {torch.__version__} | HIP: {hip}")
available = torch.cuda.is_available()
print(f"torch.cuda.is_available(): {available}")
if hip is None:
    sys.exit("PyTorch is not a ROCm/HIP build (torch.version.hip is None). Install the official AMD gfx1151 wheels "
             "from https://stable.repo.amd.com/rocm/whl-next/ with the [device-gfx1151] extras.")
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

# The official [device-gfx1151] wheel carries the gfx1151 kernels; a tiny launch confirms they load.
x = torch.ones(4, device="cuda")
torch.cuda.synchronize()
print(f"GPU kernel launch: OK (sum={x.sum().item():.1f})")
if bf16:
    a = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
    value = (a @ a).float().sum().item()
    torch.cuda.synchronize()
    print(f"bf16 matmul on GPU: OK (sum={value:.2f})")

try:
    from pathlib import Path
    import torchfcpe
    checkpoint_path = Path(torchfcpe.__file__).resolve().parent / "assets" / "fcpe_c_v001.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"bundled checkpoint missing: {checkpoint_path}")
    # Load on CPU first: map_location="cuda" during torch.load can segfault under ROCm on gfx1151.
    bundled = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(bundled, dict) or "model" not in bundled:
        raise ValueError("unexpected torchfcpe checkpoint format")
    print("torchfcpe CPU map_location load: OK (keep map_location='cpu', then move the model with .to(device))")
except Exception as error:
    sys.exit(f"torchfcpe health check failed: {error}")
PY

cat <<'NOTES'

Health notes for gfx1151 (Radeon 8060S, 112 GiB unified memory):
  * Installed from the official AMD index https://stable.repo.amd.com/rocm/whl-next/ with the
    [device-gfx1151] extras (torch 2.15.0+rocm10.2.0, torchvision 0.29.2+rocm10.2.0,
    torchaudio 2.11.1+rocm10.2.0). Do not replace this with generic torch+rocm wheels.
  * torch.cuda.* is the ROCm HIP API; pass --device rocm to chibi-tts-ko (it resolves to PyTorch "cuda").
  * The reported ~112 GiB is shared CPU/GPU memory, not dedicated VRAM. Training defaults should use
    --precision bf16, num_workers=0 and pin_memory=false; leave headroom for the OS and other apps.
  * Opt in to torch.compile explicitly (COMPILE=1 -> --compile) only after a baseline run, because the
    first compilation is slow and adds memory pressure on unified memory.
  * torchfcpe: always load its bundled .pt with map_location="cpu" and then move it to the device;
    torch.load(path, map_location="cuda") can segfault under ROCm on gfx1151.
  * Check unified memory pressure with `free -h` or `amd-smi`; reduce BATCH_FRAMES/MICRO_BATCH_FRAMES
    if the desktop or other processes stall.

Next steps:
  .venv/bin/python scripts/download_korean_dataset.py --dataset kss --output data/kss --limit 2000
  ./scripts/train_kss_rocm.sh
  See docs/KOREAN_TRAINING.md for teacher distillation, add-voice and evaluation.
NOTES
