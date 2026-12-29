#!/usr/bin/env bash
# Set up a local ROCm (gfx1151 / Radeon 8060S) virtual environment for chibi-tts-ko.
# Standard `uv sync` stays a CPU-CI install; this script installs the official AMD multi-arch gfx1151 wheel.
set -euo pipefail

ROCM_ROOT="${ROCM_ROOT:-/opt/rocm}"
TORCH_VERSION="${TORCH_VERSION:-2.15.0+rocm10.2.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.29.2+rocm10.2.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.11.1+rocm10.2.0}"
AMD_INDEX="${AMD_INDEX:-https://stable.repo.amd.com/rocm/whl-next/}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required: https://docs.astral.sh/uv/" >&2
  exit 1
fi

if command -v rocminfo >/dev/null 2>&1; then
  arch="$(rocminfo 2>/dev/null | grep -m1 -oE 'gfx[0-9]+' || true)"
  echo "ROCm GPU: ${arch:-unknown}"
else
  echo "rocminfo not found; assuming ROCm is under $ROCM_ROOT" >&2
fi

uv venv --python 3.12 .venv
# Official AMD ROCm 10.2.0 multi-arch wheel with gfx1151 kernels; no missing /opt/amdgpu files or HSA preload needed.
uv pip install --no-config --python .venv/bin/python --index-url "$AMD_INDEX" \
  "torch[device-gfx1151]==${TORCH_VERSION}" "torchvision[device-gfx1151]==${TORCHVISION_VERSION}" \
  "torchaudio==${TORCHAUDIO_VERSION}"
# Install the package itself without dependencies, then the non-torch data dependencies.
uv pip install --no-config --python .venv/bin/python --no-deps -e .
uv pip install --no-config --python .venv/bin/python \
  "numpy==2.4.6" "soundfile==0.14.0" "safetensors==0.8.0" "scipy==1.17.1" "librosa==0.11.0" \
  "numba==0.68.1" "llvmlite==0.50.0" "torchfcpe==0.0.4" "transformers==4.57.6" \
  "huggingface-hub==0.36.2" "pytest==9.2.0" "pyyaml>=6" "onnx>=1.17,<2" "onnxruntime==1.22.0"

cat > scripts/rocm-env.sh <<'ENV'
# Device selection for chibi-tts-ko on local ROCm/gfx1151. The official AMD wheel needs no LD_PRELOAD.
export CHIBI_TTS_DEVICE="${CHIBI_TTS_DEVICE:-auto}"
ENV
chmod +x scripts/rocm-env.sh
chmod +x scripts/setup_rocm.sh

echo
echo "Environment ready. Verify with:"
echo "  source scripts/rocm-env.sh"
echo "  .venv/bin/python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))'"
