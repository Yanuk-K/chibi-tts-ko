#!/usr/bin/env bash
# Set up a local ROCm (gfx1151 / Radeon 8060S) virtual environment for chibi-tts-ko.
# Standard `uv sync` stays a CPU-CI install; this script installs the ROCm PyTorch wheel into .venv.
set -euo pipefail

ROCM_ROOT="${ROCM_ROOT:-/opt/rocm}"
TORCH_VERSION="${TORCH_VERSION:-2.10.0}"
ROCM_INDEX="${ROCM_INDEX:-https://download.pytorch.org/whl/rocm7.0}"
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
# ROCm wheel first so later dependency installs do not replace it with a CPU/CUDA wheel.
uv pip install --python .venv/bin/python --index-url "$ROCM_INDEX" \
  "torch==${TORCH_VERSION}" "torchaudio==${TORCH_VERSION}"
# Install the package itself without dependencies, then the non-torch data extras.
uv pip install --python .venv/bin/python --no-deps -e .
uv pip install --python .venv/bin/python \
  "numpy==2.4.6" "soundfile==0.14.0" "safetensors==0.8.0" "scipy==1.17.1" "librosa==0.11.0" \
  "numba==0.68.1" "llvmlite==0.50.0" "torchfcpe==0.0.4" "transformers==4.57.6" \
  "huggingface-hub==0.36.2" "pytest==9.2.0"

cat > scripts/rocm-env.sh <<'ENV'
# Source this before running chibi-tts-ko on gfx1151: the PyTorch ROCm 7.0 wheel bundles an HSA runtime
# that can segfault on allocation against newer system ROCm drivers; preloading the system runtime avoids it.
if [ -f "${ROCM_ROOT:-/opt/rocm}/lib/libhsa-runtime64.so" ]; then
  export LD_PRELOAD="${ROCM_ROOT:-/opt/rocm}/lib/libhsa-runtime64.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export CHIBI_TTS_DEVICE="${CHIBI_TTS_DEVICE:-auto}"
ENV
chmod +x scripts/rocm-env.sh
chmod +x scripts/setup_rocm.sh

echo
echo "Environment ready. Verify with:"
echo "  source scripts/rocm-env.sh"
echo "  .venv/bin/python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))'"
