# Source this before running chibi-tts-ko on gfx1151: the PyTorch ROCm 7.0 wheel bundles an HSA runtime
# that can segfault on allocation against newer system ROCm drivers; preloading the system runtime avoids it.
if [ -f "${ROCM_ROOT:-/opt/rocm}/lib/libhsa-runtime64.so" ]; then
  export LD_PRELOAD="${ROCM_ROOT:-/opt/rocm}/lib/libhsa-runtime64.so${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export CHIBI_TTS_DEVICE="${CHIBI_TTS_DEVICE:-auto}"
