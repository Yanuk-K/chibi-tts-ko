<p align="center"><img src="assets/banner.png" alt="chibi-tts-ko" width="768"></p>

<p align="center"><b>chibi-tts-ko</b>: a small Korean speech synthesizer — Korean text in, 24 kHz speech out. Pure-Python Korean G2P, positional Jamo tokens, a 4.5M-parameter Transformer, and first-class local AMD ROCm (<code>gfx1151</code> / Radeon 8060S) training.</p>

<p align="center">
  <a href="#architecture">Architecture</a> · <a href="#install">Install</a> · <a href="#local-amd-rocm-gfx1151">ROCm</a> · <a href="#quick-start">Quick start</a> · <a href="#training">Training</a> · <a href="#adding-a-voice">Add-voice</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 4.5M" src="assets/badges/parameters.svg">
  <img alt="Weights: 3.1 MB int4" src="assets/badges/weights.svg">
  <img alt="Korean G2P" src="assets/badges/python.svg">
</p>

This repository is the Korean port of [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) (Apache-2.0). The upstream Japanese front end (`chibi-yomi`, Irodori-TTS teacher) is replaced by a deterministic Korean G2P and pluggable Korean teachers while keeping the 4.5M-parameter network, duration/prosody/acoustic Transformer stages and the 24 kHz source-filter vocoder (and therefore the `chibi-runtime` tensor interface) intact.

## Architecture

Text is normalized (NFC, punctuation, native/Sino-Korean numbers, counters, units and symbols) and split into Korean sentences. The pure-Python G2P applies the standard Korean phonological rules — palatalization, ㅎ aspiration/deletion, double-coda simplification, liaison, coda neutralization, tensification, nasalization and liquidization — then decomposes every surface syllable into positional Jamo tokens:

- 18 onset consonant tokens `L_ㄱ`…`L_ㅎ` (the silent onset `ㅇ` has no token so a vowel's first acoustic frame is its onset),
- 21 vowel tokens `V_ㅏ`…`V_ㅣ`,
- 7 surface coda tokens `T_ㄱ`, `T_ㄴ`, `T_ㄷ`, `T_ㄹ`, `T_ㅁ`, `T_ㅂ`, `T_ㅇ`,
- boundary tokens `<pad>`, `<bos>`, `<eos>`, `<sil>`, `<sp>`, `,`, `.`, `?`, `!`, `…`.

Every token carries a Korean intonation class 0–3 (statement, continuation, question, exclamation) derived from its clause punctuation, replacing the Japanese pitch-accent/devoicing layer. In the 4.5M-parameter voice model a Transformer text encoder reads the tokens, a duration predictor gives each token its frames of 256 samples (24 kHz), a prosody Transformer predicts pitch, voicing and energy per frame, and an acoustic Transformer follows. A source-filter vocoder shapes a pulse train and noise with per-frame filters into 24 kHz speech. Deterministic: the same text, seed and model give the same samples.

## Install

Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/Yanuk-K/chibi-tts-ko.git
cd chibi-tts-ko
uv sync --extra data          # CPU install / CI; standard uv sync stays CPU-clean
uv run chibi-tts-ko --help
```

`uv sync` resolves PyTorch from the CPU index so CPU users and GitHub Actions do not download multi-GB CUDA wheels. For a local AMD ROCm (or NVIDIA) GPU, install the matching PyTorch wheel into `.venv` with `scripts/setup_rocm.sh` below, or for NVIDIA use the usual CUDA index.

## Local AMD ROCm (`gfx1151`)

Verified on this repository with an **AMD Ryzen AI MAX+ PRO 395 / Radeon 8060S (`gfx1151`)**:

```sh
bash scripts/setup_rocm.sh
source scripts/rocm-env.sh
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
# 2.15.0+rocm10.2.0 7.17.26434 True AMD Radeon 8060S Graphics
```

What the script does and why:

- creates `.venv` (Python 3.12) and installs the official AMD multi-arch `torch[device-gfx1151]==2.15.0+rocm10.2.0` / `torchaudio==2.11.1+rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`, then the non-torch data dependencies;
- the `[device-gfx1151]` extra pulls matching `rocm[libraries,device-gfx1151]==10.2.0` kernels, so no `LD_PRELOAD` HSA workaround or missing `/opt/amdgpu` files are needed;
- writes `scripts/rocm-env.sh` (device selection defaults to `auto`);
- device defaults: `--device auto` detects `torch.version.hip is not None` and reports `cuda` (HIP), `is_rocm=true`, `is_gfx1151=true`, `unified_memory=true`;
- precision defaults: `--precision auto` chooses `bf16` on `gfx1151`/ROCm when bf16 is supported and falls back to `fp32` (explicit `--precision auto|bf16|fp16|fp32` is available);
- `torch.compile` is **strictly opt-in** (`--compile`, off by default) so `gfx1151` never trips Triton/Inductor incompatibilities accidentally;
- safe unified-memory APU defaults: `num_workers=0`, `pin_memory=false` (overridable with `--num-workers` / `--pin-memory/--no-pin-memory`);
- torchfcpe F0 weights are loaded on CPU then moved to the device, which is safe across ROCm and CPU environments.

Example KSS training on `gfx1151`:

```sh
source scripts/rocm-env.sh
.venv/bin/chibi-tts-ko prepare import-dataset \
    --format kss --input /data/KSS/transcript.v.1.4.txt \
    --output data/kss --skip-asr-check --device auto
.venv/bin/chibi-tts-ko train \
    --train data/kss/annotations/train.jsonl --validation data/kss/annotations/validation.jsonl \
    --output runs/kss --voices kss --identity identity.json --device auto --precision auto
.venv/bin/chibi-tts-ko checkpoint runs/kss/last.pt runs/kss/model --int4
.venv/bin/chibi-tts-ko speak --model runs/kss/model --voice kss \
    --text "안녕하세요, 반갑습니다." --output hello.wav --device auto
```

`identity.json` gives the checkpoint's name, version, license and data credits:

```json
{"name": "chibi-tts-ko-kss", "version": "0.1.0", "license": "Apache-2.0",
 "data": [{"name": "KSS", "source": "https://github.com/supertone-inc/KSS", "use": "training speech"}]}
```

On a machine without a GPU, run the same commands with `--device cpu`; training works everywhere PyTorch works.

## Quick start

A checkpoint is a folder with `model.safetensors` and `config.json`. The Python API:

```python
from chibi_tts.infer import load, speak
from chibi_tts.text import KoreanReader

model = load("runs/kss/model")
wave, utterances = speak(model, KoreanReader(), "안녕하세요, 반갑습니다.", "kss")
```

The CLI:

```sh
.venv/bin/chibi-tts-ko speak --model runs/kss/model --voice kss \
    --text "안녕하세요, 반갑습니다." --output hello.wav --device auto
```

`chibi-tts` is installed as an alias of `chibi-tts-ko`. Commands: `speak`, `prepare import-dataset`, `prepare dataset`, `train`, `checkpoint`, `evaluate`, `add-voice`.

## Korean datasets (Path A: no teacher)

`prepare import-dataset` turns an existing Korean corpus directly into features, forced-alignments and deterministic train/validation annotations:

```sh
# KSS: transcript.v.1.4.txt with relpath|orig|norm|... and wavs/<relpath>
.venv/bin/chibi-tts-ko prepare import-dataset --format kss --input /data/KSS/transcript.v.1.4.txt \
    --output data/kss --skip-asr-check --device auto

# LJSpeech-style: metadata.csv with id|text or wav_path|text
.venv/bin/chibi-tts-ko prepare import-dataset --format ljspeech --input /data/ko/metadata.csv \
    --audio-root /data/ko --output data/lj --skip-asr-check

# Multi-speaker JSONL: {"audio": "...", "text": "...", "speaker": "..."}
.venv/bin/chibi-tts-ko prepare import-dataset --format manifest --input /data/ko/manifest.jsonl \
    --output data/ko --validation-ratio 0.1 --seed 20261113
```

The pipeline resamples to 24 kHz mono, trims leading/trailing silence, loudness-normalizes to −20 dBFS RMS, runs Korean G2P, aligns with Korean CTC forced alignment, extracts `torchfcpe` F0 + mel/energy features, splits deterministically by text (no leakage), and writes `annotations/train.jsonl` and `annotations/validation.jsonl` (plus an empty `test.jsonl`). Clips are verified by Korean ASR unless `--skip-asr-check` is passed (use it for verified studio corpora such as KSS).

Forced alignment is pluggable:

- `--aligner mms` (default): `torchaudio.pipelines.MMS_FA` (16 kHz wav2vec2 CTC over romanized characters, 20 ms frames, mapped through Hangul/Jamo romanization and merged back to Jamo durations on the 24 kHz / 256-sample grid);
- `--aligner wav2vec2 --aligner-model <hf-repo>`: a HuggingFace Korean wav2vec2 CTC model whose vocabulary contains the Jamo tokens or the same romanized labels.

ASR backends (`--asr-backend`): `faster-whisper` (built-in, needs the `evaluate` extra), `qwen3-asr`, `sensevoice` (optional Python packages or command override), or `command` with `--asr-cmd '... {audio} ... {output}'`. Every alignment guarantees integer durations summing exactly to the clip's frame count and rejects clips through confidence, weak-run, duration and vowel-voicing gates.

## Korean TTS teacher (Path B: zero-shot distillation and `add-voice`)

`prepare dataset` and `add-voice` use a pluggable Korean TTS teacher. Nothing is hardcoded to a broken dependency: choose `--teacher custom` and pass any local cloning model through `--teacher-cmd`:

```sh
# CosyVoice2/3, Qwen3-TTS, F5-TTS, Fish Speech or your own server wrapper
.venv/bin/chibi-tts-ko prepare dataset --texts texts.jsonl --voice me=me.wav \
    --teacher custom \
    --teacher-cmd 'my-ko-tts --text {text} --reference {reference} --output {output} --seed {seed}' \
    --output data/me --aligner mms --device auto

# Non-cloning Korean multi-voice baseline with Edge TTS (needs `uv pip install edge-tts`)
.venv/bin/chibi-tts-ko prepare dataset --texts texts.jsonl --voice sunhi=any.wav --teacher edge \
    --edge-voice ko-KR-SunHiNeural --output data/sunhi --device auto

# HTTP server: POST JSON {text, language:"ko", seed, voice, reference} -> WAV bytes / base64 / path
.venv/bin/chibi-tts-ko prepare dataset --texts texts.jsonl --voice me=me.wav \
    --teacher http --teacher-url http://127.0.0.1:9000/tts --output data/me
```

The template is split once with `shlex.split` and executed without a shell; placeholders `{text}`, `{output}`, `{voice}`, `{reference}`, `{references}`, `{voice_id}` and `{seed}` are substituted once per argv element, so shell syntax and literal `{seed}` inside the text arrive untouched. The same values arrive in `CHIBI_TTS_TEXT`, `CHIBI_TTS_OUTPUT`, `CHIBI_TTS_VOICE`, `CHIBI_TTS_REFERENCE`, `CHIBI_TTS_REFERENCES`, `CHIBI_TTS_VOICE_ID`, `CHIBI_TTS_SEED`, `CHIBI_TTS_LANGUAGE=ko`. Presets `qwen3-tts`, `cosyvoice` and `f5-tts` are aliases of `custom` and require `--teacher-cmd` (or `CHIBI_TTS_<PRESET>_CMD`). `--teacher module:factory` loads a Python teacher class.

Teacher clips are verified by forced alignment (weak phones / misread runs), and failed clips are retried once with new seeds. The bundled Korean corpus (`src/chibi_tts/corpus/texts.jsonl`, CC0-1.0) has 3,600 unique phonetically balanced sentences in deterministic train/validation/test splits, generated by `scripts/generate_korean_corpus.py` and validated by `tests/test_corpus_ko.py`; `chibi-tts-ko.voice.validate_corpus()` also validates it. Turnkey `scripts/download_korean_dataset.py`, `scripts/train_kss_rocm.sh`, `scripts/train_teacher_rocm.sh` and the step-by-step guide in [docs/KOREAN_TRAINING.md](docs/KOREAN_TRAINING.md) wrap the same CLI.

### Add a voice

```sh
.venv/bin/chibi-tts-ko add-voice --voice me --reference me.wav --base base/ --work work/me \
    --teacher custom --teacher-cmd 'my-ko-tts --text {text} --reference {reference} --output {output}' \
    --sentences 220 --held-out 16 --device auto
```

The base is a folder with `last.pt` (training state), `model/` (published checkpoint) and `replay/` (`manifest.jsonl` + clips of the base voices). The new voice's clips are mixed with replay clips, fine-tuned with the base state (`--init-from`), and a phase-noise depth for the new voice is measured from the teacher's test clips and written into the checkpoint. `--stop-after reference|texts|teacher|data|train|model` stops between stages; re-running continues.

## Training

```sh
.venv/bin/chibi-tts-ko train \
    --train data/kss/annotations/train.jsonl --validation data/kss/annotations/validation.jsonl \
    --output runs/kss --voices kss --identity identity.json \
    --device auto --precision auto --steps 100000
```

`--recipe small.json` overrides recipe keys for quick smoke runs (`batch_frames`, `max_batch`, `gan_start`, `micro_batch_frames`, ...). `--resume runs/x/last.pt` continues identically; `--init-from base/last.pt --config new.json` adds voices. `--device auto|cuda|rocm|mps|cpu`, `--precision auto|bf16|fp16|fp32`, `--compile` (opt-in), `--num-workers`, `--pin-memory/--no-pin-memory`. Checkpoints are float32 `model.safetensors` + `config.json`; `checkpoint ... --int4` also writes a packed int4 `model.int4.safetensors` (~3 MB class) beside them. Training logs device name, HIP version, GCN arch, precision, GPU memory and validation metrics to stdout and `metrics.jsonl`.

## ONNX / int4 export

```sh
.venv/bin/chibi-tts-ko export-onnx --checkpoint runs/kss/model --output build/kss-onnx --verify
# or the standalone wrapper:
.venv/bin/python scripts/export_onnx.py --checkpoint runs/kss/model --output build/kss-onnx --quantize-int8 --int4 --verify
```

Exports two dynamic-shape ONNX Runtime graphs (`encoder_duration.onnx` and `decoder_vocoder.onnx`), a manifest with the Korean vocab/prosody metadata, checksum verification, optional dynamic int8 graphs and symmetric per-channel int4 weights (`int4_weights.bin`). `--verify` compares the ONNX Runtime output against the PyTorch model and prints `corr`/`max_abs_diff`/RTF. `checkpoint --int4` remains available for a packed int4 copy beside the float32 checkpoint.

## Evaluate

```sh
.venv/bin/chibi-tts-ko evaluate --model runs/kss/model --annotations data/kss/annotations \
    --output eval/kss --device auto --asr-backend faster-whisper
# or skip ASR: --skip-asr-check
```

`evaluate` synthesizes held-out and novel Korean sentences, writes WAVs, compares duration, pitch spread and mel-DTW with references, checks the front end reproduces the annotated tokens, and (unless skipped) transcribes with Korean ASR to report both character error rate (CER) and Jamo phoneme error rate (PER).

## Tests

```sh
.venv/bin/pytest -v          # or: uv run pytest -v
```

Tests cover Korean phonological rules, numbers/units, sentence splitting, positional Jamo tokens and intonation classes, CTC duration math/frame-sum invariants/confidence gates, dataset import (KSS, LJSpeech, multi-speaker manifest, resampling/loudness/splitting), MMS Jamo mapping, teacher adapters and `add-voice`, ROCm/gfx1151 device and precision defaults, compile opt-in, model forward/loss/training step/checkpoint/int4, and `speak()` producing a valid 24 kHz mono WAV. GitHub Actions runs the suite on every push and pull request (`.github/workflows/ci.yml`).

## Acknowledgements

- The upstream project is [simulacra-inc/chibi-tts](https://github.com/simulacra-inc/chibi-tts) (Apache-2.0), from which the architecture, training recipe, runtime interface and original Japanese code come.
- The code began from [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0) by Muhammed Nazeem (n4ze3m).
- The Korean corpus in `src/chibi_tts/corpus/` is synthetic data written for this project under CC0 1.0.
- Forced alignment uses [torchaudio](https://pytorch.org/audio/) `MMS_FA` (BSD-3-Clause; multilingual wav2vec2 CTC by Meta). F0 tracking uses [torchfcpe](https://github.com/CNChTu/FCPE) (MIT). Optional ASR backends are `faster-whisper`, Qwen3-ASR and SenseVoice; optional non-cloning voices use Edge TTS.
- Upstream Japanese components no longer used at runtime (Irodori-TTS, chibi-yomi, japanese-hubert) remain credited in the upstream repository; their Apache-2.0/MIT licences and attributions are preserved here.

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)). The upstream `LICENSE` and copyright notices are preserved.
