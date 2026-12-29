# Korean training on local AMD ROCm (`gfx1151` / Radeon 8060S)

This guide is for `chibi-tts-ko` on a Ryzen AI MAX+ PRO 395 with a Radeon 8060S
(`gfx1151`, 112 GiB unified memory).  Everything here runs locally; `src/chibi_tts` and the
checkpoint format stay unchanged, and the scripts only call the `chibi-tts-ko` CLI.

The files in this recipe are:

| File | Purpose |
| --- | --- |
| `scripts/setup_rocm_gfx1151.sh` | Idempotent `.venv` setup with ROCm PyTorch, data deps and GPU health checks |
| `scripts/download_korean_dataset.py` | Download/validate KSS, Zeroth or custom Hugging Face data into 24 kHz WAVs + `manifest.jsonl` |
| `scripts/train_kss_rocm.sh` | Dataset prep -> `prepare import-dataset` -> `train` -> `checkpoint` -> sample `speak` |
| `scripts/train_teacher_rocm.sh` | Teacher synthesis (`prepare dataset`) or `add-voice` -> fine-tune -> sample `speak` |
| `docs/KOREAN_TRAINING.md` | This guide |
| `tests/test_scripts_ko.py` | Unit tests for conversion, path safety, dry-run, shell syntax and CI YAML |

## 1. Target host and official ROCm 10.2.0 gfx1151 wheels

Read-only inspection of this host (Python 3.12.11, `uv` 0.8.4):

| Check | Observed value |
| --- | --- |
| CPU / GPU | `AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S` |
| GPU marketing name / arch | `AMD Radeon 8060S Graphics` / `gfx1151` (`amdgcn-amd-amdhsa--gfx1151`) |
| Unified memory | `114688 MiB` (~112 GiB shared CPU/GPU memory) |
| OS / kernel | Ubuntu 26.04.1 LTS (Resolute Raccoon), Linux `7.0.0-56-generic`, x86_64 |
| System ROCm packages | ROCm 10.2.0 (`/opt/rocm/core-10.2`, `amdrocm-*-10.2-gfx1151`), `/dev/kfd` and `/dev/dri/renderD128` present |
| `rocminfo` | Runtime 1.21, HSA agent `gfx1151`, GPU listed under `HSA Agents` |
| Official PyTorch wheel index | `https://stable.repo.amd.com/rocm/whl-next/` has cp311/cp312 `torch-2.15.0+rocm10.2.0`, `torchvision-0.29.2+rocm10.2.0`, `torchaudio-2.11.1+rocm10.2.0` plus `amd-torch-device-gfx1151` / `amd-torchvision-device-gfx1151` 10.2.0 wheels |
| Setup health check | prints `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)`, `gcnArchName`, `total_memory`, bf16 support, unified memory and `torchfcpe` CPU `map_location` status |

The exact official AMD install command for Ryzen AI MAX+ PRO 395 / Radeon 8060S
(`gfx1151`) is:

```sh
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1151]==2.15.0+rocm10.2.0" \
  "torchvision[device-gfx1151]==0.29.2+rocm10.2.0" \
  "torchaudio==2.11.1+rocm10.2.0"
```

`setup_rocm_gfx1151.sh` installs these exact specs with `uv pip` into `.venv`.  The
`[device-gfx1151]` extras pull `amd-torch-device-gfx1151` and
`amd-torchvision-device-gfx1151`, which carry the gfx1151 ROCm 10.2.0 device runtime and
kernels.  Do not substitute generic `torch+rocm` wheels from
`https://download.pytorch.org/whl/rocm*`, and do not strip the extras or use `--no-deps`:
those generic wheels lack this device runtime and have segfaulted Python/`libhsa-runtime64`
on this APU.

Notes that drive the setup:

* PyTorch exposes AMD ROCm through the CUDA API.  `--device rocm` is a `chibi-tts-ko`
  alias that resolves to PyTorch's `cuda` device; `torch.cuda.is_available()` is the ROCm
  check, and `torch.version.hip` must be non-null.
* `torchfcpe` loads its bundled `fcpe_c_v001.pt` with `torch.load(..., map_location=device)`.
  On ROCm / `gfx1151`, `map_location="cuda"` during `torch.load` can segfault.  Load the
  checkpoint on CPU first (`map_location="cpu"`) and then move the model with
  `.to(device)`; `chibi-tts-ko`'s audio code does this, and the setup health check verifies
  the safe CPU load path.
* `/opt/rocm` is the system ROCm 10.2.0 stack.  The official wheels install their own
  ROCm 10.2.0 runtime packages inside `.venv`; do not set `LD_LIBRARY_PATH` to mix them
  with another ROCm installation.
* Do not run ROCm/HIP GPU probes in CI or unit tests.  `tests/test_scripts_ko.py` runs
  offline with CPU Python only; use the official gfx1151 environment on the host.

## 2. Setup

```sh
./scripts/setup_rocm_gfx1151.sh
```

The script is idempotent.  It:

1. Prints host/GPU/driver diagnostics, creates or reuses `.venv` with Python 3.12 via `uv`,
2. installs the official AMD gfx1151 wheels with the exact index/specs above
   (`torch[device-gfx1151]==2.15.0+rocm10.2.0`,
   `torchvision[device-gfx1151]==0.29.2+rocm10.2.0`, `torchaudio==2.11.1+rocm10.2.0`)
   with dependency resolution enabled, so the device runtime/kernels are installed and
   PyPI cannot replace them with CPU/CUDA wheels,
3. installs data and training dependencies (`librosa`, `torchfcpe`, `transformers`,
   `huggingface-hub`, `pyarrow`, `edge-tts`, `pytest`, `pyyaml`, ...) and the package
   itself editable (`--no-deps -e .`),
4. runs the health diagnostics: `is_available`, device name/arch/memory, bf16 support,
   a small kernel/bf16 check, and the `torchfcpe` CPU `map_location` check.

Overrides: `VENV`, `PYTHON_VERSION`, `TORCH_VERSION`, `TORCHVISION_VERSION`,
`TORCHAUDIO_VERSION`, `ROCM_BUILD`, `ROCM_INDEX`, `ROCM_ROOT`, and `SKIP_GPU_CHECK=1`
for install-only debugging/CI.  A sanity check without retraining (run only inside the
official gfx1151 environment):

```sh
.venv/bin/python - <<'PY'
import torch
print(torch.__version__, torch.version.hip)
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0).gcnArchName, torch.cuda.is_bf16_supported())
PY
```

### Unified-memory tuning for `gfx1151`

The 112 GiB is shared CPU/GPU memory, not dedicated VRAM.  Large batches, pinned host
memory and several DataLoader workers can stall or OOM the whole desktop.  The defaults in
`chibi-tts-ko` and these scripts follow the safe gfx1151 profile:

* **Precision**: `PRECISION=bf16` (passed as `--precision bf16`) for training and
  inference; `fp32` is the fallback if you compare numerics, never `fp16` first.
* **Data loading**: `num_workers=0` and `pin_memory=false` are the defaults.  Only raise
  `NUM_WORKERS` if you have measured that workers help and have memory headroom.
* **Batch sizing**: `BATCH_SIZE` sets the sampler's `max_batch` (alias for `MAX_BATCH`);
  `BATCH_FRAMES` sets `batch_frames` (default recipe 9000); `MICRO_BATCH_FRAMES` limits
  each gradient-accumulation part.  If `amd-smi` or `free -h` shows pressure, lower
  `BATCH_SIZE` and/or `BATCH_FRAMES` first (e.g. `BATCH_SIZE=16 BATCH_FRAMES=4500`).
* **`--compile` is opt-in**: set `COMPILE=1` to pass `--compile` (`torch.compile` on the
  Transformer stacks).  Run one baseline first; first compilation is slow and compiled
  graphs use additional unified memory.
* **Monitoring**: in another terminal watch `amd-smi` (GPU activity/GTT) and `free -h`.
  Keep several GiB free for the OS and desktop; do not run two training jobs at once on
  this APU.
* **Resume**: rerunning the same training script resumes from `$RUN_DIR/last.pt`; recipe
  overrides are rejected on resume because the training state's recipe is fixed.  Start a
  new `RUN_DIR` (or unset the recipe variables) to change batch shape.
* **Logs**: `$RUN_DIR/metrics.jsonl` records loss, validation, steps/s and
  audio-seconds/s.  Expect the first steps to include warmup/allocation overhead.

## 3. Path A — Training on KSS, Zeroth or a custom Korean dataset

### Data licenses (read before training)

| Dataset | Hugging Face id | License | Notes |
| --- | --- | --- | --- |
| KSS | `Bingsu/KSS_Dataset` | **CC-BY-NC-SA-4.0** | 12,853 clips, one professional female speaker, 44.1 kHz; non-commercial and share-alike |
| Zeroth-Korean | `kresnik/zeroth_korean` | **CC-BY-4.0** | 22,263 train + 457 test clips, ~105 speakers, 16 kHz; attribution required |
| Custom | your dataset | check its card | Any Hugging Face audio dataset or a local KSS-format folder you are allowed to train on |

Keep the dataset credit and license in the training identity (`$OUT_DIR/identity.json`
generated by the training script) and check them again before publishing a checkpoint.

### Step 1: download/convert to 24 kHz mono + manifest

```sh
# KSS from Hugging Face (streaming; first 2,000 clips)
.venv/bin/python scripts/download_korean_dataset.py --dataset kss --output data/kss --limit 2000

# Validate + convert an already-downloaded KSS folder (transcript.v.1.4.txt + wavs/)
.venv/bin/python scripts/download_korean_dataset.py --dataset kss \
  --local-dir /data/KSS --output data/kss-local --limit 2000

# Zeroth from Hugging Face (multi-speaker; keep one source speaker with --source-speaker 61)
.venv/bin/python scripts/download_korean_dataset.py --dataset zeroth --output data/zeroth --limit 5000

# Any other Hugging Face dataset with audio/text columns
.venv/bin/python scripts/download_korean_dataset.py --dataset custom-hf \
  --hf-id owner/dataset --split train --audio-column audio --text-column text \
  --speaker-column speaker --output data/custom

# Plan only: validates a local KSS transcript; for Hugging Face prints the plan without networking
.venv/bin/python scripts/download_korean_dataset.py --dataset kss --output data/kss --limit 2000 --dry-run
```

The downloader writes `wavs/*.wav` (24 kHz mono 16-bit PCM) and an atomic
`manifest.jsonl` whose rows are exactly `{"audio": "wavs/....wav", "text": "...",
"speaker": "..."}`.  KSS text prefers `expanded_script`, falling back to
`original_script`; Zeroth keeps `speaker_id` as `zeroth-<id>`; custom HF uses your column
names.  Local KSS parsing rejects absolute paths, `..` traversal and escaping symlinks,
and all output names are hash-derived under `wavs/`.  Existing manifests are not
overwritten unless `--force` is passed.  HF downloads stream Parquet row groups through
`huggingface_hub` + `pyarrow` (no `datasets`/torchcodec dependency); `--dry-run` never
imports them, never uses the network and never writes files.

### Step 2: import, features and alignment

```sh
.venv/bin/chibi-tts-ko prepare import-dataset --format manifest \
  --input data/kss/manifest.jsonl --audio-root data/kss \
  --output data/kss/import --device rocm --skip-asr-check
```

`prepare import-dataset` resamples/converts to 24 kHz mono, trims, loudness-normalizes,
extracts features (mel, FCPE pitch, voicing, energy), force-aligns with the Korean CTC
aligner, verifies transcripts with ASR unless `--skip-asr-check` is set, and splits
train/validation deterministically by text.  For verified corpora such as KSS, skipping
the ASR check is reasonable; leave it on for scraped/custom audio.  The importer also
accepts `--format kss --input /data/KSS/transcript.v.1.4.txt` directly if you prefer not
to pre-convert.

### Step 3: turnkey training + checkpoint + sample

```sh
# Small first run: 2,000 clips, 2,000 steps (override with STEPS or EPOCHS)
LIMIT=2000 STEPS=2000 ./scripts/train_kss_rocm.sh

# Zeroth (explicit voices; auto-detects every speaker in the manifest when VOICES is unset)
DATASET=zeroth LIMIT=1000 VOICES=zeroth-61,zeroth-62 ./scripts/train_kss_rocm.sh

# Local KSS directory, no network
KSS_LOCAL_DIR=/data/KSS LIMIT=2000 STEPS=5000 ./scripts/train_kss_rocm.sh
```

Pipeline performed by `scripts/train_kss_rocm.sh`:

1. `download_korean_dataset.py` (skipped if `$DATA_DIR/manifest.jsonl` already exists),
2. `chibi-tts-ko prepare import-dataset --format manifest ... --device rocm` (skipped if
   annotations exist; `FORCE_IMPORT=1` redoes it),
3. `chibi-tts-ko train --device rocm --precision bf16 --steps N` (with optional
   `--recipe` from batch env vars and `--compile` when `COMPILE=1`),
4. `chibi-tts-ko checkpoint $RUN_DIR/last.pt $CKPT_DIR`,
5. `chibi-tts-ko speak --model $CKPT_DIR ... --device rocm` into `$OUT_DIR/sample.wav`, then
   asserts the WAV is non-empty 24 kHz mono.

Useful environment variables: `OUT_DIR`, `DATA_DIR`, `IMPORT_DIR`, `RUN_DIR`, `CKPT_DIR`,
`LIMIT`, `SPEAKER` (KSS speaker name, default `kss`), `VOICES` (comma-separated voices
passed to `train`), `EPOCHS` or `STEPS`, `BATCH_SIZE`/`MAX_BATCH`, `BATCH_FRAMES`,
`MICRO_BATCH_FRAMES`, `PRECISION`, `SAVE_EVERY`, `NUM_WORKERS`, `COMPILE`, `SKIP_ASR_CHECK`,
`VALIDATION_RATIO`, `SAMPLE_TEXT`.  `EPOCHS` converts to steps with
`ceil(train_rows / BATCH_SIZE) * EPOCHS` using `BATCH_SIZE` (or 32 if unset); note that
`batch_frames` may make actual batches smaller for long utterances.

Default output layout (for example with `OUT_DIR=runs/kss-rocm`):

```
data/kss/manifest.jsonl, wavs/        # downloaded/converted data
runs/kss-rocm/dataset/annotations/    # train.jsonl, validation.jsonl, features/
runs/kss-rocm/run/last.pt, metrics.jsonl
runs/kss-rocm/checkpoint/             # model.safetensors, config.json
runs/kss-rocm/sample.wav
```

## 4. Path B — Distilling from Korean zero-shot teachers and `add-voice`

There are two teacher workflows: synthesizing a training corpus (`prepare dataset`) or
cloning a 10–30 s speaker clip into an existing model (`add-voice`).  Both run the teacher
on this computer/API and fine-tune locally on ROCm.

### The teacher contract

`chibi-tts-ko prepare dataset` and `add-voice` call a teacher through `TEACHER`:

* `edge` (baseline): Microsoft Edge TTS Korean voices, non-cloning.  Requires the
  `edge-tts` package (installed by setup) and `ffmpeg` on `PATH` for MP3 -> WAV.  Pick a
  voice with `EDGE_VOICE=ko-KR-SunHiNeural` or `ko-KR-InJoonNeural`.  This is a cloud
  baseline, not a clone of your speaker, and is subject to Microsoft's service terms.
* `custom`: a command template run directly for each sentence (split once with `shlex.split`
  and executed without a shell, so text is never re-parsed as shell syntax or placeholders).
  Placeholders are `{text}`, `{reference}` (the `REF_WAV`), `{output}` (write a WAV here) and
  `{seed}`.  The same values are also exported as `CHIBI_TTS_TEXT`, `CHIBI_TTS_REFERENCE`,
  `CHIBI_TTS_OUTPUT`, `CHIBI_TTS_SEED`, etc.  The command must write a readable audio
  file to `{output}` (24 kHz mono WAV is ideal; the pipeline resamples).

Wrap a Korean zero-shot TTS engine in a small command that follows that contract.  The
exact upstream CLI differs by version, so keep the wrapper in your own environment and
point `TEACHER_CMD` at it:

| Engine | Role | Example wrapper (adapt paths/flags to your installed version) |
| --- | --- | --- |
| CosyVoice2 / CosyVoice3 | Korean zero-shot cloning from a reference clip | `TEACHER_CMD='python ko_teacher_adapter.py cosyvoice --text "{text}" --reference "{reference}" --output "{output}"'` (adapter calls `CosyVoice2/CosyVoice3` `inference_zero_shot` with prompt audio) |
| Qwen3-TTS | Korean zero-shot / voice-clone teacher | `TEACHER_CMD='python ko_teacher_adapter.py qwen3-tts --text "{text}" --reference "{reference}" --output "{output}"'` |
| Fish Speech | Korean/English zero-shot cloning | `TEACHER_CMD='python ko_teacher_adapter.py fish-speech --text "{text}" --reference "{reference}" --output "{output}"'` |
| Edge-TTS | Fast, reproducible, non-cloning baseline | `TEACHER=edge EDGE_VOICE=ko-KR-SunHiNeural` (no `TEACHER_CMD`) |

For each custom engine, the adapter should: load the model once (cache it), read the
reference clip, synthesize `{text}` with the same speaker, write 16/24 kHz mono WAV to
`{output}`, and exit non-zero on failure.  Generated teacher audio from some engines carries
watermarks/terms and may not be usable as a released dataset; record the teacher and
license in your identity and check before publishing.  The teacher's own verification
step still checks that each clip says its text.

### `train_teacher_rocm.sh` modes

`MODE=prepare` (default):

```sh
# Edge-TTS Korean baseline corpus (380 sentences from src/chibi_tts/corpus/texts.jsonl)
MODE=prepare TEACHER=edge EDGE_VOICE=ko-KR-SunHiNeural \
  OUT_DIR=runs/teacher-edge STEPS=2000 ./scripts/train_teacher_rocm.sh

# Custom zero-shot teacher with a reference speaker clip
MODE=prepare TEACHER=custom \
  REF_WAV=/data/ref_ko_15s.wav \
  TEACHER_CMD='python ko_teacher_adapter.py cosyvoice --text "{text}" --reference "{reference}" --output "{output}"' \
  OUT_DIR=runs/teacher-cosyvoice STEPS=5000 ./scripts/train_teacher_rocm.sh
```

This runs `prepare dataset` into `$DATA_DIR` (skipped if its annotations exist;
`FORCE_TEACHER=1` redoes it), `train --device rocm --precision bf16`, `checkpoint`, and a
`speak` sample verification.  `TEXTS` defaults to the bundled Korean corpus
(`src/chibi_tts/corpus/texts.jsonl`); pass your own JSONL with `text_id`, `text` and
`split` fields to synthesize a larger corpus.  `VOICE` names the synthetic voice (default
`teacher`).

`MODE=add-voice` (fine-tune a 10–30 s Korean speaker clip into a base model):

The base folder must contain `last.pt` (training state), `model/` (published checkpoint)
and `replay/` (clips of the base's existing voices with `manifest.jsonl`).  Download or
build a base for the Korean model, then:

```sh
# Clone with a custom zero-shot teacher
MODE=add-voice TEACHER=custom \
  REF_WAV=me_15s.wav \
  TEACHER_CMD='python ko_teacher_adapter.py qwen3-tts --text "{text}" --reference "{reference}" --output "{output}"' \
  BASE_DIR=/path/to/base OUT_DIR=runs/voice-me STEPS=1000 \
  ./scripts/train_teacher_rocm.sh

# Edge-TTS baseline voice (uses the clip only as the reference identity; Edge does not clone it)
MODE=add-voice TEACHER=edge REF_WAV=me_15s.wav \
  BASE_DIR=/path/to/base OUT_DIR=runs/voice-edge STEPS=1000 \
  ./scripts/train_teacher_rocm.sh
```

Recording tips: 10–30 seconds of one speaker, clean mono speech, no music/noise/overlap,
16 kHz+ (24 kHz mono WAV preferred), quiet room.  `add-voice` first writes previews to
`$WORK_DIR/reference/preview-*.wav`; listen before the long run.  `STOP_AFTER=reference`
stops after the previews, and rerunning the same command without it continues from where
it stopped.  `add-voice` mixes replay clips of the base's voices so they are not forgotten,
adds the new voice embedding, and measures phase noise.  Its training uses its own built-in
recipe; `BATCH_SIZE` is only used to estimate `EPOCHS`, while `STEPS` is passed directly to
`--steps`.  The resulting model is at `$OUT_DIR/work/model` and the script verifies a
sample WAV from it.

Environment summary for `train_teacher_rocm.sh`: `MODE`, `TEACHER`, `TEACHER_CMD`,
`EDGE_VOICE`, `REF_WAV`, `BASE_DIR`, `WORK_DIR`, `VOICE`, `OUT_DIR`, `TEXTS`, `DATA_DIR`,
`RUN_DIR`, `CKPT_DIR`, `SENTENCES`, `HELD_OUT`, `STOP_AFTER`, `STEPS`, `EPOCHS`,
`BATCH_SIZE`, `MAX_BATCH`, `BATCH_FRAMES`, `MICRO_BATCH_FRAMES`, `PRECISION`, `SAVE_EVERY`,
`NUM_WORKERS`, `COMPILE`, `SKIP_ASR_CHECK`, `ALIGNER`, `FORCE_TEACHER`, `SAMPLE_TEXT`.

## 5. Evaluation (Korean PER/CER)

`chibi-tts-ko evaluate` compares a checkpoint with its reference recordings and generates
new sentences outside the training text:

```sh
# Optional: install the ASR backend used for PER/CER (faster-whisper is the default)
uv pip install --python .venv/bin/python faster-whisper

.venv/bin/chibi-tts-ko evaluate \
  --model runs/kss-rocm/checkpoint \
  --annotations runs/kss-rocm/dataset/annotations \
  --output runs/kss-rocm/eval --device rocm

# Acoustic-only pass (no ASR download/transcription)
.venv/bin/chibi-tts-ko evaluate --model runs/kss-rocm/checkpoint \
  --annotations runs/kss-rocm/dataset/annotations \
  --output runs/kss-rocm/eval-noasr --device rocm --skip-asr-check
```

`evaluate` writes samples and `report.json` with per-clip and mean metrics per split and
voice: generated/reference **CER** (character error rate) and **PER** (Jamo phoneme error
rate), duration ratio, mel DTW distance and pitch standard deviation.  Use the held-out
`validation`/`test` splits and the novel sentences; never report train-split CER/PER as
quality.  Compare teacher vs student and re-run after `add-voice` to check that existing
voices did not regress.

## 6. Exporting for CPU, WebAssembly and Android

A trained checkpoint folder (`model.safetensors` + `config.json`) is the portable artifact:

```sh
.venv/bin/chibi-tts-ko checkpoint runs/kss-rocm/run/last.pt runs/kss-rocm/checkpoint
# optional packed int4 weights alongside the fp32 checkpoint
.venv/bin/chibi-tts-ko checkpoint runs/kss-rocm/run/last.pt runs/kss-rocm/checkpoint --int4

# CPU reference smoke test before leaving ROCm
.venv/bin/chibi-tts-ko speak --model runs/kss-rocm/checkpoint --voice kss \
  --text "안녕하세요. 한국어 음성 합성입니다." --output runs/kss-rocm/sample-cpu.wav --device cpu
```

* The `checkpoint` command embeds the run's identity (`name`, `version`, `license`,
  `source`, `data`) and the model configuration; keep those accurate when uploading or
  sharing.  Do not commit checkpoints, WAVs, datasets or runs to Git (`runs/`, `data/`,
  `*.safetensors`, `*.wav` are ignored).
* For the browser, hand the checkpoint to `chibi-runtime`'s converter (see its README) to
  produce the GGUF/int4 runtime assets; the runtime is the consumer of the checkpoint, not
  this training repository.
* For Android, bundle the same `chibi-runtime` GGUF/int4 artifacts in `orca-companion` and
  run its on-device inference path.  The model architecture and tokenizer are in
  `config.json`/checkpoint, so no ROCm-specific build is needed on device; verify on CPU
  first, then in the runtime, then on a physical Android device for latency and memory.
* Re-run `evaluate` and a CPU `speak` sample for the exported checkpoint, and check the
  license/attribution of KSS (CC-BY-NC-SA-4.0), Zeroth (CC-BY-4.0) or your own data and
  teacher before redistribution.

## 7. Quick reference and troubleshooting

```sh
# One-time setup
./scripts/setup_rocm_gfx1151.sh

# Dataset -> training -> checkpoint -> sample
LIMIT=2000 STEPS=2000 ./scripts/train_kss_rocm.sh

# Teacher corpus or add-voice
MODE=prepare TEACHER=edge EDGE_VOICE=ko-KR-SunHiNeural ./scripts/train_teacher_rocm.sh
MODE=add-voice TEACHER=custom REF_WAV=me.wav TEACHER_CMD='...' BASE_DIR=base ./scripts/train_teacher_rocm.sh

# Local unit tests (no network, no GPU)
.venv/bin/python -m pytest tests/test_scripts_ko.py -v
bash -n scripts/*.sh
```

| Symptom | Fix |
| --- | --- |
| `torch.version.hip is None` or `torch.cuda.is_available() == False` | Rerun `scripts/setup_rocm_gfx1151.sh`; make sure the ROCm index was used and do not `uv sync` over the ROCm torch with a CPU wheel. Check `/dev/kfd` and group membership (`video`, `render`). |
| Segfault in `libhsa-runtime64.so` on first GPU op | You are likely on a generic `torch+rocm` wheel without the gfx1151 device runtime. Rerun `scripts/setup_rocm_gfx1151.sh` so it installs `torch[device-gfx1151]==2.15.0+rocm10.2.0`, `torchvision[device-gfx1151]==0.29.2+rocm10.2.0`, `torchaudio==2.11.1+rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/` with dependencies enabled. |
| `torchfcpe` segfault while loading bundled model | Load with `map_location="cpu"`, then `.to(device)`; never `map_location="cuda"` under ROCm on gfx1151. |
| OOM / desktop stutter on gfx1151 | Unified memory is shared. Lower `BATCH_SIZE` and/or `BATCH_FRAMES`/`MICRO_BATCH_FRAMES`, keep `NUM_WORKERS=0`, leave `COMPILE` off for the baseline, close GPU-heavy apps, monitor `free -h`/`amd-smi`. |
| `prepare dataset` / `add-voice` teacher fails | For `TEACHER=edge`, install `ffmpeg` on `PATH`; for `custom`, verify `TEACHER_CMD` writes `{output}`, split it as shell-like argv with `shlex.split` (no shell runs it), and that `REF_WAV` exists. |
| `add-voice` says base already has voice | Use a new `VOICE` name or a fresh `WORK_DIR`; rerunning the same `WORK_DIR` continues an existing run. |
| Training state / validation mismatch | Keep the same imported annotations and voices; use `--init-from`/a new `RUN_DIR` rather than changing data under an existing run, and do not change recipe overrides on resume. |
| Hugging Face download needs auth or fails | Both default datasets are public/ungated; check network/proxy, or use `--local-dir` for a local KSS copy. Ensure `huggingface-hub` and `pyarrow` are installed (`./scripts/setup_rocm_gfx1151.sh`). |
