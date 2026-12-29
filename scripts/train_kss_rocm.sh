#!/usr/bin/env bash
# Turnkey local ROCm (gfx1151) training on a Korean speech corpus.
#
# Pipeline: data prep -> chibi-tts-ko prepare import-dataset -> train --device rocm --precision bf16
#           -> checkpoint -> speak sample WAV verification.
#
# Environment overrides:
#   DATASET=kss|zeroth (default kss)     OUT_DIR=runs/kss-rocm
#   DATA_DIR=data/kss                    IMPORT_DIR=$OUT_DIR/dataset   RUN_DIR=$OUT_DIR/run
#   LIMIT=2000                           KSS_LOCAL_DIR=/path/to/KSS   (validate/convert a local KSS dir)
#   SPEAKER=kss                          VOICES=kss[,voice2,...]      (auto-detected for zeroth when empty)
#   SOURCE_SPEAKER=61                    (zeroth: keep only this source speaker_id)
#   STEPS=2000 | EPOCHS=4                (STEPS wins; mutually exclusive; EPOCHS uses BATCH_SIZE or 32)
#   BATCH_SIZE=16 | MAX_BATCH=16         BATCH_FRAMES=9000            MICRO_BATCH_FRAMES=4000
#   PRECISION=bf16                       DEVICE=rocm                  COMPILE=0|1
#   NUM_WORKERS=0                        SAVE_EVERY=500               SEED=20261113
#   SKIP_ASR_CHECK=1                     VALIDATION_RATIO=0.05        ALIGNER=mms
#   SAMPLE_TEXT='안녕하세요.'              SAMPLE_VOICE=<first voice>   SAMPLE_WAV=$OUT_DIR/sample.wav
#   FORCE_DOWNLOAD=1                     FORCE_IMPORT=1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
  exit 0
fi

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'train_kss_rocm: error: %s\n' "$*" >&2; exit 1; }
require_positive_int() {
  local name="$1" value="$2"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "$name must be a positive integer, got '$value'"
}

VENV="${VENV:-$ROOT/.venv}"
PY="$VENV/bin/python"
[[ -x "$PY" ]] || die "missing $VENV; run scripts/setup_rocm_gfx1151.sh first"
if [[ -x "$VENV/bin/chibi-tts-ko" ]]; then
  CLI="$VENV/bin/chibi-tts-ko"
elif [[ -x "$VENV/bin/chibi-tts" ]]; then
  CLI="$VENV/bin/chibi-tts"
else
  die "no chibi-tts-ko console script in $VENV; run scripts/setup_rocm_gfx1151.sh"
fi

DATASET="${DATASET:-kss}"
case "$DATASET" in
  kss|zeroth) ;;
  *) die "DATASET must be kss or zeroth, got '$DATASET'" ;;
esac
OUT_DIR="${OUT_DIR:-$ROOT/runs/${DATASET}-rocm}"
DATA_DIR="${DATA_DIR:-$ROOT/data/${DATASET}}"
IMPORT_DIR="${IMPORT_DIR:-$OUT_DIR/dataset}"
RUN_DIR="${RUN_DIR:-$OUT_DIR/run}"
CKPT_DIR="${CKPT_DIR:-$OUT_DIR/checkpoint}"
SAMPLE_WAV="${SAMPLE_WAV:-$OUT_DIR/sample.wav}"
SPEAKER="${SPEAKER:-kss}"
VOICES="${VOICES:-}"
LIMIT="${LIMIT:-}"
KSS_LOCAL_DIR="${KSS_LOCAL_DIR:-}"
SOURCE_SPEAKER="${SOURCE_SPEAKER:-}"
STEPS="${STEPS:-}"
EPOCHS="${EPOCHS:-}"
BATCH_SIZE="${BATCH_SIZE:-}"
MAX_BATCH="${MAX_BATCH:-}"
BATCH_FRAMES="${BATCH_FRAMES:-}"
MICRO_BATCH_FRAMES="${MICRO_BATCH_FRAMES:-}"
PRECISION="${PRECISION:-bf16}"
DEVICE="${DEVICE:-rocm}"
COMPILE="${COMPILE:-0}"
NUM_WORKERS="${NUM_WORKERS:-}"
SAVE_EVERY="${SAVE_EVERY:-500}"
SEED="${SEED:-20261113}"
SKIP_ASR_CHECK="${SKIP_ASR_CHECK:-1}"
VALIDATION_RATIO="${VALIDATION_RATIO:-0.05}"
ALIGNER="${ALIGNER:-mms}"
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-0}"
FORCE_IMPORT="${FORCE_IMPORT:-0}"
SAMPLE_TEXT="${SAMPLE_TEXT:-안녕하세요. 한국어 음성 합성을 시작합니다.}"

if [[ -n "$STEPS" && -n "$EPOCHS" ]]; then
  die "set STEPS or EPOCHS, not both"
fi
[[ -n "$STEPS" ]] && require_positive_int STEPS "$STEPS"
[[ -n "$EPOCHS" ]] && require_positive_int EPOCHS "$EPOCHS"
[[ -n "$LIMIT" ]] && require_positive_int LIMIT "$LIMIT"
[[ -n "$BATCH_SIZE" ]] && require_positive_int BATCH_SIZE "$BATCH_SIZE"
[[ -n "$MAX_BATCH" ]] && require_positive_int MAX_BATCH "$MAX_BATCH"
[[ -n "$BATCH_FRAMES" ]] && require_positive_int BATCH_FRAMES "$BATCH_FRAMES"
[[ -n "$MICRO_BATCH_FRAMES" ]] && require_positive_int MICRO_BATCH_FRAMES "$MICRO_BATCH_FRAMES"
require_positive_int SAVE_EVERY "$SAVE_EVERY"
if [[ -n "$BATCH_SIZE" && -n "$MAX_BATCH" && "$BATCH_SIZE" != "$MAX_BATCH" ]]; then
  die "BATCH_SIZE and MAX_BATCH both set to different values ($BATCH_SIZE vs $MAX_BATCH)"
fi
EFFECTIVE_MAX_BATCH="${MAX_BATCH:-${BATCH_SIZE:-}}"
if [[ "$DATASET" == "zeroth" && -n "$KSS_LOCAL_DIR" ]]; then
  die "KSS_LOCAL_DIR is only for DATASET=kss"
fi
if [[ -n "$KSS_LOCAL_DIR" && ! -d "$KSS_LOCAL_DIR" ]]; then
  die "KSS_LOCAL_DIR does not exist: $KSS_LOCAL_DIR"
fi

mkdir -p "$OUT_DIR" "$DATA_DIR" "$IMPORT_DIR"

log "Stage 1/5: dataset preparation ($DATASET -> $DATA_DIR)"
if [[ ! -s "$DATA_DIR/manifest.jsonl" || "$FORCE_DOWNLOAD" == "1" ]]; then
  download_args=(--dataset "$DATASET" --output "$DATA_DIR" --target-sr 24000)
  [[ -n "$LIMIT" ]] && download_args+=(--limit "$LIMIT")
  [[ "$FORCE_DOWNLOAD" == "1" && -s "$DATA_DIR/manifest.jsonl" ]] && download_args+=(--force)
  if [[ "$DATASET" == "kss" ]]; then
    download_args+=(--speaker "$SPEAKER")
    [[ -n "$KSS_LOCAL_DIR" ]] && download_args+=(--local-dir "$KSS_LOCAL_DIR")
  else
    [[ -n "$SOURCE_SPEAKER" ]] && download_args+=(--source-speaker "$SOURCE_SPEAKER")
  fi
  "$PY" "$ROOT/scripts/download_korean_dataset.py" "${download_args[@]}"
else
  log "reusing existing $DATA_DIR/manifest.jsonl"
fi
[[ -s "$DATA_DIR/manifest.jsonl" ]] || die "missing $DATA_DIR/manifest.jsonl after preparation"

if [[ -z "$VOICES" ]]; then
  if [[ "$DATASET" == "kss" ]]; then
    VOICES="$SPEAKER"
  else
    VOICES="$("$PY" - "$DATA_DIR/manifest.jsonl" <<'PY'
import json, sys
speakers = sorted({json.loads(line)["speaker"] for line in open(sys.argv[1], encoding="utf-8") if line.strip()})
if not speakers:
    raise SystemExit("manifest has no speakers")
print(",".join(speakers))
PY
)"
  fi
fi

log "Stage 2/5: import-dataset (24 kHz mono, features, alignment; voices: $VOICES)"
if [[ ! -s "$IMPORT_DIR/annotations/train.jsonl" || ! -s "$IMPORT_DIR/annotations/validation.jsonl" || "$FORCE_IMPORT" == "1" ]]; then
  import_args=(prepare import-dataset --format manifest --input "$DATA_DIR/manifest.jsonl" --audio-root "$DATA_DIR"
               --output "$IMPORT_DIR" --validation-ratio "$VALIDATION_RATIO" --seed "$SEED"
               --aligner "$ALIGNER" --device "$DEVICE")
  if [[ "$SKIP_ASR_CHECK" == "1" ]]; then
    import_args+=(--skip-asr-check)
  fi
  "$CLI" "${import_args[@]}"
else
  log "reusing existing annotations in $IMPORT_DIR/annotations"
fi
[[ -s "$IMPORT_DIR/annotations/train.jsonl" ]] || die "missing $IMPORT_DIR/annotations/train.jsonl"
[[ -s "$IMPORT_DIR/annotations/validation.jsonl" ]] || die "missing $IMPORT_DIR/annotations/validation.jsonl"

TRAIN_ROWS="$("$PY" - "$IMPORT_DIR/annotations/train.jsonl" <<'PY'
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    print(sum(1 for line in stream if line.strip()))
PY
)"
[[ "$TRAIN_ROWS" =~ ^[1-9][0-9]*$ ]] || die "no training rows in $IMPORT_DIR/annotations/train.jsonl"

if [[ -n "$STEPS" ]]; then
  TARGET_STEPS="$STEPS"
elif [[ -n "$EPOCHS" ]]; then
  EPOCH_BATCH="${BATCH_SIZE:-32}"
  TARGET_STEPS="$("$PY" - "$TRAIN_ROWS" "$EPOCH_BATCH" "$EPOCHS" <<'PY'
import math, sys
rows, batch, epochs = map(int, sys.argv[1:])
print(max(1, math.ceil(rows / batch) * epochs))
PY
)"
else
  TARGET_STEPS=2000
fi
require_positive_int TARGET_STEPS "$TARGET_STEPS"

RECIPE_OVERRIDE=0
[[ -n "$EFFECTIVE_MAX_BATCH$BATCH_FRAMES$MICRO_BATCH_FRAMES" ]] && RECIPE_OVERRIDE=1
if [[ -f "$RUN_DIR/last.pt" && "$RECIPE_OVERRIDE" == "1" ]]; then
  die "recipe overrides (BATCH_SIZE/MAX_BATCH/BATCH_FRAMES/MICRO_BATCH_FRAMES) cannot change on resume; unset them or use a new RUN_DIR"
fi

log "Stage 3/5: train on $DEVICE with precision=$PRECISION, target_steps=$TARGET_STEPS, train_rows=$TRAIN_ROWS"
if [[ -f "$RUN_DIR/last.pt" ]]; then
  CURRENT_STEP="$("$PY" - "$RUN_DIR/last.pt" <<'PY'
import sys, torch
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
print(int(state["step"]))
PY
)"
  if [[ "$CURRENT_STEP" -ge "$TARGET_STEPS" ]]; then
    log "run is already at step $CURRENT_STEP (target $TARGET_STEPS); skipping training"
  else
    train_args=(train --train "$IMPORT_DIR/annotations/train.jsonl" --validation "$IMPORT_DIR/annotations/validation.jsonl"
                --output "$RUN_DIR" --resume "$RUN_DIR/last.pt" --steps "$TARGET_STEPS"
                --device "$DEVICE" --precision "$PRECISION" --save-every "$SAVE_EVERY")
    [[ "$COMPILE" == "1" ]] && train_args+=(--compile)
    [[ -n "$NUM_WORKERS" ]] && train_args+=(--num-workers "$NUM_WORKERS")
    "$CLI" "${train_args[@]}"
  fi
else
  IDENTITY="${IDENTITY:-$OUT_DIR/identity.json}"
  if [[ ! -s "$IDENTITY" ]]; then
    "$PY" - "$IDENTITY" "$DATASET" <<'PY'
import json, sys
from pathlib import Path
path, dataset = Path(sys.argv[1]), sys.argv[2]
if dataset == "kss":
    entry = {"name": "KSS Dataset (Korean Single Speaker Speech Dataset)", "source": "https://huggingface.co/datasets/Bingsu/KSS_Dataset",
             "use": "Korean speech corpus for chibi-tts-ko training", "license": "CC-BY-NC-SA-4.0"}
else:
    entry = {"name": "Zeroth-Korean Dataset", "source": "https://huggingface.co/datasets/kresnik/zeroth_korean",
             "use": "Korean speech corpus for chibi-tts-ko training", "license": "CC-BY-4.0"}
identity = {"name": f"chibi-tts-ko-{dataset}", "version": "0.2.0", "license": "Apache-2.0", "data": [entry]}
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(identity, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
PY
  fi
  RECIPE_ARGS=()
  if [[ "$RECIPE_OVERRIDE" == "1" ]]; then
    RECIPE_FILE="$OUT_DIR/recipe.json"
    "$PY" - "$RECIPE_FILE" "$EFFECTIVE_MAX_BATCH" "$BATCH_FRAMES" "$MICRO_BATCH_FRAMES" <<'PY'
import json, sys
path, max_batch, batch_frames, micro = sys.argv[1:]
recipe = {}
for key, value in (("max_batch", max_batch), ("batch_frames", batch_frames), ("micro_batch_frames", micro)):
    if value:
        recipe[key] = int(value)
Path = __import__("pathlib").Path
Path(path).write_text(json.dumps(recipe, indent=1) + "\n", encoding="utf-8")
PY
    RECIPE_ARGS=(--recipe "$RECIPE_FILE")
  fi
  train_args=(train --train "$IMPORT_DIR/annotations/train.jsonl" --validation "$IMPORT_DIR/annotations/validation.jsonl"
              --output "$RUN_DIR" --voices "$VOICES" --identity "$IDENTITY" --steps "$TARGET_STEPS"
              --device "$DEVICE" --precision "$PRECISION" --save-every "$SAVE_EVERY")
  [[ "${#RECIPE_ARGS[@]}" -gt 0 ]] && train_args+=("${RECIPE_ARGS[@]}")
  [[ "$COMPILE" == "1" ]] && train_args+=(--compile)
  [[ -n "$NUM_WORKERS" ]] && train_args+=(--num-workers "$NUM_WORKERS")
  "$CLI" "${train_args[@]}"
fi
[[ -s "$RUN_DIR/last.pt" ]] || die "training did not write $RUN_DIR/last.pt"

log "Stage 4/5: export checkpoint ($CKPT_DIR)"
"$CLI" checkpoint "$RUN_DIR/last.pt" "$CKPT_DIR"

log "Stage 5/5: synthesize sample WAV ($SAMPLE_WAV)"
SAMPLE_VOICE="${SAMPLE_VOICE:-${VOICES%%,*}}"
"$CLI" speak --model "$CKPT_DIR" --voice "$SAMPLE_VOICE" --text "$SAMPLE_TEXT" \
  --output "$SAMPLE_WAV" --device "$DEVICE" --seed "$SEED"
"$PY" - "$SAMPLE_WAV" <<'PY'
import soundfile as sf
import sys
path = sys.argv[1]
info = sf.info(path)
if info.frames <= 0:
    raise SystemExit(f"sample WAV is empty: {path}")
if info.samplerate != 24000 or info.channels != 1:
    raise SystemExit(f"sample WAV must be 24 kHz mono, got {info.samplerate} Hz / {info.channels} ch: {path}")
print(f"sample ok: {path} ({info.duration:.2f}s, {info.samplerate} Hz, {info.channels} ch)")
PY

log "Done: checkpoint=$CKPT_DIR sample=$SAMPLE_WAV"
