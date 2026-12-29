#!/usr/bin/env bash
# Turnkey local ROCm (gfx1151) Korean teacher synthesis/distillation or add-voice workflow.
#
# MODE=prepare     : synthesize a Korean corpus with an Edge-TTS or custom zero-shot teacher
#                    (prepare dataset), train on ROCm, export checkpoint and verify a sample WAV.
# MODE=add-voice   : clone a 10-30 s Korean speaker clip into an existing base (add-voice),
#                    fine-tune on ROCm, write the model and verify a sample WAV.
#
# Environment overrides:
#   MODE=prepare|add-voice (default prepare)  TEACHER=edge|custom (default edge)
#   TEACHER_CMD='... {text} ... {reference} ... {output} ...'   (required for TEACHER=custom)
#   EDGE_VOICE=ko-KR-SunHiNeural             REF_WAV=/path/to/reference.wav
#   BASE_DIR=./base                          WORK_DIR=$OUT_DIR/work (add-voice)
#   VOICE=teacher                            OUT_DIR=runs/teacher-<voice>-<teacher>
#   TEXTS=src/chibi_tts/corpus/texts.jsonl   DATA_DIR=$OUT_DIR/data   RUN_DIR=$OUT_DIR/run
#   SENTENCES=220                            HELD_OUT=16               STOP_AFTER=reference
#   STEPS=1000 | EPOCHS=3                    (STEPS wins; mutually exclusive; EPOCHS uses BATCH_SIZE or 32)
#   BATCH_SIZE=16                            BATCH_FRAMES=9000         MICRO_BATCH_FRAMES=4000
#   PRECISION=bf16                           DEVICE=rocm               COMPILE=0|1
#   NUM_WORKERS=0                            SAVE_EVERY=500            SEED=20261113
#   ALIGNER=mms                              SKIP_ASR_CHECK=1          FORCE_TEACHER=1
#   SAMPLE_TEXT='안녕하세요.'                  SAMPLE_WAV=$OUT_DIR/sample.wav
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"
  exit 0
fi

log() { printf '\n==> %s\n' "$*"; }
die() { printf 'train_teacher_rocm: error: %s\n' "$*" >&2; exit 1; }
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

MODE="${MODE:-prepare}"
TEACHER="${TEACHER:-edge}"
TEACHER_CMD="${TEACHER_CMD:-}"
EDGE_VOICE="${EDGE_VOICE:-ko-KR-SunHiNeural}"
REF_WAV="${REF_WAV:-}"
BASE_DIR="${BASE_DIR:-$ROOT/base}"
WORK_DIR="${WORK_DIR:-}"
VOICE="${VOICE:-teacher}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/teacher-${VOICE}-${TEACHER}}"
DATA_DIR="${DATA_DIR:-$OUT_DIR/data}"
RUN_DIR="${RUN_DIR:-$OUT_DIR/run}"
CKPT_DIR="${CKPT_DIR:-$OUT_DIR/checkpoint}"
SAMPLE_WAV="${SAMPLE_WAV:-$OUT_DIR/sample.wav}"
TEXTS="${TEXTS:-$ROOT/src/chibi_tts/corpus/texts.jsonl}"
SENTENCES="${SENTENCES:-220}"
HELD_OUT="${HELD_OUT:-16}"
STOP_AFTER="${STOP_AFTER:-}"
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
ALIGNER="${ALIGNER:-mms}"
SKIP_ASR_CHECK="${SKIP_ASR_CHECK:-1}"
FORCE_TEACHER="${FORCE_TEACHER:-0}"
SAMPLE_TEXT="${SAMPLE_TEXT:-안녕하세요. 한국어 음성 합성을 시작합니다.}"
SAMPLE_VOICE="${SAMPLE_VOICE:-$VOICE}"

case "$MODE" in
  prepare|add-voice) ;;
  *) die "MODE must be prepare or add-voice, got '$MODE'" ;;
esac
case "$TEACHER" in
  edge|custom) ;;
  *) die "TEACHER must be edge or custom, got '$TEACHER'" ;;
esac
if [[ "$TEACHER" == "custom" ]]; then
  [[ -n "$TEACHER_CMD" ]] || die "TEACHER=custom needs TEACHER_CMD with {text}, {reference} and {output} placeholders"
  [[ -n "$REF_WAV" ]] || die "TEACHER=custom needs REF_WAV=/path/to/10-30s-speaker.wav"
fi
if [[ -n "$REF_WAV" && ! -f "$REF_WAV" ]]; then
  die "REF_WAV does not exist: $REF_WAV"
fi
if [[ "$MODE" == "add-voice" ]]; then
  [[ -n "$REF_WAV" ]] || die "MODE=add-voice needs REF_WAV (10-30 seconds of one Korean speaker)"
  [[ -f "$BASE_DIR/last.pt" && -d "$BASE_DIR/model" ]] || die "BASE_DIR must contain last.pt and model/: $BASE_DIR"
fi
if [[ -n "$STEPS" && -n "$EPOCHS" ]]; then
  die "set STEPS or EPOCHS, not both"
fi
[[ -n "$STEPS" ]] && require_positive_int STEPS "$STEPS"
[[ -n "$EPOCHS" ]] && require_positive_int EPOCHS "$EPOCHS"
[[ -n "$BATCH_SIZE" ]] && require_positive_int BATCH_SIZE "$BATCH_SIZE"
[[ -n "$MAX_BATCH" ]] && require_positive_int MAX_BATCH "$MAX_BATCH"
[[ -n "$BATCH_FRAMES" ]] && require_positive_int BATCH_FRAMES "$BATCH_FRAMES"
[[ -n "$MICRO_BATCH_FRAMES" ]] && require_positive_int MICRO_BATCH_FRAMES "$MICRO_BATCH_FRAMES"
require_positive_int SENTENCES "$SENTENCES"
require_positive_int HELD_OUT "$HELD_OUT"
require_positive_int SAVE_EVERY "$SAVE_EVERY"
if [[ -n "$BATCH_SIZE" && -n "$MAX_BATCH" && "$BATCH_SIZE" != "$MAX_BATCH" ]]; then
  die "BATCH_SIZE and MAX_BATCH both set to different values ($BATCH_SIZE vs $MAX_BATCH)"
fi
EFFECTIVE_MAX_BATCH="${MAX_BATCH:-${BATCH_SIZE:-}}"

TEACHER_ARGS=(--teacher "$TEACHER")
if [[ "$TEACHER" == "custom" ]]; then
  TEACHER_ARGS+=(--teacher-cmd "$TEACHER_CMD")
else
  TEACHER_ARGS+=(--edge-voice "$EDGE_VOICE")
fi

mkdir -p "$OUT_DIR"

if [[ "$MODE" == "add-voice" ]]; then
  WORK_DIR="${WORK_DIR:-$OUT_DIR/work}"
  if [[ -n "$STEPS" ]]; then
    TARGET_STEPS="$STEPS"
  elif [[ -n "$EPOCHS" ]]; then
    if [[ -n "$BATCH_SIZE" ]]; then
      log "note: add-voice uses its built-in recipe; BATCH_SIZE=$BATCH_SIZE only sizes the EPOCHS estimate"
    fi
    EPOCH_BATCH="${BATCH_SIZE:-32}"
    TARGET_STEPS="$("$PY" - "$SENTENCES" "$EPOCH_BATCH" "$EPOCHS" <<'PY'
import math, sys
clips, batch, epochs = map(int, sys.argv[1:])
print(max(1, math.ceil(clips / batch) * epochs))
PY
)"
  else
    TARGET_STEPS=1000
  fi
  require_positive_int TARGET_STEPS "$TARGET_STEPS"

  log "Stage 1/2: add-voice ($VOICE from $REF_WAV; teacher=$TEACHER; steps=$TARGET_STEPS)"
  add_args=(add-voice --voice "$VOICE" --reference "$REF_WAV" --base "$BASE_DIR" --work "$WORK_DIR"
            --steps "$TARGET_STEPS" --sentences "$SENTENCES" --held-out "$HELD_OUT"
            --device "$DEVICE" --precision "$PRECISION" --aligner "$ALIGNER")
  add_args+=("${TEACHER_ARGS[@]}")
  [[ "$SKIP_ASR_CHECK" == "1" ]] && add_args+=(--skip-asr-check)
  [[ "$COMPILE" == "1" ]] && add_args+=(--compile)
  [[ -n "$STOP_AFTER" ]] && add_args+=(--stop-after "$STOP_AFTER")
  "$CLI" "${add_args[@]}"
  if [[ -n "$STOP_AFTER" && "$STOP_AFTER" != "model" ]]; then
    log "stopped after $STOP_AFTER as requested; rerun with the same environment without STOP_AFTER to continue"
    exit 0
  fi
  MODEL_DIR="$WORK_DIR/model"
else
  [[ -f "$TEXTS" ]] || die "TEXTS does not exist: $TEXTS"
  if [[ "$TEACHER" == "edge" && -z "$REF_WAV" ]]; then
    VOICE_REF="$OUT_DIR/edge-${VOICE}.json"
  else
    VOICE_REF="$REF_WAV"
  fi
  mkdir -p "$DATA_DIR"
  log "Stage 1/3: teacher synthesis (prepare dataset; teacher=$TEACHER; voice=$VOICE; output=$DATA_DIR)"
  if [[ ! -s "$DATA_DIR/annotations/summary.json" || "$FORCE_TEACHER" == "1" ]]; then
    prepare_args=(prepare dataset --texts "$TEXTS" --voice "${VOICE}=${VOICE_REF}" --output "$DATA_DIR"
                  --device "$DEVICE" --precision "$PRECISION" --aligner "$ALIGNER")
    prepare_args+=("${TEACHER_ARGS[@]}")
    [[ "$SKIP_ASR_CHECK" == "1" ]] && prepare_args+=(--skip-asr-check)
    [[ "$COMPILE" == "1" ]] && prepare_args+=(--compile)
    "$CLI" "${prepare_args[@]}"
  else
    log "reusing existing teacher dataset in $DATA_DIR"
  fi
  [[ -s "$DATA_DIR/annotations/train.jsonl" ]] || die "missing $DATA_DIR/annotations/train.jsonl"
  [[ -s "$DATA_DIR/annotations/validation.jsonl" ]] || die "missing $DATA_DIR/annotations/validation.jsonl"

  TRAIN_ROWS="$("$PY" - "$DATA_DIR/annotations/train.jsonl" <<'PY'
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    print(sum(1 for line in stream if line.strip()))
PY
)"
  [[ "$TRAIN_ROWS" =~ ^[1-9][0-9]*$ ]] || die "no training rows in $DATA_DIR/annotations/train.jsonl"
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

  log "Stage 2/3: train on $DEVICE with precision=$PRECISION, target_steps=$TARGET_STEPS, train_rows=$TRAIN_ROWS"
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
      train_args=(train --train "$DATA_DIR/annotations/train.jsonl" --validation "$DATA_DIR/annotations/validation.jsonl"
                  --output "$RUN_DIR" --resume "$RUN_DIR/last.pt" --steps "$TARGET_STEPS"
                  --device "$DEVICE" --precision "$PRECISION" --save-every "$SAVE_EVERY")
      [[ "$COMPILE" == "1" ]] && train_args+=(--compile)
      [[ -n "$NUM_WORKERS" ]] && train_args+=(--num-workers "$NUM_WORKERS")
      "$CLI" "${train_args[@]}"
    fi
  else
    IDENTITY="${IDENTITY:-$OUT_DIR/identity.json}"
    if [[ ! -s "$IDENTITY" ]]; then
      "$PY" - "$IDENTITY" "$VOICE" "$TEACHER" <<'PY'
import json, sys
from pathlib import Path
path, voice, teacher = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
entry = {"name": f"synthetic Korean teacher speech ({voice})", "source": f"teacher:{teacher}",
         "use": "distillation for chibi-tts-ko", "license": "check the teacher and voice terms before releasing"}
identity = {"name": f"chibi-tts-ko-{voice}", "version": "0.2.0", "license": "Apache-2.0", "data": [entry]}
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(identity, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
PY
    fi
    RECIPE_ARGS=()
    if [[ "$RECIPE_OVERRIDE" == "1" ]]; then
      RECIPE_FILE="$OUT_DIR/recipe.json"
      "$PY" - "$RECIPE_FILE" "$EFFECTIVE_MAX_BATCH" "$BATCH_FRAMES" "$MICRO_BATCH_FRAMES" <<'PY'
import json, sys
from pathlib import Path
path, max_batch, batch_frames, micro = sys.argv[1:]
recipe = {}
for key, value in (("max_batch", max_batch), ("batch_frames", batch_frames), ("micro_batch_frames", micro)):
    if value:
        recipe[key] = int(value)
Path(path).write_text(json.dumps(recipe, indent=1) + "\n", encoding="utf-8")
PY
      RECIPE_ARGS=(--recipe "$RECIPE_FILE")
    fi
    train_args=(train --train "$DATA_DIR/annotations/train.jsonl" --validation "$DATA_DIR/annotations/validation.jsonl"
                --output "$RUN_DIR" --voices "$VOICE" --identity "$IDENTITY" --steps "$TARGET_STEPS"
                --device "$DEVICE" --precision "$PRECISION" --save-every "$SAVE_EVERY")
    [[ "${#RECIPE_ARGS[@]}" -gt 0 ]] && train_args+=("${RECIPE_ARGS[@]}")
    [[ "$COMPILE" == "1" ]] && train_args+=(--compile)
    [[ -n "$NUM_WORKERS" ]] && train_args+=(--num-workers "$NUM_WORKERS")
    "$CLI" "${train_args[@]}"
  fi
  [[ -s "$RUN_DIR/last.pt" ]] || die "training did not write $RUN_DIR/last.pt"

  log "Stage 3/3: export checkpoint ($CKPT_DIR)"
  "$CLI" checkpoint "$RUN_DIR/last.pt" "$CKPT_DIR"
  MODEL_DIR="$CKPT_DIR"
fi

log "Stage final: synthesize sample WAV ($SAMPLE_WAV)"
"$CLI" speak --model "$MODEL_DIR" --voice "$SAMPLE_VOICE" --text "$SAMPLE_TEXT" \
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

log "Done: model=$MODEL_DIR sample=$SAMPLE_WAV"
