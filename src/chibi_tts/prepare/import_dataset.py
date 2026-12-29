"""Import an existing Korean speech dataset without a teacher.

    chibi-tts prepare import-dataset --format kss --input /data/KSS/transcript.v.1.4.txt --output data/kss
    chibi-tts prepare import-dataset --format ljspeech --input /data/LJSpeech/metadata.csv --output data/lj
    chibi-tts prepare import-dataset --format manifest --input /data/ko/manifest.jsonl --output data/ko --skip-asr-check

Supported formats: ``kss`` (``relpath|orig|norm|...``), ``ljspeech`` (``id|text`` or ``wav_path|text``) and
``manifest`` JSONL (``{"audio": ..., "text": ..., "speaker": ...}``, single or multi-speaker). Clips are resampled to
24 kHz mono, trimmed, loudness-normalized, feature-extracted, force-aligned with the Korean CTC aligner, optionally
ASR-verified, and split deterministically into ``annotations/train.jsonl`` and ``annotations/validation.jsonl``.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from ..audio import load_audio, normalize_loudness, trim_edges
from ..config import Config
from ..device import resolve_device
from ..text import g2p
from .annotate import annotate
from .asr import load_asr
from .dataset import write_jsonl
from .features import prepare as prepare_features

AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3")


def _sanitized_stem(value):
    stem = Path(str(value)).with_suffix("").as_posix().replace("/", "_")
    stem = re.sub(r"[^0-9A-Za-z_.-]+", "_", stem).strip("._")
    return stem or "clip"


def _clip_digest(source_key, audio_path, speaker, extra=""):
    payload = f"{source_key}\0{audio_path}\0{speaker}"
    if extra:
        payload += f"\0{extra}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _check_unique_ids(rows, where):
    seen = set()
    for row in rows:
        identifier = row.get("id")
        if not identifier:
            raise ValueError(f"{where}: a row has no clip id")
        if identifier in seen:
            raise ValueError(f"{where}: duplicate clip id {identifier!r}; refusing to overwrite audio")
        seen.add(identifier)


def _resolve_audio(candidates):
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise ValueError(f"audio file not found: {candidates[0]}")


def parse_kss(transcript, audio_root=None, speaker="kss"):
    transcript = Path(transcript)
    base = Path(audio_root) if audio_root else transcript.parent
    rows = []
    for line in transcript.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) < 2:
            continue
        relative = fields[0].strip()
        original = fields[1].strip()
        normalized = fields[2].strip() if len(fields) > 2 else ""
        text = normalized or original
        if not text:
            continue
        audio = _resolve_audio([base / "wavs" / relative, base / relative])
        stem = _sanitized_stem(relative)
        digest = _clip_digest(relative, str(audio), speaker)
        rows.append({"id": f"kss_{stem}_{digest}", "text": text, "speaker": speaker, "audio": str(audio),
                     "orig": original, "format": "kss"})
    return rows


def parse_ljspeech(metadata, audio_root=None, speaker="ljspeech"):
    metadata = Path(metadata)
    base = Path(audio_root) if audio_root else metadata.parent
    rows = []
    for line in metadata.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split("|")
        if len(fields) < 2:
            continue
        key, original = fields[0].strip(), fields[1].strip()
        normalized = fields[2].strip() if len(fields) > 2 else ""
        text = normalized or original
        if not text:
            continue
        if key.lower().endswith(AUDIO_SUFFIXES):
            audio = _resolve_audio([base / key, metadata.parent / key])
        else:
            audio = _resolve_audio([base / "wavs" / f"{key}.wav", base / f"{key}.wav", metadata.parent / "wavs" / f"{key}.wav"])
        stem = _sanitized_stem(key)
        digest = _clip_digest(key, str(audio), speaker)
        rows.append({"id": f"ljspeech_{stem}_{digest}", "text": text, "speaker": speaker, "audio": str(audio),
                     "orig": original, "format": "ljspeech"})
    return rows


def parse_manifest(path, audio_root=None, default_speaker="default"):
    path = Path(path)
    base = Path(audio_root) if audio_root else path.parent
    rows, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        audio_field, text = row.get("audio"), row.get("text")
        if not audio_field or not text:
            raise ValueError(f"{path}:{number}: a manifest row needs 'audio' and 'text'")
        audio_path = Path(audio_field)
        audio = audio_path if audio_path.is_absolute() else base / audio_path
        if not audio.exists() and not audio_path.is_absolute():
            fallback = path.parent / audio_path
            if fallback.exists():
                audio = fallback
        if not audio.exists():
            raise ValueError(f"{path}:{number}: audio file not found: {audio}")
        speaker = str(row.get("speaker") or default_speaker)
        explicit = row.get("id")
        if explicit is not None:
            identifier = str(explicit)
            if identifier in seen:
                raise ValueError(f"{path}:{number}: duplicate id {identifier!r}")
        else:
            stem = _sanitized_stem(audio_field)
            digest = _clip_digest(audio_field, str(audio), speaker, str(text))
            base_id = f"{_sanitized_stem(speaker)}_{stem}_{digest}"
            identifier, suffix = base_id, 2
            while identifier in seen:
                identifier = f"{base_id}_{suffix}"
                suffix += 1
        seen.add(identifier)
        rows.append({"id": identifier, "text": str(text).strip(), "speaker": speaker, "audio": str(audio),
                     "format": "manifest", "orig": str(row.get("orig", text))})
    return rows


def split_by_text(rows, validation_ratio=0.1, seed=20261113):
    """Deterministic train/validation split grouped by normalized/phonemic text (no text leaks across splits)."""
    if not rows:
        raise ValueError("the dataset has no usable rows")
    groups = defaultdict(list)
    row_keys = []
    for row in rows:
        key = g2p(row["text"])
        row_keys.append(key)
        groups[key].append(row)
    ordered = sorted(groups, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest())
    if len(ordered) < 2:
        raise ValueError("need at least two distinct texts after normalization for a train/validation split "
                         "(normalized/phonemic keys must not collapse to one group)")
    count = int(round(len(ordered) * float(validation_ratio)))
    count = min(max(count, 1), len(ordered) - 1) if validation_ratio > 0 else 0
    validation = set(ordered[:count])
    for row, key in zip(rows, row_keys):
        row["split"] = "validation" if key in validation else "train"
    return rows


def preprocess(rows, output, config, target_db=-20.0, peak=0.95, log=print):
    """Resample (24 kHz mono), trim silence and loudness-normalize every clip; write wav24/ and split manifests."""
    # Plan every filename and verify uniqueness before creating directories or writing any audio.
    plans, seen_ids, seen_names = [], set(), set()
    for row in rows:
        identifier = row.get("id")
        if not identifier:
            raise ValueError("preprocess: a row has no clip id")
        if identifier in seen_ids:
            raise ValueError(f"preprocess: duplicate clip id {identifier!r}; refusing to overwrite audio")
        seen_ids.add(identifier)
        name = f"{hashlib.sha256(identifier.encode('utf-8')).hexdigest()[:24]}.wav"
        if name in seen_names:
            raise ValueError(f"preprocess: clip filename collision for {identifier!r}: {name}")
        seen_names.add(name)
        plans.append((row, name))
    output = Path(output)
    wav_dir = output / "wav24"
    wav_dir.mkdir(parents=True, exist_ok=True)
    by_split = defaultdict(list)
    for number, (row, name) in enumerate(plans, 1):
        wave = load_audio(row["audio"], config.sample_rate)
        if not wave.size:
            raise ValueError(f"empty recording: {row['audio']}")
        wave = trim_edges(wave, config)
        if not wave.size:
            raise ValueError(f"recording is silent after trimming: {row['audio']}")
        wave = normalize_loudness(wave, target_db=target_db, peak=peak)
        import soundfile as sf
        sf.write(wav_dir / name, wave, config.sample_rate, subtype="PCM_16")
        manifest_row = {"id": row["id"], "text": row["text"], "voice_id": row["speaker"], "split": row["split"],
                        "audio": f"wav24/{name}", "text_id": row["id"], "origin": row.get("format", "dataset"),
                        "source_license": row.get("source_license", "given")}
        by_split[row["split"]].append(manifest_row)
        if number % 500 == 0:
            log(f"preprocessed {number}/{len(rows)} clips")
    for split in ("train", "validation", "test"):
        write_jsonl(output / f"manifest.{split}.jsonl", by_split[split])
    return output


def import_dataset(input_path, output, fmt="manifest", *, audio_root=None, speaker=None, validation_ratio=0.1,
                   seed=20261113, aligner="mms", aligner_model=None, device="auto", asr_backend="faster-whisper",
                   asr_model=None, asr_cmd=None, skip_asr_check=False, log=print):
    """End-to-end import of a Korean dataset into ``output``; returns the annotations folder."""
    input_path, output = Path(input_path), Path(output)
    if fmt == "kss":
        rows = parse_kss(input_path, audio_root, speaker or "kss")
    elif fmt == "ljspeech":
        rows = parse_ljspeech(input_path, audio_root, speaker or "ljspeech")
    elif fmt == "manifest":
        rows = parse_manifest(input_path, audio_root, speaker or "default")
    else:
        raise ValueError(f"unknown dataset format {fmt!r}")
    if not rows:
        raise ValueError(f"{input_path} has no rows")
    for row in rows:
        row.setdefault("format", fmt)
    _check_unique_ids(rows, f"import {input_path}")
    rows = split_by_text(rows, validation_ratio, seed)
    voices = tuple(sorted({row["speaker"] for row in rows}))
    config = Config(voices=voices)
    output.mkdir(parents=True, exist_ok=True)
    resolved_device = resolve_device(device)
    preprocess(rows, output, config, log=log)
    for split in ("train", "validation", "test"):
        log(f"features: {split}")
        prepare_features(output / f"manifest.{split}.jsonl", output / "features", split, config, device=resolved_device)
    asr = None if skip_asr_check else load_asr(asr_backend, asr_model, asr_cmd, device=device)
    annotations = annotate(output / "features", output / "annotations", config, aligner=aligner,
                           aligner_model=aligner_model, device=device, asr=asr, log=log)
    summary = json.loads((output / "annotations" / "summary.json").read_text(encoding="utf-8"))
    log(json.dumps({"voices": list(voices), "splits": {split: summary["splits"][split]["accepted"]
                                                        for split in ("train", "validation", "test")}}, ensure_ascii=False))
    return output / "annotations"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts prepare import-dataset", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", choices=("kss", "ljspeech", "manifest"), required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="KSS transcript.v.1.4.txt, LJSpeech metadata.csv or a JSONL manifest")
    parser.add_argument("--audio-root", type=Path, help="base folder of the audio paths (default: input's folder)")
    parser.add_argument("--speaker", help="voice name for single-speaker KSS/LJSpeech formats")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--aligner", choices=("mms", "wav2vec2"), default="mms")
    parser.add_argument("--aligner-model", help="HuggingFace Korean wav2vec2 CTC model for --aligner wav2vec2")
    parser.add_argument("--device", default="auto", help="auto|cuda|rocm|mps|cpu")
    parser.add_argument("--asr-backend", choices=("faster-whisper", "qwen3-asr", "sensevoice", "command", "none"),
                        default="faster-whisper")
    parser.add_argument("--asr-model", help="ASR model id")
    parser.add_argument("--asr-cmd", help="command transcript template with {audio} and optional {output}")
    parser.add_argument("--skip-asr-check", action="store_true",
                        help="trust the transcripts (for verified corpora such as KSS)")
    args = parser.parse_args(argv)
    if not 0 <= args.validation_ratio < 1:
        parser.error("--validation-ratio must be in [0, 1)")
    started = time.time()
    import_dataset(args.input, args.output, args.format, audio_root=args.audio_root, speaker=args.speaker,
                   validation_ratio=args.validation_ratio, seed=args.seed, aligner=args.aligner,
                   aligner_model=args.aligner_model, device=args.device, asr_backend=args.asr_backend,
                   asr_model=args.asr_model, asr_cmd=args.asr_cmd, skip_asr_check=args.skip_asr_check,
                   log=lambda message: print(f"[{time.time() - started:7.1f}s] {message}", flush=True))
