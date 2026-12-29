#!/usr/bin/env python3
"""Download or validate a Korean speech corpus as 24 kHz mono WAVs and ``manifest.jsonl``.

The output folder is ready for::

    chibi-tts-ko prepare import-dataset --format manifest --input data/kss/manifest.jsonl \
        --output data/kss/import --device rocm

Supported sources (schemas verified live against the public Hugging Face Parquet files):

* ``kss`` -- ``Bingsu/KSS_Dataset`` (CC-BY-NC-SA-4.0, single female speaker, 44.1 kHz) or a
  local KSS directory containing ``transcript.v.1.4.txt``.  Text prefers ``expanded_script``.
* ``zeroth`` -- ``kresnik/zeroth_korean`` (CC-BY-4.0, multi-speaker, 16 kHz; columns
  ``id``, ``speaker_id``, ``chapter_id``, ``path``, ``audio``, ``text``).
* ``custom-hf`` -- any Hugging Face dataset with audio/text columns stored in Parquet;
  pass ``--hf-id`` and override ``--text-column`` / ``--audio-column`` /
  ``--speaker-column`` as needed.

Hugging Face downloads use ``huggingface_hub`` (``HfFileSystem``) plus ``pyarrow``: only the
Parquet footer and the needed row groups are fetched over HTTP range requests, and the
``Audio`` struct's bytes are decoded with ``soundfile``.  ``datasets`` is not required.

The manifest has exactly the three fields the importer needs::

    {"audio": "wavs/<digest>.wav", "text": "...", "speaker": "kss"}

Every audio path in the manifest is relative to the output folder and every path read from
a local transcript is checked to stay inside the source directory.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
from pathlib import Path

TARGET_SR = 24000
KSS_TRANSCRIPT = "transcript.v.1.4.txt"
KSS_HF_ID = "Bingsu/KSS_Dataset"
ZEROTH_HF_ID = "kresnik/zeroth_korean"
LICENSES = {
    "kss": "CC-BY-NC-SA-4.0 (Bingsu/KSS_Dataset; non-commercial)",
    "zeroth": "CC-BY-4.0 (kresnik/zeroth_korean)",
    "custom-hf": "check the dataset card and pass its license to your identity",
}


def resolve_inside(root: Path, relative: str | Path) -> Path:
    """Resolve ``relative`` under ``root``, rejecting absolute paths, ``..`` and escaping symlinks."""
    text = str(relative)
    if not text or "\x00" in text:
        raise ValueError(f"invalid empty or NUL path: {text!r}")
    candidate_rel = Path(text)
    if candidate_rel.is_absolute():
        raise ValueError(f"absolute path is not allowed inside {root}: {text!r}")
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / candidate_rel).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"path escapes {root}: {text!r}")
    return candidate


def wav_relative_path(source_id: str) -> str:
    """Deterministic, separator-free output name under ``wavs/`` for any source id."""
    digest = hashlib.sha1(str(source_id).encode("utf-8")).hexdigest()[:20]
    return f"wavs/{digest}.wav"


def to_mono_float32(array) -> object:
    """A mono float32 array from decoded samples (1-D or channel-first/channel-last 2-D)."""
    import numpy as np

    samples = np.asarray(array)
    if samples.ndim == 0:
        raise ValueError("audio array has no samples")
    if np.issubdtype(samples.dtype, np.integer):
        info = np.iinfo(samples.dtype)
        samples = samples.astype(np.float32) / float(max(abs(info.min), info.max))
    else:
        samples = samples.astype(np.float32)
    if samples.ndim == 1:
        wave = samples
    elif samples.ndim == 2:
        if samples.shape[0] <= 8 and samples.shape[0] < samples.shape[1]:
            wave = samples.mean(axis=0)
        else:
            wave = samples.mean(axis=1)
    else:
        raise ValueError(f"audio must be mono or stereo, got shape {samples.shape}")
    if not np.isfinite(wave).all():
        raise ValueError("audio contains non-finite samples")
    if not wave.size:
        raise ValueError("audio is empty")
    return wave.astype(np.float32)


def resample_mono(wave, source_rate: int, target_rate: int):
    """Resample a mono float32 waveform with a rational polyphase filter."""
    import numpy as np

    if source_rate <= 0 or target_rate <= 0:
        raise ValueError(f"sample rates must be positive: {source_rate} -> {target_rate}")
    wave = np.asarray(wave, dtype=np.float32)
    if int(source_rate) == int(target_rate):
        return wave.copy()
    from scipy.signal import resample_poly

    divisor = math.gcd(int(source_rate), int(target_rate))
    up, down = int(target_rate) // divisor, int(source_rate) // divisor
    resampled = resample_poly(wave.astype(np.float64), up, down)
    return np.asarray(resampled, dtype=np.float32)


def decode_audio_value(value, base_dir: Path | None = None):
    """Return ``(mono_float32_wave, sample_rate)`` for HF Audio dicts, bytes or file paths."""
    import soundfile as sf

    if isinstance(value, dict):
        if value.get("array") is not None:
            rate = value.get("sampling_rate")
            if not rate or int(rate) <= 0:
                raise ValueError("audio dict has no positive sampling_rate")
            return to_mono_float32(value["array"]), int(rate)
        if value.get("bytes") is not None:
            wave, rate = sf.read(io.BytesIO(value["bytes"]), dtype="float32", always_2d=True)
            return to_mono_float32(wave), int(rate)
        if value.get("path"):
            value = value["path"]
        else:
            raise ValueError("audio dict has neither array, bytes nor path")
    if isinstance(value, (bytes, bytearray)):
        wave, rate = sf.read(io.BytesIO(value), dtype="float32", always_2d=True)
        return to_mono_float32(wave), int(rate)
    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_absolute():
            if base_dir is None:
                raise ValueError(f"relative audio path without a base directory: {value!r}")
            path = resolve_inside(base_dir, path)
        if not path.is_file():
            raise FileNotFoundError(f"audio file not found: {path}")
        wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return to_mono_float32(wave), int(rate)
    raise TypeError(f"unsupported audio value: {type(value).__name__}")


def write_wav(path: Path, wave, sample_rate: int = TARGET_SR) -> None:
    """Write 16-bit PCM mono WAV atomically, scaling down only if resampling overshot full scale."""
    import numpy as np
    import soundfile as sf

    path = Path(path)
    wave = np.asarray(wave, dtype=np.float32)
    if not wave.size:
        raise ValueError(f"refusing to write an empty WAV: {path}")
    if not np.isfinite(wave).all():
        raise ValueError(f"refusing to write non-finite audio: {path}")
    peak = float(np.abs(wave).max())
    if peak > 1.0:
        wave = wave * (0.999 / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        sf.write(str(temporary), wave, int(sample_rate), subtype="PCM_16", format="WAV")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_kss_transcript(transcript: Path, audio_root: Path | None = None, speaker: str = "kss",
                         limit: int | None = None) -> list[dict]:
    """Parse and validate a KSS ``transcript.v.1.4.txt`` without touching the output folder."""
    transcript = Path(transcript)
    if not transcript.is_file():
        raise FileNotFoundError(f"KSS transcript not found: {transcript}")
    root = Path(audio_root) if audio_root is not None else transcript.parent
    rows: list[dict] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(transcript.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        fields = raw.split("|")
        if len(fields) < 2:
            raise ValueError(f"{transcript}:{line_number}: expected at least 2 '|'-separated fields")
        relative = fields[0].strip()
        original = fields[1].strip()
        expanded = fields[2].strip() if len(fields) > 2 else ""
        text = expanded or original
        if not relative:
            raise ValueError(f"{transcript}:{line_number}: empty audio path")
        if not text:
            raise ValueError(f"{transcript}:{line_number}: empty transcript")
        try:
            audio = resolve_inside(root, relative)
        except ValueError as error:
            raise ValueError(f"{transcript}:{line_number}: {error}") from error
        if not audio.is_file():
            # KSS ships audio under wavs/ while the transcript names paths like 1/1_0001.wav.
            try:
                alternative = resolve_inside(root, f"wavs/{relative}")
            except ValueError as error:
                raise ValueError(f"{transcript}:{line_number}: {error}") from error
            if alternative.is_file():
                audio = alternative
            else:
                raise FileNotFoundError(f"{transcript}:{line_number}: audio file not found: {relative}")
        stem = Path(relative).with_suffix("").as_posix().replace("/", "_")
        source_id = f"kss_{stem}"
        if source_id in seen:
            raise ValueError(f"{transcript}:{line_number}: duplicate audio path: {relative}")
        seen.add(source_id)
        rows.append({"id": source_id, "text": text, "speaker": speaker, "audio": audio})
        if limit is not None and len(rows) >= limit:
            break
    if not rows:
        raise ValueError(f"{transcript}: no usable utterances")
    return rows


def find_kss_transcript(local_dir: Path | None, transcript: Path | None = None,
                        transcript_name: str = KSS_TRANSCRIPT) -> tuple[Path, Path]:
    """Return ``(transcript_path, audio_root)`` for a local KSS directory."""
    if local_dir is not None:
        root = Path(local_dir).expanduser()
        path = Path(transcript).expanduser() if transcript is not None else root / transcript_name
        return path, root
    if transcript is not None:
        path = Path(transcript).expanduser()
        return path, path.parent
    raise ValueError(f"give --local-dir with {transcript_name} or --transcript for a local KSS dataset")


def _first_text(row: dict, columns: tuple[str, ...], row_number: int) -> str:
    for column in columns:
        if column in row and row[column] is not None:
            value = str(row[column]).strip()
            if value:
                return value
    raise ValueError(f"row {row_number}: none of the text columns {columns} is non-empty")


def hf_items(rows, *, dataset_name: str, text_columns: tuple[str, ...], audio_column: str,
             speaker_column: str | None = None, speaker_prefix: str = "", speaker_override: str | None = None,
             source_speaker: str | None = None, audio_base: Path | None = None, limit: int | None = None):
    """Yield normalized items from Hugging Face-shaped row dicts (no network, unit-testable)."""
    selected = 0
    for row_number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise TypeError(f"row {row_number}: expected a mapping, got {type(row).__name__}")
        if speaker_column is not None:
            raw_speaker = row.get(speaker_column)
            if raw_speaker is None or str(raw_speaker).strip() == "":
                if speaker_override is None:
                    raise ValueError(f"row {row_number}: missing speaker column {speaker_column!r}")
                speaker = speaker_override
            else:
                raw_speaker = str(raw_speaker).strip()
                if source_speaker is not None and raw_speaker != str(source_speaker):
                    continue
                speaker = f"{speaker_prefix}{raw_speaker}" if speaker_prefix else raw_speaker
                if speaker_override is not None:
                    speaker = speaker_override
        else:
            speaker = speaker_override or "default"
        if audio_column not in row or row[audio_column] is None:
            raise ValueError(f"row {row_number}: missing audio column {audio_column!r}")
        text = _first_text(row, text_columns, row_number)
        source_id = row.get("id")
        source_id = str(source_id).strip() if source_id is not None and str(source_id).strip() else f"{dataset_name}_{row_number:06d}"
        yield {"id": source_id, "text": text, "speaker": speaker, "audio": row[audio_column], "audio_base": audio_base}
        selected += 1
        if limit is not None and selected >= limit:
            break


def select_parquet_files(files: list[str], split: str, config_name: str | None = None) -> list[str]:
    """Pick a dataset's Parquet files for ``split`` (and optional ``config_name`` folder)."""
    parquet = [str(name).lstrip("/") for name in files if str(name).endswith(".parquet")]
    if config_name:
        matching = [name for name in parquet if config_name in Path(name).parts]
        if not matching:
            raise ValueError(f"no Parquet files under config {config_name!r}; found: {', '.join(parquet[:10])}")
        parquet = matching
    candidates = []
    for name in parquet:
        leaf = Path(name).name
        if leaf.startswith(f"{split}-") or leaf.startswith(f"{split}_") or leaf == f"{split}.parquet":
            candidates.append(name)
    if not candidates and len(parquet) == 1 and split in ("train", "default"):
        candidates = parquet
    if not candidates:
        raise ValueError(f"no Parquet files for split {split!r}; available: {', '.join(parquet[:10])}")
    return sorted(candidates)


def iter_hf_dataset(hf_id: str, split: str, config_name: str | None, audio_column: str):
    """Yield row dicts from a Hugging Face dataset's Parquet files using HTTP range reads."""
    try:
        from huggingface_hub import HfApi, HfFileSystem
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            "Hugging Face downloads need huggingface_hub and pyarrow: "
            "uv pip install 'huggingface-hub>=0.34,<2' 'pyarrow>=14'"
        ) from error
    try:
        files = HfApi().list_repo_files(hf_id, repo_type="dataset")
    except Exception as error:
        raise RuntimeError(f"cannot list Parquet files of {hf_id}: {error}") from error
    selected = select_parquet_files(files, split, config_name)
    filesystem = HfFileSystem()
    for relative in selected:
        remote = f"datasets/{hf_id}/{relative}"
        try:
            with filesystem.open(remote, "rb") as stream:
                parquet = pq.ParquetFile(stream)
                columns = set(parquet.schema_arrow.names)
                if audio_column not in columns:
                    raise ValueError(f"{hf_id}/{relative}: no audio column {audio_column!r}; columns: {sorted(columns)}")
                for batch in parquet.iter_batches(batch_size=64):
                    yield from batch.to_pylist()
        except (ValueError, RuntimeError):
            raise
        except Exception as error:
            raise RuntimeError(f"failed reading {hf_id}/{relative}: {error}") from error


def convert_items(items, output: Path, *, target_sr: int = TARGET_SR, force: bool = False,
                  log=print, dataset_name: str = "dataset") -> dict:
    """Convert normalized items to 24 kHz mono WAVs and write ``manifest.jsonl`` atomically."""
    output = Path(output)
    manifest_path = output / "manifest.jsonl"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} already exists; pass --force to overwrite")
    output.mkdir(parents=True, exist_ok=True)
    (output / "wavs").mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen: set[str] = set()
    speakers: set[str] = set()
    for number, item in enumerate(items, 1):
        source_id = str(item.get("id") or f"{dataset_name}_{number:06d}")
        if source_id in seen:
            raise ValueError(f"duplicate id: {source_id!r}")
        seen.add(source_id)
        text = str(item.get("text") or "").strip()
        if not text:
            raise ValueError(f"{source_id}: empty text")
        speaker = str(item.get("speaker") or "").strip()
        if not speaker:
            raise ValueError(f"{source_id}: empty speaker")
        wave, source_rate = decode_audio_value(item["audio"], item.get("audio_base"))
        resampled = resample_mono(wave, source_rate, target_sr)
        relative = wav_relative_path(source_id)
        write_wav(output / relative, resampled, target_sr)
        rows.append({"audio": relative, "text": text, "speaker": speaker})
        speakers.add(speaker)
        if number % 500 == 0:
            log(f"converted {number} clips")
    if not rows:
        raise ValueError("the dataset has no usable rows")
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, manifest_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"dataset": dataset_name, "rows": len(rows), "speakers": sorted(speakers),
            "manifest": str(manifest_path), "output": str(output), "target_sr": target_sr}


def convert_kss(local_dir: Path | None, output: Path, *, transcript: Path | None = None,
                transcript_name: str = KSS_TRANSCRIPT, speaker: str = "kss", limit: int | None = None,
                target_sr: int = TARGET_SR, force: bool = False, log=print) -> dict:
    """Validate a local KSS directory and convert it to 24 kHz mono WAVs plus ``manifest.jsonl``."""
    transcript_path, audio_root = find_kss_transcript(local_dir, transcript, transcript_name)
    rows = parse_kss_transcript(transcript_path, audio_root, speaker=speaker, limit=limit)
    return convert_items(({"id": r["id"], "text": r["text"], "speaker": r["speaker"], "audio": r["audio"]} for r in rows),
                         output, target_sr=target_sr, force=force, log=log, dataset_name="kss")


def convert_hf_rows(rows, output: Path, *, dataset_name: str, text_columns: tuple[str, ...] = ("text",),
                    audio_column: str = "audio", speaker_column: str | None = None, speaker_prefix: str = "",
                    speaker_override: str | None = None, source_speaker: str | None = None,
                    audio_base: Path | None = None, limit: int | None = None, target_sr: int = TARGET_SR,
                    force: bool = False, log=print) -> dict:
    """Convert an iterable of Hugging Face-shaped row dicts; used by the CLI and synthetic unit tests."""
    items = hf_items(rows, dataset_name=dataset_name, text_columns=text_columns, audio_column=audio_column,
                     speaker_column=speaker_column, speaker_prefix=speaker_prefix, speaker_override=speaker_override,
                     source_speaker=source_speaker, audio_base=audio_base, limit=limit)
    return convert_items(items, output, target_sr=target_sr, force=force, log=log, dataset_name=dataset_name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="download_korean_dataset.py",
        description="Download or validate a Korean speech dataset as 24 kHz mono WAVs + manifest.jsonl.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Supported sources", 1)[1] if "Supported sources" in __doc__ else None,
    )
    parser.add_argument("--dataset", choices=("kss", "zeroth", "custom-hf"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="output folder (wavs/ and manifest.jsonl)")
    parser.add_argument("--limit", type=int, help="maximum number of clips to convert (positive integer)")
    parser.add_argument("--dry-run", action="store_true", help="validate/plan without writing files or using the network")
    parser.add_argument("--force", action="store_true", help="overwrite an existing manifest.jsonl")
    parser.add_argument("--target-sr", type=int, default=TARGET_SR, help="output sample rate (default: 24000)")
    parser.add_argument("--speaker", help="speaker name for single-speaker datasets (KSS default: kss)")
    parser.add_argument("--source-speaker", help="for zeroth, keep only this source speaker_id")
    parser.add_argument("--local-dir", type=Path, help="local KSS directory containing transcript.v.1.4.txt")
    parser.add_argument("--transcript", type=Path, help="explicit KSS transcript path")
    parser.add_argument("--transcript-name", default=KSS_TRANSCRIPT, help=f"KSS transcript file name (default: {KSS_TRANSCRIPT})")
    parser.add_argument("--hf-id", help="Hugging Face dataset id (defaults: Bingsu/KSS_Dataset or kresnik/zeroth_korean)")
    parser.add_argument("--split", help="Hugging Face split (default: train)")
    parser.add_argument("--config-name", help="Hugging Face dataset configuration name")
    parser.add_argument("--text-column", help="text column for custom-hf, or override for kss/zeroth")
    parser.add_argument("--audio-column", default="audio", help="audio column name (default: audio)")
    parser.add_argument("--speaker-column", help="speaker column name (default: speaker for custom-hf, speaker_id for zeroth)")
    return parser


def _dry_run_summary(dataset: str, source: str, output: Path, rows: int | None, limit: int | None,
                     target_sr: int, hf_id: str | None = None, transcript: Path | None = None, split: str | None = None) -> None:
    value = {"dry_run": True, "dataset": dataset, "source": source, "output": str(output),
             "rows": rows, "limit": limit, "target_sr": target_sr, "license": LICENSES[dataset]}
    if hf_id is not None:
        value["hf_id"] = hf_id
    if split is not None:
        value["split"] = split
    if transcript is not None:
        value["transcript"] = str(transcript)
    print(json.dumps(value, ensure_ascii=False))


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive integer")
    if args.target_sr <= 0:
        parser.error("--target-sr must be positive")
    output = args.output.expanduser()
    try:
        if args.dataset == "kss":
            if args.local_dir is not None or args.transcript is not None:
                if args.hf_id is not None or args.split is not None or args.config_name is not None:
                    parser.error("--local-dir/--transcript cannot be combined with --hf-id/--split/--config-name")
                transcript_path, audio_root = find_kss_transcript(args.local_dir, args.transcript, args.transcript_name)
                rows = parse_kss_transcript(transcript_path, audio_root, speaker=args.speaker or "kss", limit=args.limit)
                if args.dry_run:
                    _dry_run_summary("kss", "local", output, len(rows), args.limit, args.target_sr, transcript=transcript_path)
                    return 0
                summary = convert_kss(args.local_dir, output, transcript=args.transcript, transcript_name=args.transcript_name,
                                      speaker=args.speaker or "kss", limit=args.limit, target_sr=args.target_sr,
                                      force=args.force, log=lambda message: print(message, flush=True))
            else:
                hf_id = args.hf_id or KSS_HF_ID
                split = args.split or "train"
                text_columns = (args.text_column,) if args.text_column else ("expanded_script", "original_script")
                if args.dry_run:
                    _dry_run_summary("kss", "hf", output, None, args.limit, args.target_sr, hf_id=hf_id, split=split)
                    return 0
                dataset = iter_hf_dataset(hf_id, split, args.config_name, args.audio_column)
                summary = convert_hf_rows(dataset, output, dataset_name="kss", text_columns=text_columns,
                                          audio_column=args.audio_column, speaker_override=args.speaker or "kss",
                                          limit=args.limit, target_sr=args.target_sr, force=args.force,
                                          log=lambda message: print(message, flush=True))
                summary["hf_id"] = hf_id
                summary["split"] = split
        elif args.dataset == "zeroth":
            if args.local_dir is not None or args.transcript is not None:
                parser.error("--local-dir/--transcript are for --dataset kss only")
            if args.speaker is not None:
                parser.error("--speaker is for single-speaker datasets; use --source-speaker to filter zeroth")
            hf_id = args.hf_id or ZEROTH_HF_ID
            split = args.split or "train"
            speaker_column = args.speaker_column or "speaker_id"
            text_columns = (args.text_column or "text",)
            if args.dry_run:
                _dry_run_summary("zeroth", "hf", output, None, args.limit, args.target_sr, hf_id=hf_id, split=split)
                return 0
            dataset = iter_hf_dataset(hf_id, split, args.config_name, args.audio_column)
            summary = convert_hf_rows(dataset, output, dataset_name="zeroth", text_columns=text_columns,
                                      audio_column=args.audio_column, speaker_column=speaker_column,
                                      speaker_prefix="zeroth-", source_speaker=args.source_speaker,
                                      limit=args.limit, target_sr=args.target_sr, force=args.force,
                                      log=lambda message: print(message, flush=True))
            summary["hf_id"] = hf_id
            summary["split"] = split
        else:  # custom-hf
            if not args.hf_id:
                parser.error("--dataset custom-hf needs --hf-id owner/dataset")
            if args.local_dir is not None or args.transcript is not None:
                parser.error("--local-dir/--transcript are for --dataset kss only")
            if args.source_speaker is not None:
                parser.error("--source-speaker is for --dataset zeroth only")
            hf_id = args.hf_id
            split = args.split or "train"
            speaker_column = args.speaker_column or "speaker"
            text_columns = (args.text_column or "text",)
            if args.dry_run:
                _dry_run_summary("custom-hf", "hf", output, None, args.limit, args.target_sr, hf_id=hf_id, split=split)
                return 0
            dataset = iter_hf_dataset(hf_id, split, args.config_name, args.audio_column)
            summary = convert_hf_rows(dataset, output, dataset_name=hf_id.replace("/", "_"), text_columns=text_columns,
                                      audio_column=args.audio_column, speaker_column=speaker_column,
                                      speaker_override=args.speaker, limit=args.limit, target_sr=args.target_sr,
                                      force=args.force, log=lambda message: print(message, flush=True))
            summary["hf_id"] = hf_id
            summary["split"] = split
        summary.setdefault("license", LICENSES[args.dataset])
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f"download_korean_dataset: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
