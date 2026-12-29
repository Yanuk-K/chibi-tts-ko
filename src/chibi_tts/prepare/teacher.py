"""Pluggable Korean TTS teacher: synthesize corpus sentences, optionally from a reference recording, and verify clips.

Built-in teachers:
- ``custom`` (and presets ``qwen3-tts``, ``cosyvoice``, ``f5-tts``): run a local command template parsed once with
  ``shlex.split`` and executed without a shell. Placeholders ``{text}``, ``{output}``, ``{voice}``, ``{reference}``,
  ``{references}``, ``{voice_id}`` and ``{seed}`` are substituted in a single pass per argv token; the same values are
  in ``CHIBI_TTS_*`` environment variables. The command writes a WAV file to ``{output}``.
- ``http``: POST JSON to a local teacher server and receive WAV bytes (or base64 audio / a local path).
- ``edge``: Microsoft Edge TTS, a non-cloning Korean multi-voice baseline (needs the optional ``edge-tts`` package).

Clips are checked with the Korean CTC aligner: the expected Jamo tokens are aligned to the clip and the alignment's
confidence gate rejects clips that do not match the text. ``--skip-asr-check`` is for verified studio corpora.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile
import urllib.request

import numpy as np

from ..audio import resample
from ..text import PHONE_SET, reading, layer1

TEACHERS = ("custom", "http", "edge", "qwen3-tts", "cosyvoice", "f5-tts")
PEAK = 0.95
MAX_PER = 0.15
MAX_MISSING = 1
EDGE_VOICES = {
    "sunhi": "ko-KR-SunHiNeural", "injoon": "ko-KR-InJoonNeural",
    "female": "ko-KR-SunHiNeural", "male": "ko-KR-InJoonNeural",
    "a": "ko-KR-SunHiNeural", "b": "ko-KR-InJoonNeural",
}


class Teacher:
    """The interface every teacher implements. A voice file is a JSON descriptor written by ``make_voice``."""

    name = "teacher"

    def make_voice(self, references, folder, voice_id=None):
        raise NotImplementedError

    def speak_one(self, text, voice_file, output, seed=0, voice_id=None):
        raise NotImplementedError

    def describe(self, voice_file):
        return self.name

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _write_descriptor(folder, data):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "voice.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def _read_descriptor(path):
    path = Path(path)
    if path.suffix == ".json" and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"references": [str(path.resolve())]} if path.exists() else {"references": []}


_PLACEHOLDER_RE = re.compile(r"\{(text|output|voice|seed|reference|references|voice_id)\}")


class CustomCommandTeacher(Teacher):
    """A command-line Korean TTS model (CosyVoice, Qwen3-TTS, F5-TTS, Fish Speech, ...)."""

    def __init__(self, cmd, name="custom"):
        if not cmd:
            raise ValueError("--teacher custom needs --teacher-cmd "
                             "(for example: --teacher-cmd 'my-tts --text {text} --reference {reference} --output {output}')")
        self.cmd = str(cmd)
        try:
            self.argv_template = tuple(shlex.split(self.cmd))
        except ValueError as error:
            raise ValueError(f"invalid --teacher-cmd template: {error}") from error
        if not self.argv_template:
            raise ValueError("--teacher-cmd needs a command")
        self.name = f"{name}:command"

    def make_voice(self, references, folder, voice_id=None):
        existing = Path(folder) / "voice.json"
        if existing.exists() and not references:
            return existing
        refs = [str(Path(r).resolve()) for r in references]
        return _write_descriptor(folder, {"engine": "command", "command": self.cmd, "voice_id": voice_id, "references": refs})

    def describe(self, voice_file):
        return self.name

    def _argv(self, values, references):
        """One argv list: substitute each template token once, never re-parsing values as shell or placeholders."""
        argv = []
        for token in self.argv_template:
            if token == "{reference}":
                if references:
                    argv.append(references[0])
                elif argv and argv[-1].startswith("-"):
                    argv.pop()
                continue
            if token == "{references}":
                if references:
                    argv.extend(references)
                elif argv and argv[-1].startswith("-"):
                    argv.pop()
                continue
            if not references and token.startswith("-") and "=" in token and ("{reference}" in token or "{references}" in token):
                continue

            def substitute(match):
                key = match.group(1)
                if key == "reference":
                    return references[0] if references else ""
                if key == "references":
                    return " ".join(references)
                return values[key]

            argv.append(_PLACEHOLDER_RE.sub(substitute, token))
        if not argv:
            raise ValueError("teacher command template produced no executable")
        return argv

    def speak_one(self, text, voice_file, output, seed=0, voice_id=None):
        descriptor = _read_descriptor(voice_file)
        references = [str(reference) for reference in descriptor.get("references", [])]
        values = {
            "text": text, "output": str(Path(output).resolve()), "voice": str(Path(voice_file).resolve()),
            "voice_id": voice_id or descriptor.get("voice_id", ""), "seed": str(seed),
            "reference": references[0] if references else "", "references": " ".join(references),
        }
        argv = self._argv(values, references)
        env = {**os.environ, "CHIBI_TTS_LANGUAGE": "ko", "CHIBI_TTS_TEXT": text, "CHIBI_TTS_OUTPUT": values["output"],
               "CHIBI_TTS_VOICE": values["voice"], "CHIBI_TTS_VOICE_ID": values["voice_id"], "CHIBI_TTS_SEED": values["seed"],
               "CHIBI_TTS_REFERENCE": values["reference"], "CHIBI_TTS_REFERENCES": os.pathsep.join(references)}
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(argv, shell=False, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"teacher command failed ({result.returncode}): {result.stderr.strip()[-1000:]}")
        if not Path(output).exists() or Path(output).stat().st_size == 0:
            raise RuntimeError(f"teacher command wrote no audio to {output}")
        return Path(output)


class HttpTeacher(Teacher):
    """POST JSON to a local Korean TTS server."""

    def __init__(self, url, name="http", timeout=120):
        if not url:
            raise ValueError("--teacher http needs --teacher-url")
        self.url = str(url)
        self.timeout = float(timeout)
        self.name = f"http:{self.url}"

    def make_voice(self, references, folder, voice_id=None):
        existing = Path(folder) / "voice.json"
        if existing.exists() and not references:
            return existing
        return _write_descriptor(folder, {"engine": "http", "url": self.url, "voice_id": voice_id,
                                          "references": [str(Path(r).resolve()) for r in references]})

    def speak_one(self, text, voice_file, output, seed=0, voice_id=None):
        import base64
        descriptor = _read_descriptor(voice_file)
        references = descriptor.get("references", [])
        payload = json.dumps({"text": text, "language": "ko", "seed": seed, "voice": voice_id or descriptor.get("voice_id"),
                              "voice_file": str(Path(voice_file).resolve()), "reference": references[0] if references else None}).encode()
        request = urllib.request.Request(self.url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            body = response.read()
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        if content_type.startswith("audio/") or body[:4] == b"RIFF":
            Path(output).write_bytes(body)
        else:
            message = json.loads(body.decode("utf-8"))
            if message.get("path"):
                shutil.copyfile(message["path"], output)
            elif message.get("audio_base64"):
                Path(output).write_bytes(base64.b64decode(message["audio_base64"]))
            elif message.get("audio"):
                Path(output).write_bytes(base64.b64decode(message["audio"]))
            else:
                raise RuntimeError("teacher server returned neither audio nor a path")
        return Path(output)


class EdgeTeacher(Teacher):
    """Edge TTS Korean voices; a non-cloning baseline for multi-voice corpora."""

    def __init__(self, voice=None, rate="+0%", pitch="+0Hz", name="edge"):
        self.voice = voice
        self.rate, self.pitch = rate, pitch
        self.name = name

    def _choose_voice(self, references, voice_id):
        if self.voice:
            return self.voice
        for reference in references:
            path = Path(reference)
            if path.suffix == ".json" and path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("voice") or data.get("edge_voice"):
                    return data.get("voice") or data.get("edge_voice")
        if voice_id:
            lowered = str(voice_id).lower()
            if lowered.startswith("ko-kr-"):
                return voice_id
            if lowered in EDGE_VOICES:
                return EDGE_VOICES[lowered]
            if any(token in lowered for token in ("male", "injoon", "junho", "b")):
                if "female" not in lowered and "sunhi" not in lowered:
                    return EDGE_VOICES["male"]
            if any(token in lowered for token in ("sunhi", "female", "a")):
                return EDGE_VOICES["female"]
        return EDGE_VOICES["sunhi"]

    def make_voice(self, references, folder, voice_id=None):
        existing = Path(folder) / "voice.json"
        if existing.exists() and not references:
            return existing
        chosen = self._choose_voice(references, voice_id)
        return _write_descriptor(folder, {"engine": "edge", "voice": chosen, "voice_id": voice_id,
                                          "references": [str(Path(r).resolve()) for r in references]})

    def describe(self, voice_file):
        descriptor = _read_descriptor(voice_file)
        return f"edge:{descriptor.get('voice', EDGE_VOICES['sunhi'])}"

    def speak_one(self, text, voice_file, output, seed=0, voice_id=None):
        try:
            import edge_tts
        except ImportError as error:
            raise RuntimeError("--teacher edge needs the optional edge-tts package: uv pip install edge-tts") from error
        import asyncio
        descriptor = _read_descriptor(voice_file)
        voice = descriptor.get("voice", self._choose_voice([], voice_id))
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as directory:
            mp3 = Path(directory) / "speech.mp3"
            wav = Path(directory) / "speech.wav"
            asyncio.run(edge_tts.Communicate(text, voice, rate=self.rate, pitch=self.pitch).save(str(mp3)))
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise RuntimeError("converting edge-tts MP3 needs ffmpeg on PATH")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "24000", "-ac", "1", str(wav)], check=True)
            shutil.copyfile(wav, output)
        return output


def _preset_command(name):
    env = os.environ.get("CHIBI_TTS_" + name.upper().replace("-", "_") + "_CMD")
    if env:
        return env
    return None


def create_teacher(name="custom", *, cmd=None, url=None, edge_voice=None, edge_rate="+0%", edge_pitch="+0Hz"):
    """Build a teacher by name. Supports the built-ins and ``module:factory`` (or ``package.Class``) plugins."""
    name = str(name or "custom")
    if ":" in name and not name.startswith("http"):
        import importlib
        module_name, attribute = name.split(":", 1)
        factory = getattr(importlib.import_module(module_name), attribute)
        return factory(cmd=cmd, url=url, edge_voice=edge_voice)
    lowered = name.lower()
    if lowered in ("custom", "qwen3-tts", "cosyvoice", "f5-tts"):
        template = cmd or _preset_command(lowered)
        if not template:
            env_name = "CHIBI_TTS_" + lowered.upper().replace("-", "_") + "_CMD"
            raise ValueError(
                f"--teacher {lowered} needs a command: pass --teacher-cmd '<your command using {{text}} {{reference}} {{output}}>' "
                f"or set {env_name}. Examples:\n"
                "  CosyVoice: --teacher custom --teacher-cmd 'cosyvoice-tts --text {text} --ref {reference} --out {output}'\n"
                "  Qwen3-TTS: --teacher custom --teacher-cmd 'python qwen3_tts_cli.py --text {text} --ref {reference} --out {output}'\n"
                "  F5-TTS:    --teacher custom --teacher-cmd 'f5-tts_infer-cli --gen_file {text} --ref_audio {reference} --output {output}'")
        return CustomCommandTeacher(template, name=lowered)
    if lowered == "http":
        return HttpTeacher(url)
    if lowered == "edge":
        return EdgeTeacher(voice=edge_voice, rate=edge_rate, pitch=edge_pitch)
    raise ValueError(f"--teacher must be one of {', '.join(TEACHERS)} or module:factory, not {name!r}")


def make_voice(references, output, teacher="custom", cmd=None, url=None, edge_voice=None, voice_id=None):
    """The teacher's voice descriptor from one or more recordings of the voice."""
    backend = teacher if isinstance(teacher, Teacher) else create_teacher(teacher, cmd=cmd, url=url, edge_voice=edge_voice)
    return backend.make_voice(references, Path(output).parent if Path(output).suffix != "" else Path(output), voice_id=voice_id)


def to_24k(samples, rate):
    import numpy as np
    audio = resample(np.asarray(samples, dtype=np.float32), int(rate), 24000)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    return audio * (PEAK / peak) if peak > 0 else audio


def _read_wave(path):
    import soundfile as sf
    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if wave.shape[1] > 1:
        wave = wave.mean(axis=1)
    else:
        wave = wave[:, 0]
    return wave, int(rate)


def _contained_clip_path(directory, filename, label):
    """Resolve ``directory / filename`` and refuse anything that leaves ``directory``."""
    base = Path(directory).resolve()
    path = (base / filename).resolve()
    if path.parent != base:
        raise ValueError(f"{label} escapes its output directory {base}: {path}")
    return path


def _clip_digest(job_id, voice_id):
    return hashlib.sha256(f"{job_id}\0{voice_id}".encode("utf-8")).hexdigest()[:24]


def speak(jobs, voice_files, folder, teacher, log=print):
    """Speak ``jobs`` into ``folder``: wav24/, manifest.jsonl, one row per clip. Clips already in the manifest are kept."""
    import soundfile as sf
    folder = Path(folder)
    wav_dir = folder / "wav24"
    raw_dir = folder / "raw"
    wav_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.jsonl"
    done = {json.loads(line)["id"] for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()} if manifest.exists() else set()
    jobs = [job for job in jobs if job["id"] not in done]
    if not jobs:
        return manifest
    with manifest.open("a", encoding="utf-8") as stream:
        for number, job in enumerate(jobs, 1):
            voice_file = Path(voice_files[job["voice_id"]])
            digest = _clip_digest(job["id"], job["voice_id"])
            raw_output = _contained_clip_path(raw_dir, f"{digest}.raw.wav", "teacher raw output")
            audio_output = _contained_clip_path(wav_dir, f"{digest}.wav", "teacher audio output")
            teacher.speak_one(job["text"], voice_file, raw_output, seed=job.get("seed", 0), voice_id=job["voice_id"])
            wave, rate = _read_wave(raw_output)
            audio = to_24k(wave, rate)
            sf.write(audio_output, audio, 24000, subtype="PCM_16")
            row = {**{k: v for k, v in job.items() if k != "voices"}, "audio": f"wav24/{audio_output.name}",
                   "teacher_model": teacher.describe(voice_file), "seconds": round(len(audio) / 24000, 3), "stop": "complete"}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            if number % 25 == 0 or number == len(jobs):
                log(f"teacher: {number}/{len(jobs)} clips")
    return manifest


def compare(truth, heard):
    """``(edits per phoneme of truth, the longest run of truth phonemes missing from heard)``."""
    n, m = len(truth), len(heard)
    cost = [[i + j if i == 0 or j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1, cost[i - 1][j - 1] + (truth[i - 1] != heard[j - 1]))
    i, j, run, longest = n, m, 0, 0
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (truth[i - 1] != heard[j - 1]):
            i, j, run = i - 1, j - 1, 0
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i, run = i - 1, run + 1
            longest = max(longest, run)
        else:
            j -= 1
    return cost[n][m] / max(n, 1), longest


def judge(reader, text, heard):
    per, missing = compare(reading(reader, text), heard)
    return {"per": round(per, 4), "missing": missing, "ok": per <= MAX_PER and missing <= MAX_MISSING}


def hear(recognizer, wave, sample_rate):
    """Greedy CTC label strings the recogniser hears in ``wave``."""
    log_probs = np.asarray(recognizer.log_probs(wave, sample_rate))
    labels = getattr(recognizer, "labels", ())
    blank = getattr(recognizer, "blank", 0)
    heard, previous = [], None
    for index in log_probs.argmax(-1).tolist():
        if index != previous and index != blank:
            heard.append(labels[index] if index < len(labels) else str(index))
        previous = index
    return heard


def check(manifest, output, recognizer, log=print, config=None):
    """Verify every clip of ``manifest`` by forced alignment; writes JSONL with ``ok`` and the confidence gate."""
    from ..config import Config
    from .align import AlignmentSettings, align_utterance, frame_energy_db, silence_mask
    from .annotate import gate
    manifest, output = Path(manifest), Path(output)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = {json.loads(line)["id"] for line in output.read_text(encoding="utf-8").splitlines() if line.strip()} if output.exists() else set()
    rows = [row for row in rows if row["id"] not in done]
    config = config or Config(voices=("_",))
    settings = AlignmentSettings()
    # Clip verification is more forgiving than training annotation: a teacher clip only fails when the alignment is
    # unreadable or clearly another reading.
    limits = {"max_weak_phone_fraction": 0.35, "max_weak_run": 3, "min_token_probability": 0.35, "max_phone_frames": 90,
              "min_vowel_voiced": 0.25, "min_phones_per_second": 3.0, "max_phones_per_second": 35.0}
    with output.open("a", encoding="utf-8") as stream:
        for number, row in enumerate(rows, 1):
            try:
                wave, rate = _read_wave(manifest.parent / row["audio"])
                if rate != config.sample_rate:
                    wave = resample(wave, rate, config.sample_rate)
                frames = max(1, -(-len(wave) // config.hop))
                padded = np_pad(wave, frames * config.hop)
                symbols = layer1(row["text"])[0]
                level = frame_energy_db(padded, config.hop, settings.energy_window)
                silent, _ = silence_mask(level, settings)
                voiced = (~silent).astype(np.float32)
                _, qc = align_utterance(recognizer, symbols, padded, voiced, config, settings)
                reasons = gate(qc, limits)
                result = {"id": row["id"], "text": row["text"], "ok": not reasons, "reasons": reasons, "qc": qc}
            except (ValueError, RuntimeError, OSError) as error:
                result = {"id": row["id"], "text": row["text"], "ok": False, "reasons": [f"alignment_error: {error}"]}
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if number % 100 == 0 or number == len(rows):
                stream.flush()
                log(f"check: {number}/{len(rows)} clips")
    return output


def np_pad(wave, length):
    if len(wave) >= length:
        return np.asarray(wave[:length], dtype=np.float32)
    return np.pad(np.asarray(wave, dtype=np.float32), (0, length - len(wave)))
