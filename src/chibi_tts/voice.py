"""Add a voice to a trained model from a recording of it.

    chibi-tts add-voice --voice me --reference me.wav --base base/ --work work/me \
        --teacher custom --teacher-cmd 'my-ko-tts --text {text} --reference {reference} --output {output}'

1. reference: the teacher's voice from the recording (10 to 30 seconds of one speaker, a voice you may
   use), and two sentences spoken with it into reference/preview-*.wav. ``--stop-after reference``
   stops here, to listen before the rest runs.
2. texts: ``--sentences`` training sentences of the Korean corpus and ``--held-out`` each for validation and
   test, in an order fixed by the voice's name.
3. teacher: the Korean teacher speaks them, every clip is checked by the CTC aligner, and failed clips are made again once.
4. data: the new clips with as many of the base's own clips, taken in turn from each of its voices, prepared and
   annotated together, so that the base's voices are not forgotten.
5. train: the base's training checkpoint fine-tuned for ``--steps`` with the voice added after its
   voices, starting from their mean. Ctrl-C stops it; the same command continues.
6. model: the phase noise of the new voice measured against its teacher (the base's voices keep
   theirs), written into the checkpoint model/.

The base is a folder with last.pt (a training state), model/ (its published checkpoint) and replay/ (clips of its
voices with manifest.jsonl). Every step keeps what it has written in ``--work``. Ctrl-C stops the run where it is (training first saves its state) with exit status 75; the same command continues it.
"""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import time

import torch

from . import config as checkpoint
from .prepare.dataset import SPLITS, Local, make_teacher_data, read_jsonl, split_manifests, write_jsonl
from .prepare.teacher import TEACHERS
from .text import layer1

STEPS = ("reference", "texts", "teacher", "data", "train", "model")
UNFINISHED = 75     # EX_TEMPFAIL: stopped before the end; the same command continues
PREVIEWS = ("안녕하세요. 오늘 날씨가 정말 좋네요.", "내일 오전 아홉 시에 회의가 있습니다.")
CORPUS = Path(__file__).resolve().parent / "corpus" / "texts.jsonl"


def ordered(rows, key):
    return sorted(rows, key=lambda r: hashlib.sha256(f"{key}:{r['text_id'] if 'text_id' in r else r['id']}".encode()).hexdigest())


def choose_texts(rows, voice, train, held_out):
    """``train`` sentences of the train split and ``held_out`` of each of validation and test, in an order
    fixed by ``voice`` (more sentences take the same ones and more), each in its own split."""
    wanted = {"train": train, "validation": held_out, "test": held_out}
    chosen = []
    for split, number in wanted.items():
        rows_of_split = [r for r in ordered(rows, voice) if r["split"] == split][:number]
        if len(rows_of_split) < number:
            raise ValueError(f"the corpus has only {len(rows_of_split)} {split} sentences")
        chosen += [{**r, "voices": [voice]} for r in rows_of_split]
    return chosen


def choose_replay(rows, counts):
    """Clips per split taken in turn from each voice, in a fixed order."""
    chosen = []
    for split, count in counts.items():
        by_voice = {}
        for row in ordered([r for r in rows if r["split"] == split], "chibi-tts-ko"):
            by_voice.setdefault(row["voice_id"], []).append(row)
        queues = [by_voice[v] for v in sorted(by_voice)]
        taken = 0
        while taken < count and any(queues):
            for queue in queues:
                if queue and taken < count:
                    chosen.append(queue.pop(0))
                    taken += 1
    return chosen


def validate_corpus(rows=None):
    """Validate the bundled Korean corpus; returns summary counts and raises ValueError on a bad row."""
    rows = read_jsonl(CORPUS) if rows is None else list(rows)
    if not rows:
        raise ValueError("the corpus is empty")
    required = ("text_id", "text", "split", "topic", "style", "origin", "source_license")
    seen_ids, seen_texts, counts, topics, styles = set(), set(), {split: 0 for split in SPLITS}, set(), set()
    for number, row in enumerate(rows, 1):
        missing = [key for key in required if not row.get(key)]
        if missing:
            raise ValueError(f"corpus row {number} misses {missing}")
        if row["text_id"] in seen_ids:
            raise ValueError(f"duplicate text_id {row['text_id']}")
        if row["text"] in seen_texts:
            raise ValueError(f"duplicate text {row['text']!r}")
        if row["split"] not in counts:
            raise ValueError(f"unknown split {row['split']!r}")
        if row["source_license"] != "CC0-1.0":
            raise ValueError(f"corpus row {row['text_id']} is not CC0-1.0")
        if not any("가" <= char <= "힣" for char in row["text"]):
            raise ValueError(f"corpus row {row['text_id']} has no Hangul")
        try:
            symbols, _ = layer1(row["text"])
        except ValueError as error:
            raise ValueError(f"corpus row {row['text_id']} does not read: {error}") from error
        if not any(symbol.startswith(("L_", "V_", "T_")) for symbol in symbols):
            raise ValueError(f"corpus row {row['text_id']} has no phones")
        seen_ids.add(row["text_id"])
        seen_texts.add(row["text"])
        counts[row["split"]] += 1
        topics.add(row["topic"])
        styles.add(row["style"])
    if counts["train"] < 220 or counts["validation"] < 16 or counts["test"] < 16:
        raise ValueError(f"corpus splits are too small for add-voice: {counts}")
    joined = "\n".join(seen_texts)
    for marker, name in (("?", "question"), ("!", "exclamation"), (",", "comma")):
        if marker not in joined:
            raise ValueError(f"the corpus has no {name}")
    if not any(char.isdigit() for char in joined):
        raise ValueError("the corpus has no numbers or dates")
    if len(topics) < 5 or len(styles) < 3:
        raise ValueError("the corpus lacks topic or register variety")
    return {"rows": len(rows), "splits": counts, "topics": len(topics), "styles": len(styles)}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts add-voice", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voice", required=True, help="the new voice's name (letters, digits, - and _)")
    parser.add_argument("--reference", type=Path, action="append", default=[], help="a recording of the voice; repeatable")
    parser.add_argument("--base", type=Path, required=True, help="the folder of the model to add the voice to")
    parser.add_argument("--work", type=Path, required=True, help="a folder for this voice's files")
    parser.add_argument("--sentences", type=int, default=220, help="training sentences for the new voice")
    parser.add_argument("--held-out", type=int, default=16, help="sentences for each of validation and test")
    parser.add_argument("--steps", type=int, default=1000, help="fine-tuning steps; a larger number later continues the run")
    parser.add_argument("--set", action="append", default=[], metavar="VOICE=RADIANS", help="a voice's phase noise by ear")
    parser.add_argument("--stop-after", choices=STEPS)
    parser.add_argument("--modal", action="store_true", help="run the steps on Modal instead of this computer")
    parser.add_argument("--teacher", choices=TEACHERS, default="custom",
                        help="custom|http|edge or a preset (qwen3-tts, cosyvoice, f5-tts) using --teacher-cmd")
    parser.add_argument("--teacher-cmd", help="command template with {text}, {reference}, {output}, {seed}")
    parser.add_argument("--teacher-url", help="HTTP teacher endpoint")
    parser.add_argument("--edge-voice", help="Edge TTS Korean voice name")
    parser.add_argument("--aligner", choices=("mms", "wav2vec2"), default="mms")
    parser.add_argument("--aligner-model", help="HuggingFace Korean wav2vec2 CTC model")
    parser.add_argument("--device", default="auto", help="auto|cuda|rocm|mps|cpu")
    parser.add_argument("--precision", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--compile", action="store_true", help="opt in to torch.compile")
    parser.add_argument("--asr-backend", default="none",
                        choices=("none", "faster-whisper", "qwen3-asr", "sensevoice", "command"))
    parser.add_argument("--asr-model")
    parser.add_argument("--asr-cmd")
    parser.add_argument("--skip-asr-check", action="store_true")
    args = parser.parse_args(argv)
    if not args.voice.replace("-", "").replace("_", "").isalnum() or not args.voice.isascii():
        parser.error("--voice may hold letters, digits, - and _ only")
    if args.modal:
        from .modal.app import add_voice_on_modal
        add_voice_on_modal(args)
    else:
        add_voice(args, Local(device=args.device, teacher=args.teacher, teacher_cmd=args.teacher_cmd,
                              teacher_url=args.teacher_url, edge_voice=args.edge_voice, aligner=args.aligner,
                              aligner_model=args.aligner_model, asr_backend=args.asr_backend, asr_model=args.asr_model,
                              asr_cmd=args.asr_cmd, skip_asr_check=args.skip_asr_check, precision=args.precision,
                              compile_model=args.compile))


def voice_identity(card, voice):
    """The checkpoint identity of the base ``card`` with ``voice`` added."""
    return {"name": f"{card['name']}+{voice}", "version": card["version"], "license": card["license"],
            "data": card["data"] + [{"name": f"the recording of {voice}", "source": "given to chibi-tts-ko add-voice",
                                     "use": f"the teacher's voice of {voice}"}]}


class Unfinished(Exception):
    """Training returned before its last step: stopped by Ctrl-C."""


def add_voice(args, backend):
    started = time.time()

    def log(message):
        print(f"[{time.time() - started:7.1f}s] {message}", flush=True)
    backend.log = log
    try:
        run_steps(args, backend, log)
    except (KeyboardInterrupt, Unfinished):
        log("stopped before the end; run the same command again to continue")
        raise SystemExit(UNFINISHED)


def run_steps(args, backend, log):
    from .train import model_from_state, read_state, save_checkpoint
    work, voice = args.work.expanduser(), args.voice

    def done(step):
        if args.stop_after == step:
            log(f"stopped after {step}; run the same command again to continue")
            raise SystemExit(0)

    base = read_state(args.base / "last.pt")
    published, card = checkpoint.read(args.base / "model")
    old = checkpoint.Config.from_dict(base["config"])
    if voice in old.voices:
        raise SystemExit(f"the base already has the voice {voice}")
    config = dataclasses.replace(old, voices=old.voices + (voice,), phase_noise=())
    identity = voice_identity(card, voice)

    # 1. The teacher's voice and the previews.
    reference = work / "reference"
    if not (reference / "preview-1.wav").exists():
        if not args.reference and not reference.exists():
            raise SystemExit("give --reference, a recording of the voice")
        voice_file = backend.make_voice(args.reference, reference)
        previews = [{"id": f"preview-{n}", "text": text, "voice_id": voice, "seed": 1, "split": "preview", "text_id": f"preview-{n}"}
                    for n, text in enumerate(PREVIEWS)]
        manifest = backend.speak(previews, {voice: voice_file}, reference / "previews")
        rows = {row["id"]: row for row in read_jsonl(manifest)}
        for preview in previews:
            identifier = preview["id"]
            if identifier not in rows:
                raise RuntimeError(f"teacher manifest {manifest} has no preview {identifier!r}")
            source = Path(manifest).parent / rows[identifier]["audio"]
            if not source.is_file():
                raise FileNotFoundError(f"teacher preview audio is missing: {source}")
            shutil.copy2(source, reference / f"{identifier}.wav")
        log(f"listen to {reference}/preview-*.wav before the rest runs")
    voice_file = backend.make_voice(args.reference, reference)
    done("reference")

    # 2. The sentences.
    texts = work / "texts.jsonl"
    if not texts.exists():
        write_jsonl(texts, choose_texts(read_jsonl(CORPUS), voice, args.sentences, args.held_out))
    done("texts")

    # 3. The teacher's speech, checked.
    accepted = make_teacher_data(read_jsonl(texts), {voice: voice_file}, work / "teacher", backend, log=log)
    new = [{**row, "audio": str(accepted.parent / row["audio"])} for row in read_jsonl(accepted)]
    done("teacher")

    # 4. The new clips with some of the base's, prepared and annotated.
    data = work / "data"
    if not (data / "annotations" / "summary.json").exists():
        trained = sum(row["split"] == "train" for row in new)
        held = 20 * len(old.voices)
        replay = choose_replay(read_jsonl(args.base / "replay" / "manifest.jsonl"),
                               {"train": trained, "validation": held, "test": held})
        replay = [{**row, "audio": str(args.base / "replay" / row["audio"])} for row in replay]
        split_manifests(new + replay, data)
        log(f"data: {trained} new training clips and {len(replay)} of the base's")
    annotations = backend.features(data, config.voices)
    summary = json.loads((annotations / "summary.json").read_text())["splits"]
    log("data: " + json.dumps({split: summary[split]["accepted_by_voice"] for split in SPLITS}))
    done("data")

    # 5. Fine-tuning.
    run = work / "run"
    target = int(base["step"]) + args.steps
    finished = (run / "last.pt").exists() and read_state(run / "last.pt")["step"] >= target
    if not finished:
        backend.train(run, annotations, config, target, args.base / "last.pt", identity)
        if read_state(run / "last.pt")["step"] < target:
            raise Unfinished
    done("train")

    # 6. Phase noise and the model.
    model = model_from_state(run / "last.pt")
    kept = dict(zip(published.voices, published.phase_noise))
    depths = {**kept, voice: choose(measure(model, annotations, voice)), **parse_depths(args.set)}
    log("phase noise: " + ", ".join(f"{v}={depths.get(v, 0.0):g}" for v in config.voices))
    save_checkpoint(work / "model", set_phase_noise(model, depths), identity, model.step)
    log(f"done: {work / 'model'}\n"
        f"  chibi-tts speak --model {work / 'model'} --voice {voice} --text '안녕하세요.' --output {voice}.wav")


def set_phase_noise(model, depths):
    """``model`` with phase noise in radians per voice name; voices not named get none."""
    unknown = set(depths) - set(model.config.voices)
    if unknown:
        raise ValueError(f"the model has no voice {', '.join(sorted(unknown))}; it has {', '.join(model.config.voices)}")
    model.config = dataclasses.replace(model.config, phase_noise=tuple(float(depths.get(name, 0.0)) for name in model.config.voices))
    model.vocoder.config = model.config
    return model


def parse_depths(items):
    depths = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator:
            raise ValueError(f"expected VOICE=RADIANS, got {item!r}")
        depths[name] = float(value)
    return depths


BANDS = ((80, 1000), (1000, 2500), (2500, 5000), (5000, 9000))
COMPARED = (1, 2)
DEPTHS = tuple(round(0.2 * i, 1) for i in range(11))
# Medians over 20 clips move by about 0.005 between sets of clips.
TOLERANCE = 0.01


def period_sameness(wave, pitch, voiced, sample_rate, hop, reference_hz=200.0, every=2):
    """Per band of ``BANDS``: the period-to-period correlations of the voiced frames.
    ``pitch`` is log(F0 / reference_hz) per frame and ``voiced`` is positive on voiced frames."""
    import numpy as np
    import scipy.signal as signal
    wave = np.asarray(wave, dtype=np.float64)
    out = []
    for low, high in BANDS:
        x = signal.sosfiltfilt(signal.butter(4, (low, high), btype="bandpass", fs=sample_rate, output="sos"), wave)
        values = []
        for t in range(0, len(pitch), every):
            if voiced[t] <= 0:
                continue
            period = int(round(sample_rate / (reference_hz * float(np.exp(pitch[t])))))
            start = t * hop
            if period < 10 or start + 3 * period >= len(x):
                continue
            first = x[start:start + period]
            energy = float(first @ first)
            if energy < 1e-10:
                continue
            lags = range(int(0.92 * period), int(1.08 * period) + 1)
            windows = np.stack([x[start + lag:start + lag + period] for lag in lags])
            norms = np.sqrt(energy * np.einsum("ij,ij->i", windows, windows))
            correlations = np.where(norms > 0, windows @ first / np.where(norms > 0, norms, 1), -1.0)
            values.append(float(correlations.max()))
        out.append(values)
    return out


def _median(values):
    import numpy as np
    return float(np.median(values)) if values else float("nan")


def measure(model, annotations, voice, clips=20):
    """{"teacher": [per band], "student": {depth: [per band]}}: medians over up to ``clips`` test clips of ``voice``."""
    from .data import feature_root
    from .infer import synthesize
    c = model.config
    root = feature_root(annotations)
    rows = [row for row in read_jsonl(Path(annotations) / "test.jsonl") if row["speaker"] == voice][:clips]
    if not rows:
        raise ValueError(f"no test clips of {voice} in {annotations}")
    teacher, student = [[] for _ in BANDS], {depth: [[] for _ in BANDS] for depth in DEPTHS}
    speaker = torch.tensor([c.voices.index(voice)])
    for row in rows:
        stored = torch.load(root / row["path"], map_location="cpu", weights_only=True)
        prosody = stored["prosody"].numpy()
        for band, values in enumerate(period_sameness(stored["wave"].numpy(), prosody[:, 0], prosody[:, 1], c.sample_rate, c.hop,
                                                      c.pitch_reference_hz)):
            teacher[band] += values
        tokens, stress = torch.tensor([row["tokens"]]), torch.tensor([row["stress"]])
        for depth in DEPTHS:
            out = synthesize(model, tokens, stress, speaker, torch.tensor([tokens.shape[1]]), fixed_durations=torch.tensor([row["durations"]]),
                             phase_noise=tuple(depth if name == voice else 0.0 for name in c.voices))
            prosody = out["prosody"][0].numpy()
            for band, values in enumerate(period_sameness(out["wave"][0, :int(out["samples"][0])].numpy(), prosody[:, 0], prosody[:, 1],
                                                          c.sample_rate, c.hop, c.pitch_reference_hz)):
                student[depth][band] += values
    return {"teacher": [_median(v) for v in teacher], "student": {depth: [_median(v) for v in values] for depth, values in student.items()}}


def choose(measured, compared=COMPARED, tolerance=TOLERANCE):
    """The smallest depth at which the student is no more alike than the teacher (within ``tolerance``)
    in the ``compared`` bands; the largest depth tried when none is."""
    teacher, student = measured["teacher"], measured["student"]
    depths = sorted(student)
    for depth in depths:
        if all(student[depth][band] <= teacher[band] + tolerance for band in compared):
            return depth
    return depths[-1]
