"""Optional Modal app for training on remote GPUs (``chibi-tts train --modal``). Local ROCm/HIP training is first-class
and needs none of this; the Korean port keeps the train runner and its path helpers here."""
import json
import math
from pathlib import Path
import threading

import modal

from ..config import source
from ..prepare.dataset import Local, read_jsonl

HERE = Path(__file__).resolve().parent
GPU = "L40S"
VOL = Path("/vol")
REMOTE = Path("chibi-tts-ko")
ROOT = VOL / REMOTE
CHUNK = 100

app = modal.App("chibi-tts-ko")
volume = modal.Volume.from_name("chibi-tts-ko", create_if_missing=True)
chibi = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libsndfile1", "ffmpeg")
    .pip_install("torch==2.10.0", "torchaudio==2.10.0", "numpy<3", "soundfile<1", "scipy<2", "librosa>=0.10.2,<1",
                 "torchfcpe>=0.0.4", "transformers>=4.40,<5", "huggingface-hub>=0.34,<2", "safetensors>=0.4")
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/vol/hf", "CHIBI_TTS_COMMIT": source()["commit"]})
    .add_local_python_source("chibi_tts", ignore=["**/__pycache__"])
)


@app.function(image=chibi, volumes={VOL: volume}, gpu=GPU, timeout=3 * 3600, max_containers=10, single_use_containers=True)
def check_chunk(rows: list[dict], root: str):
    from ..prepare.align import make_recognizer
    from ..prepare.teacher import check
    volume.reload()
    root = Path(root)
    out = {}
    # Each chunk is one teacher manifest; the worker checks its clips with the Korean CTC aligner.
    manifest = root / "manifest.jsonl"
    prefix = root.name
    selected = [row for row in read_jsonl(manifest) if row["id"] in {r["id"] for r in rows}]
    part = root / f"part-{prefix}"
    part.mkdir(parents=True, exist_ok=True)
    (part / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected), encoding="utf-8")
    for row in selected:
        source_audio = root / row["audio"]
        target = part / row["audio"]
        if source_audio.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source_audio.read_bytes())
    output = part / "check.jsonl"
    check(part / "manifest.jsonl", output, make_recognizer("mms", None, "cuda"))
    return read_jsonl(output)


@app.function(image=chibi, volumes={VOL: volume}, gpu=GPU, cpu=8, memory=32768, timeout=12 * 3600, single_use_containers=True)
def make_features(folder: str, voices: list[str]):
    volume.reload()
    Local(device="cuda").features(Path(folder), voices)
    volume.commit()


def keep_committing(stop):
    def loop():
        while not stop.wait(300):
            try:
                volume.commit()
            except Exception as error:
                print(f"volume commit failed: {error}", flush=True)
    threading.Thread(target=loop, daemon=True).start()


@app.function(image=chibi, volumes={VOL: volume}, gpu=GPU, cpu=4, memory=24576, timeout=24 * 3600, single_use_containers=True)
def train_run(run: str, annotations: str, config: dict, steps: int, init_from: str, identity: dict):
    from ..config import Config
    volume.reload()
    stop = threading.Event()
    keep_committing(stop)
    try:
        Local(device="cuda").train(Path(run), Path(annotations), Config.from_dict(config), steps, Path(init_from), identity)
    finally:
        stop.set()
        volume.commit()


class Remote(Local):
    """The steps of ``Local``, each run by a Modal function on files in the Volume."""

    def features(self, folder, voices):
        folder = Path(folder)
        if not (folder / "annotations" / "summary.json").exists():
            volume.commit()
            make_features.remote(str(folder), list(voices))
            volume.reload()
        return folder / "annotations"

    def train(self, run, annotations, config, steps, init_from, identity):
        volume.commit()
        train_run.remote(str(run), str(annotations), config.to_dict(), steps, str(init_from), identity)
        volume.reload()


@app.function(image=chibi, volumes={VOL: volume}, cpu=4, memory=16384, timeout=24 * 3600, single_use_containers=True)
def dataset_remote(texts: str, voices: dict, output: str, teacher: str, teacher_cmd: str, aligner: str):
    from ..prepare.dataset import build
    volume.reload()
    try:
        build(texts, voices, output, Remote(teacher=teacher, teacher_cmd=teacher_cmd, aligner=aligner))
    finally:
        volume.commit()


@app.function(image=chibi, volumes={VOL: volume}, cpu=4, memory=24576, timeout=24 * 3600, single_use_containers=True)
def train_command(arguments: list[str], files: dict):
    from ..train import main
    volume.reload()
    arguments = continued(arguments)
    if "--resume" not in arguments:
        for option, value in files.items():
            path = Path("/tmp") / (option.strip("-") + ".json")
            path.write_text(json.dumps(value, ensure_ascii=False))
            arguments = [*arguments, option, str(path)]
    stop = threading.Event()
    keep_committing(stop)
    try:
        main(arguments)
    finally:
        stop.set()
        volume.commit()


def continued(arguments):
    """``arguments`` of chibi-tts train, made to continue the run when its output already has a state."""
    last = Path(arguments[arguments.index("--output") + 1]) / "last.pt"
    if "--resume" in arguments or not last.exists():
        return arguments
    kept, values = [], iter(arguments)
    for item in values:
        if item in ("--init-from", "--voices"):
            next(values)
        else:
            kept.append(item)
    return [*kept, "--resume", str(last)]


def download(remote, local):
    try:
        data = b"".join(volume.read_file(str(remote)))
    except Exception:
        return False
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    Path(local).write_bytes(data)
    return True


def add_voice_on_modal(args):
    raise SystemExit("--modal add-voice is not enabled in chibi-tts-ko; run add-voice with a local Korean teacher such as --teacher custom")


def dataset_on_modal(args, voices):
    raise SystemExit("--modal prepare dataset is not enabled in chibi-tts-ko; run prepare dataset locally with --teacher custom/edge")


PATH_OPTIONS = ("--train", "--validation", "--output", "--resume", "--init-from")
FILE_OPTIONS = ("--config", "--identity", "--recipe")


def volume_arguments(argv):
    """``chibi-tts train`` arguments with their paths in this repository's folder of the Volume (or given under /vol/), and
    the JSON of --config, --identity and --recipe, read here."""
    arguments, files, values = [], {}, iter(argv)
    for item in values:
        option, separator, value = item.partition("=")
        if option in PATH_OPTIONS + FILE_OPTIONS and not separator:
            value = next(values)
        if option == "--modal":
            continue
        if option in FILE_OPTIONS:
            files[option] = json.loads(Path(value).read_text(encoding="utf-8"))
        elif option in PATH_OPTIONS:
            arguments += [option, value if value.startswith(f"{VOL}/") else str(ROOT / value)]
        else:
            arguments.append(item)
    if not any(a.startswith("--max-seconds") for a in arguments):
        arguments += ["--max-seconds", str(23 * 3600)]
    return [*arguments, "--device", "cuda"], files


def train_on_modal(argv):
    """``chibi-tts train`` on Modal. A run longer than a day stops, and the same command continues it."""
    arguments, files = volume_arguments(argv)
    with modal.enable_output(), app.run():
        train_command.remote(arguments, files)
