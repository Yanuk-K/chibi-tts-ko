"""A model's free-running Korean speech against the teacher's recordings.

    chibi-tts evaluate --model runs/x/model --annotations data/x/annotations --output eval/x

For clips of each split and new sentences, speech is made from the text alone, written as WAVE files beside the
recording, compared with it in length, pitch spread and log-mel distance, and transcribed with a Korean ASR backend to
count character error rate (CER) and Jamo phoneme error rate (PER) (``--skip-asr-check`` leaves this out). The front
end is also checked to give the annotated tokens again. report.json holds every clip and the means per split and voice.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import AnnotatedDataset
from .device import resolve_device
from .infer import load, utterance
from .losses import SpectralLoss
from .prepare.asr import load_asr
from .text import character_error_rate, jamo_error_rate, model_input, read, reader as korean_reader

NOVEL_SENTENCES = (
    "역 앞의 새 빵집은 아침 일곱 시부터 문을 연다고 합니다.",
    "주말 날씨는 어떻게 될까요, 이미 알아보셨나요?",
    "이 찻잔은 이천사백 원에 산 아끼는 물건입니다.",
    "비가 그치면 공원에서 아이들에게 사탕을 나눠 주자.",
    "바이올린과 플루트의 듀엣이 홀 가득 울려 퍼졌다.",
    "와, 벌써 이렇게 늦었어! 서두르지 않으면 늦겠어!",
    "있잖아, 어제 드라마 다음 편 같이 볼래?",
    "냉장고에 남아 있던 채소를 모두 썰어서 큰 냄비에 푹 끓이면 몸을 따뜻하게 해 주는 국이 완성됩니다.",
)
SPLITS = ("train", "validation", "test")
PER_VOICE = 4
ASR_MODEL = "large-v3-turbo"
SEMITONES = 12 / np.log(2)
MEASURES = ("generated_cer", "generated_per", "reference_cer", "reference_per", "duration_ratio", "mel_dtw",
            "generated_pitch_std", "reference_pitch_std")


def spread(indices, lengths, count):
    """``count`` items spread over the length distribution (deterministic)."""
    ordered = sorted(indices, key=lambda i: (lengths[i], i))
    if len(ordered) <= count:
        return ordered
    return [ordered[int(q * (len(ordered) - 1))] for q in np.linspace(0.1, 0.9, count)]


def dtw_distance(a, b):
    """Mean absolute log-mel difference along the best monotonic path; a, b are [mel, frames]."""
    import librosa
    from scipy.spatial.distance import cdist
    cost = cdist(a.T, b.T, metric="cityblock") / a.shape[0]
    _, path = librosa.sequence.dtw(C=cost)
    return float(cost[path[:, 0], path[:, 1]].mean())


def scaled(wave):
    """A clip that peaks above full scale, scaled down as a whole for a 16-bit file, never hard-clipped."""
    wave = np.asarray(wave, dtype=np.float64)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    return wave / peak if peak > 1.0 else wave


def pitch_std(prosody, voiced):
    return round(float(SEMITONES * prosody[voiced, 0].std()), 2) if int(voiced.sum()) > 1 else None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chibi-tts evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="the checkpoint folder")
    parser.add_argument("--annotations", type=Path, required=True, help="the folder with train/validation/test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-asr-check", "--no-asr", dest="skip_asr_check", action="store_true",
                        help="leave out the Korean ASR transcription")
    parser.add_argument("--asr-backend", choices=("faster-whisper", "qwen3-asr", "sensevoice", "command"), default="faster-whisper")
    parser.add_argument("--asr-model", help="ASR model id")
    parser.add_argument("--asr-cmd", help="command transcript template with {audio} and optional {output}")
    parser.add_argument("--device", default="auto", help="auto|cuda|rocm|mps|cpu")
    args = parser.parse_args(argv)
    import soundfile as sf
    device = resolve_device(args.device)
    model = load(args.model, device)
    reader = korean_reader()
    c = model.config
    spectral = SpectralLoss(c.sample_rate)
    audio = args.output / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    datasets = {split: AnnotatedDataset(args.annotations / f"{split}.jsonl", c) for split in SPLITS if (args.annotations / f"{split}.jsonl").exists()}
    known = {row["text_hash"] for dataset in datasets.values() for row in dataset.rows}
    jobs = []
    for split, dataset in datasets.items():
        for voice in c.voices:
            chosen = spread([i for i, row in enumerate(dataset.rows) if row["speaker"] == voice], dataset.lengths, PER_VOICE)
            jobs += [{"group": split, "voice": voice, "index": i, "id": dataset.rows[i]["id"], "text": dataset.rows[i]["text"]} for i in chosen]
    for number, text in enumerate(NOVEL_SENTENCES):
        if hashlib.sha256(text.strip().encode()).hexdigest() in known:
            raise ValueError("a new sentence is part of the dataset")
        jobs += [{"group": "novel", "voice": voice, "index": None, "id": f"novel{number:02d}_{voice}", "text": text} for voice in c.voices]

    samples = []
    for job in jobs:
        layer = read(reader, job["text"])
        if layer is None:
            raise ValueError(f"the Korean reader finds nothing to read in {job['text']!r}")
        symbols, ids, stress = model_input(*layer)
        wave, out = utterance(model, ids, stress, job["voice"])
        sf.write(audio / f"{job['id']}-generated.wav", scaled(wave.numpy()), c.sample_rate, subtype="PCM_16")
        prosody = out["prosody"][0].float().cpu()
        record = {**{k: job[k] for k in ("group", "voice", "id", "text")}, "phonemes": " ".join(symbols),
                  "generated": f"{job['id']}-generated.wav", "generated_pitch_std": pitch_std(prosody, prosody[:, 1] > 0)}
        if job["index"] is not None:
            dataset = datasets[job["group"]]
            row, item = dataset.rows[job["index"]], dataset[job["index"]]
            sf.write(audio / f"{job['id']}-reference.wav", scaled(item["wave"].numpy()), c.sample_rate, subtype="PCM_16")
            with torch.no_grad():
                generated, reference = spectral.log_mel(wave[None])[0].numpy(), spectral.log_mel(item["wave"][None])[0].numpy()
            trusted = (item["prosody"][:, 1] > 0.5) & (item["pitch_trusted"] > 0.5)
            record.update(reference=f"{job['id']}-reference.wav", tokens_match_annotation=list(ids) == row["tokens"],
                          duration_ratio=round(len(wave) / len(item["wave"]), 3), mel_dtw=round(dtw_distance(generated, reference), 4),
                          reference_pitch_std=pitch_std(item["prosody"], trusted))
        samples.append(record)
        print(json.dumps({"synthesized": record["id"]}), flush=True)

    asr = None if args.skip_asr_check else load_asr(args.asr_backend, args.asr_model, args.asr_cmd, device=device)
    if asr is not None:
        for record in samples:
            for kind in ("generated", "reference"):
                if kind in record:
                    wave, rate = sf.read(audio / record[kind], dtype="float32")
                    transcript = asr.transcribe(wave, rate)
                    record[f"{kind}_transcript"] = transcript
                    record[f"{kind}_cer"] = round(character_error_rate(record["text"], transcript), 4)
                    record[f"{kind}_per"] = round(jamo_error_rate(record["text"], transcript), 4)

    summary = {}
    for group in sorted({s["group"] for s in samples}):
        summary[group] = {}
        for label, voices in (("all", c.voices), *((v, (v,)) for v in c.voices)):
            chosen = [s for s in samples if s["group"] == group and s["voice"] in voices]
            summary[group][label] = {"samples": len(chosen), **{key: (round(float(np.mean(values)), 4) if values else None)
                                                                for key in MEASURES
                                                                for values in [[s[key] for s in chosen if s.get(key) is not None]]}}
    mismatched = [s["id"] for s in samples if s.get("tokens_match_annotation") is False]
    report = {"model": str(args.model), "step": model.card["step"], "asr_model": None if asr is None else asr.name,
              "front_end_token_mismatches": mismatched, "summary": summary, "samples": samples}
    (args.output / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "front_end_token_mismatches": len(mismatched)}, indent=1))
