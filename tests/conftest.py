"""Small models, Korean layer 1 written by hand, and the real Korean reader. No recordings or networks are needed."""
import hashlib
import json
from pathlib import Path

import torch

from chibi_tts.config import Config
from chibi_tts.text import KoreanReader, SYMBOL_TO_ID, annotation_identity, layer1 as korean_layer1

VOICES = ("sunhi", "injoon")


def small_config(voices=VOICES, **changes):
    return Config(voices=voices, channels=32, heads=2, feedforward=64, kernel=3, encoder_layers=1, prosody_layers=1,
                  acoustic_layers=1, predictor_channels=16, cep_causal=12, cep_anti=4, noise_cep=8, max_frames=400, **changes)


# 안녕, 반갑. with a pause carrier, a word boundary and a final full stop: 12 tokens.
SYMBOLS = ("<bos>", "V_ㅏ", "L_ㄴ", "V_ㅕ", "T_ㅇ", ",", "<sil>", "<sp>", "L_ㅂ", "V_ㅏ", "T_ㄴ", "<eos>")
DURATIONS = (3, 4, 5, 4, 9, 0, 4, 10, 5, 4, 2, 4)
STRESS = (0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0)
# Vowel token indices in SYMBOLS, used by data/voicing tests.
VOWEL_INDEXES = (1, 3, 9)

Reader = KoreanReader


def layer1(spec):
    """Hand-built Korean layer 1 from a spec-like text; kept as a small helper for model tests."""
    return korean_layer1(spec)


def sample(c, voice=0, durations=DURATIONS):
    frames = sum(durations)
    time = torch.arange(frames * c.hop) / c.sample_rate
    pitch = 0.2 * torch.sin(torch.linspace(0, 3, frames)) - (0.6 if voice else 0.0)
    voiced = torch.ones(frames)
    voiced[:durations[0]] = 0
    voiced[-durations[-1]:] = 0
    return {"tokens": torch.tensor([SYMBOL_TO_ID[s] for s in SYMBOLS]),
            "stress": torch.tensor(STRESS),
            "durations": torch.tensor(durations), "voice": voice,
            "wave": 0.1 * torch.sin(2 * torch.pi * (120 if voice else 210) * time), "mel": torch.randn(frames, c.n_mels) - 5,
            "prosody": torch.stack((pitch, voiced, torch.zeros(frames)), dim=-1), "pitch_trusted": voiced.clone()}


def write_annotations(root, c, split, count=4, complete=True, annotation="test-annotation", edit=None):
    """Feature files plus an annotation manifest shaped like the pipeline's."""
    root = Path(root)
    features, annotations = root / "features", root / "annotations"
    (features / split).mkdir(parents=True, exist_ok=True)
    annotations.mkdir(exist_ok=True)
    rows = []
    for i in range(count):
        voice = i % len(c.voices)
        durations = (3 + i, 4, 5, 4, 9, 0, 4, 10, 5, 4, 2, 4)
        item = sample(c, voice=voice, durations=durations)
        tokens = [SYMBOL_TO_ID[s] for s in SYMBOLS]
        text = f"안녕하세요 {split} {i // 2}."
        path = f"{split}/{split}{i}.pt"
        torch.save({"wave": item["wave"], "mel": item["mel"],
                    "prosody": torch.stack((item["prosody"][:, 0] * item["prosody"][:, 1], item["prosody"][:, 1],
                                            torch.full((item["mel"].shape[0],), -3.0)), dim=-1)}, features / path)
        row = {"id": f"{split}{i}", "split": split, "speaker": c.voices[voice], "text": text,
               "text_hash": hashlib.sha256(text.encode()).hexdigest(), "path": path, "frames": int(item["mel"].shape[0]),
               "symbols": " ".join(SYMBOLS), "tokens": tokens, "stress": list(STRESS),
               "durations": list(durations), "unknown": [], "qc": {}, "acoustic": c.acoustic_fingerprint,
               "input": annotation_identity(), "annotation": annotation}
        if edit:
            edit(row)
        rows.append(row)
    (annotations / (split + ".jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (annotations / "annotations.json").write_text(json.dumps({"fingerprint": annotation, "complete": complete,
                                                              "acoustic_root": str(features.resolve())}))
    return annotations / (split + ".jsonl")
