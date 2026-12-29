"""End-to-end Korean pipeline pieces: forward, loss, one update, checkpoint, int4 and speak() WAV output."""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch

from chibi_tts.config import save as save_checkpoint
from chibi_tts.data import collate
from chibi_tts.infer import load, speak
from chibi_tts.losses import WEIGHTS, Discriminators, TrainingSystem, optimize_step
from chibi_tts.model import ChibiTTS
from chibi_tts.quantize import load_int4, save_int4
from chibi_tts.text import KoreanReader, SYMBOL_TO_ID, layer1
from conftest import small_config, sample, SYMBOLS

IDENTITY = {"name": "pipeline", "version": "1", "license": "Apache-2.0", "source": {"repository": "test", "commit": "abc"},
            "data": [{"name": "synthetic", "license": "CC0-1.0"}]}


def test_forward_loss_step_checkpoint_int4_and_speak(tmp_path):
    c = small_config()
    torch.manual_seed(0)
    model = ChibiTTS(c).eval()
    # Forward through every stage with real Korean layer 1.
    symbols, stress = layer1("안녕하세요, 반갑습니다.")
    tokens = torch.tensor([[SYMBOL_TO_ID[s] for s in symbols]])
    stress_t = torch.tensor([list(stress)])
    lengths = torch.tensor([len(symbols)])
    hidden, mask = model.encode(tokens, stress_t, lengths, torch.tensor([0]))
    durations = model.predict_durations(hidden, mask, tokens)
    frames, frame_mask, frame_lengths = model.expand(hidden, durations, mask, torch.tensor([0]))
    prosody_hidden, prosody = model.predict_prosody(frames, frame_mask)
    acoustic = model.decode(prosody_hidden, model.hard_prosody(prosody), frame_mask)
    wave = model.vocoder(acoustic, model.frequency(prosody[..., 0]), frame_lengths)
    assert torch.isfinite(wave).all() and wave.shape[1] == int(frame_lengths[0]) * c.hop

    # Loss and one optimizer step.
    recipe = {"batch_frames": 500, "max_batch": 2, "learning_rate": 3e-4, "warmup": 2, "lr_half_life": 100000,
              "grad_clip": 10.0, "gan_start": 10 ** 9, "gan_ratio": 0.7, "gan_ramp": 3000, "feature_matching": 30.0,
              "gan_scale_max": 2000.0, "crop_samples": 4096, "crops": 1, "teacher_hold": 1000, "teacher_ramp": 1000,
              "teacher_final": 0.0, "validation_size": 2, "seed": 1, "weights": WEIGHTS,
              "micro_batch_frames": None}
    system, critics = TrainingSystem(c), Discriminators()
    optimizer = torch.optim.AdamW(system.parameters(), lr=3e-4)
    critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=3e-4)
    batch = collate([sample(c, voice=0), sample(c, voice=1)], "cpu")
    before = next(system.parameters()).detach().clone()
    metrics = optimize_step(system, critics, optimizer, critic_optimizer, batch, 0, recipe)
    assert math.isfinite(metrics["loss"]) and math.isfinite(metrics["grad_norm"])
    assert not torch.equal(before, next(system.parameters()).detach())

    # Checkpoint save / load and int4 export / dequantization.
    checkpoint_model = ChibiTTS(c).eval()
    save_checkpoint(tmp_path / "model", checkpoint_model, IDENTITY, 12)
    loaded = load(tmp_path / "model")
    assert loaded.config == c and loaded.card["step"] == 12
    save_int4(tmp_path / "model", checkpoint_model.state_dict())
    restored, metadata = load_int4(tmp_path / "model")
    assert metadata["bits"] == 4 and restored["tokens.weight"].shape == checkpoint_model.tokens.weight.shape

    # speak() produces finite 24 kHz mono audio; write and check the WAV.
    audio, spoken = speak(loaded, KoreanReader(), "안녕하세요, 반갑습니다.", "sunhi", seed=3)
    assert spoken and audio.ndim == 1 and audio.numel() > 0 and torch.isfinite(audio).all()
    out = tmp_path / "hello.wav"
    sf.write(out, audio.numpy(), c.sample_rate, subtype="PCM_16")
    info = sf.info(out)
    data, rate = sf.read(out, dtype="float32")
    assert info.samplerate == 24000 and info.channels == 1 and rate == 24000
    assert data.size > 1000 and np.isfinite(data).all() and float(np.abs(data).max()) > 0

    # The CLI path writes the same kind of file.
    command = str(Path(sys.executable).parent / "chibi-tts-ko")
    result = subprocess.run([command, "speak", "--model", str(tmp_path / "model"), "--voice", "sunhi",
                             "--text", "안녕하세요.", "--output", str(tmp_path / "cli.wav"), "--device", "cpu"],
                            capture_output=True, text=True, check=True)
    assert "wrote" in result.stdout
    cli_info = sf.info(tmp_path / "cli.wav")
    assert cli_info.samplerate == 24000 and cli_info.channels == 1
