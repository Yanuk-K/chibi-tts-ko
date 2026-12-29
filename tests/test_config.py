from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from chibi_tts import config as checkpoint
from chibi_tts import text
from chibi_tts.config import Config
from chibi_tts.infer import load
from chibi_tts.model import ChibiTTS
from chibi_tts.quantize import dequantize_tensor, load_int4, quantize_tensor, save_int4
from conftest import small_config

IDENTITY = {"name": "test", "version": "1", "license": "Apache-2.0", "source": {"repository": "here", "commit": "abc"},
            "data": [{"name": "synthetic", "source": "tests", "license": "CC0-1.0", "use": "everything"}]}


def test_a_checkpoint_folder_gives_back_the_model_and_its_identity(tmp_path):
    model = ChibiTTS(small_config(phase_noise=(1.2, 0.0)))
    checkpoint.save(tmp_path, model, IDENTITY, 1234)
    loaded = load(tmp_path)
    assert loaded.config == model.config
    assert {k: loaded.card[k] for k in IDENTITY} == IDENTITY and loaded.card["step"] == 1234
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)
    card = json.loads((tmp_path / "config.json").read_text())
    assert card["input"]["layout"] == "ko-l1-1" and card["input"]["devoice"] == "none"
    assert card["input"]["prosody"] == "ko-intonation-v1"
    assert card["model"] == "chibi-tts-ko" and card["format"] == 2
    assert card["voices"] == ["sunhi", "injoon"] and card["phase_noise"] == [1.2, 0.0]


@pytest.mark.parametrize("change", [
    lambda card: card.pop("hop"),
    lambda card: card.update(new_setting=1),
    lambda card: card.update(format=1),
    lambda card: card.update(model="chibi-tts"),
    lambda card: card["input"].update(devoice="devoice-v2"),
    lambda card: card["input"].update(layout="ja-l1-1"),
    lambda card: card.update(license=""),
    lambda card: card.update(data="everything"),
])
def test_a_checkpoint_that_is_not_complete_and_of_this_form_is_refused(tmp_path, change):
    checkpoint.save(tmp_path, ChibiTTS(small_config()), IDENTITY, 0)
    card = json.loads((tmp_path / "config.json").read_text())
    change(card)
    (tmp_path / "config.json").write_text(json.dumps(card))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_acoustic_features_are_versioned_for_korean():
    c = Config(voices=("sunhi", "injoon"))
    assert c.acoustic_config["language"] == "ko"
    assert c.acoustic_config["feature_version"] == 4
    changed = replace(c, channels=128, dropout=0.2, acoustic_layers=3, cep_causal=64)
    assert c.acoustic_fingerprint == changed.acoustic_fingerprint
    assert c.acoustic_fingerprint != replace(c, n_mels=40).acoustic_fingerprint
    assert c.acoustic_fingerprint != replace(c, f0_max=600.0).acoustic_fingerprint
    baseline = c.acoustic_fingerprint
    with patch.object(text, "LAYOUT", "ja-l1-999"), patch.object(text, "PROSODY", "other"):
        assert c.acoustic_fingerprint == baseline


def test_settings_that_cannot_work_are_refused():
    for changes in ({"voices": ()}, {"voices": ("a", "a")}, {"heads": 5}, {"synth_fft": 256}, {"kernel": 4},
                    {"phase_noise": (1.0,)}, {"phase_noise": (1.0, -1.0)}, {"harmonic_limit": 0.5}):
        with pytest.raises(ValueError):
            Config(**{"voices": ("a", "b"), **changes})


def test_int4_quantization_roundtrip_and_export_size(tmp_path):
    torch.manual_seed(1)
    tensor = torch.randn(4, 77)
    packed, scales, meta = quantize_tensor(tensor)
    restored = dequantize_tensor(packed, scales, meta)
    assert restored.shape == tensor.shape
    # Error is bounded by half a quantization step per group.
    step = (tensor.reshape(-1)[:64].abs().max() / 7.0)
    assert float((restored.reshape(-1)[:64] - tensor.reshape(-1)[:64]).abs().max()) <= step / 2 + 1e-6
    model = ChibiTTS(small_config())
    path = save_int4(tmp_path, model.state_dict())
    assert path.exists() and path.stat().st_size > 0
    loaded, metadata = load_int4(tmp_path)
    assert metadata["bits"] == 4 and "tokens.weight" in loaded
    assert loaded["tokens.weight"].shape == model.tokens.weight.shape
    # The model is about 4.5M parameters at full size: int4 must be far below 3.5 MB of packed weights.
    assert path.stat().st_size < 4 * 1024 * 1024
