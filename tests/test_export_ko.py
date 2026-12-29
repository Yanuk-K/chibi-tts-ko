"""ONNX Runtime, int8 and int4 export tests on real instantiated chibi-tts models."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from chibi_tts import export as export_module
from chibi_tts.config import Config, save
from chibi_tts.export import (
    EXPANSION_FILE, MANIFEST_FILE, STAGE1_FILE, STAGE2_FILE,
    OnnxChibiSynthesizer, export_int4_weights, export_onnx, load_int4_weights,
    pack_int4_tensor, unpack_int4_tensor, verify_onnx_parity,
)
from chibi_tts.model import ChibiTTS
from conftest import small_config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_onnx.py"

IDENTITY = {
    "name": "ko-export-test",
    "version": "0.1.0",
    "license": "Apache-2.0",
    "source": {"repository": "https://example.invalid/chibi-tts", "commit": "abc123"},
    "data": [{"name": "synthetic", "source": "tests", "license": "CC0-1.0", "use": "testing"}],
}


def make_model(config=None, seed=23, varied_durations=False):
    config = config or small_config()
    torch.manual_seed(seed)
    model = ChibiTTS(config).eval()
    with torch.no_grad():
        for head in (model.vocoder.harmonic, model.vocoder.noise):
            head.weight.normal_(std=0.05)
        if varied_durations:
            model.duration.out.weight.normal_(std=0.15)
            model.duration.out.bias[0] = math.log1p(3)
        else:
            model.duration.out.weight.zero_()
            model.duration.out.bias[0] = math.log1p(3)
    return model, config


def token_sequence(model, length=8):
    """A valid token/pitch sequence derived from the model masks, independent of the text layout."""
    vocab = int(model.tokens.num_embeddings)
    pitch_values = int(model.stress.num_embeddings)
    edge = np.flatnonzero(model.edge_tokens.detach().cpu().numpy().astype(bool)).tolist()
    phone = np.flatnonzero(model.phone_tokens.detach().cpu().numpy().astype(bool)).tolist()
    vowel = np.flatnonzero(model.vowel_tokens.detach().cpu().numpy().astype(bool)).tolist()
    length = max(3, int(length))
    if len(edge) >= 2 and phone:
        preferred = [t for t in vowel if t in phone] or phone
        tokens = [edge[0]]
        for i in range(length - 2):
            tokens.append(preferred[i % len(preferred)] if i % 2 == 0 else phone[i % len(phone)])
        tokens.append(edge[-1])
        edge_set = set(edge)
        prosody = [0 if t in edge_set else (1 + (i % max(1, pitch_values - 1))) for i, t in enumerate(tokens)]
    else:
        tokens = [(i % max(1, vocab - 1)) + 1 for i in range(length)] if vocab > 1 else [0] * length
        prosody = [i % pitch_values for i in range(length)]
    return np.asarray(tokens, dtype=np.int64)[None, :], np.asarray(prosody, dtype=np.int64)[None, :]


def pause_token(model):
    vocab = int(model.tokens.num_embeddings)
    used = set(np.flatnonzero(model.phone_tokens.detach().cpu().numpy()).tolist())
    used |= set(np.flatnonzero(model.edge_tokens.detach().cpu().numpy()).tolist())
    unused = [index for index in range(vocab) if index not in used]
    return unused[0] if unused else 0


# ---------------------------------------------------------------------------------------------------------------------
# int4 weights


def test_pack_int4_tensor_roundtrip_snr_and_size():
    rng = np.random.default_rng(3)
    values = rng.standard_normal((8, 64)).astype(np.float32)
    values[0] *= 2.0
    values[1] = 0.0
    packed, scales = pack_int4_tensor(values)
    assert packed.dtype == np.uint8
    assert packed.size == (values.size + 1) // 2
    assert scales.shape == (8,) and scales.dtype == np.float32
    assert np.all(scales > 0)
    restored = unpack_int4_tensor(packed, scales, values.shape)
    assert restored.shape == values.shape and restored.dtype == np.float32
    assert np.isfinite(restored).all()
    error = restored.astype(np.float64) - values.astype(np.float64)
    signal = float(np.sum(values.astype(np.float64) ** 2))
    snr = 10.0 * math.log10(signal / float(np.sum(error ** 2)))
    assert snr > 18.0
    assert float(np.linalg.norm(error) / np.linalg.norm(values)) < 0.13
    assert np.linalg.norm(restored - values) / np.linalg.norm(values) < 0.13


def test_export_int4_weights_full_model_size_and_roundtrip(tmp_path):
    config = Config(voices=("yamato", "mio"))
    torch.manual_seed(0)
    model = ChibiTTS(config).eval()
    metadata = export_int4_weights(model, tmp_path)
    binary_path = tmp_path / export_module.INT4_BIN_FILE
    metadata_path = tmp_path / export_module.INT4_METADATA_FILE
    assert binary_path.is_file() and metadata_path.is_file()
    disk_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert disk_metadata["format"] == 1
    assert disk_metadata["kind"] == "chibi-tts-ko"
    assert disk_metadata["quantization"]["bits"] == 4
    assert disk_metadata["quantization"]["scheme"] == "symmetric-per-channel"
    assert metadata["sha256"] == hashlib.sha256(binary_path.read_bytes()).hexdigest()
    assert metadata["total_params"] == sum(t.numel() for t in model.state_dict().values())
    assert metadata["total_params"] > 4_000_000
    assert metadata["binary_bytes"] == binary_path.stat().st_size
    # The int4 payload plus metadata is about 7.3-7.6x smaller than fp32 for the 4.5M model.
    total_bytes = binary_path.stat().st_size + metadata_path.stat().st_size
    ratio = metadata["fp32_bytes"] / total_bytes
    assert 7.0 <= ratio <= 8.5, ratio
    assert 2_000_000 < binary_path.stat().st_size < 3_500_000
    assert metadata["roundtrip"]["snr_db"] > 18.0
    assert metadata["roundtrip"]["all_finite"]

    weights, read_metadata = load_int4_weights(tmp_path)
    assert set(weights) == set(model.state_dict())
    signal = 0.0
    error = 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for name, tensor in model.state_dict().items():
        original = tensor.detach().cpu().numpy().astype(np.float32)
        restored = weights[name]
        assert restored.shape == original.shape
        assert restored.dtype == np.float32
        assert np.isfinite(restored).all()
        a = original.astype(np.float64).ravel()
        b = restored.astype(np.float64).ravel()
        signal += float(np.sum(a * a))
        error += float(np.sum((a - b) ** 2))
        dot += float(np.sum(a * b))
        norm_a += float(np.sum(a * a))
        norm_b += float(np.sum(b * b))
    snr = 10.0 * math.log10(signal / error)
    corr = dot / math.sqrt(norm_a * norm_b)
    assert snr > 18.0
    assert corr > 0.99
    assert read_metadata["roundtrip"]["snr_db"] == pytest.approx(metadata["roundtrip"]["snr_db"], rel=1e-9)

    packed_entries = [entry for entry in metadata["tensors"] if entry["kind"] == "int4"]
    assert packed_entries
    for entry in packed_entries:
        assert entry["dtype"] == "int4" and entry["qmin"] == -7 and entry["qmax"] == 7
        assert entry["scale_shape"] == [entry["shape"][0]]
        assert entry["packed_bytes"] == (int(np.prod(entry["shape"])) + 1) // 2
        assert entry["packed_offset"] + entry["packed_bytes"] <= metadata["binary_bytes"]


def test_load_int4_weights_rejects_tampered_binary(tmp_path):
    model, _ = make_model()
    export_int4_weights(model, tmp_path)
    binary = tmp_path / export_module.INT4_BIN_FILE
    data = bytearray(binary.read_bytes())
    data[0] ^= 0xFF
    binary.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="checksum"):
        load_int4_weights(tmp_path)


# ---------------------------------------------------------------------------------------------------------------------
# ONNX export, contracts, expansion and parity


def test_export_onnx_manifest_contracts_and_checksums(tmp_path):
    model, config = make_model()
    manifest = export_onnx(model, config, tmp_path)
    for name in (STAGE1_FILE, STAGE2_FILE, EXPANSION_FILE, MANIFEST_FILE):
        assert (tmp_path / name).is_file()
    on_disk = json.loads((tmp_path / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert on_disk["format"] == 1 and on_disk["model"] == "chibi-tts-ko"
    assert on_disk["sample_rate"] == config.sample_rate == 24000
    assert on_disk["hop_length"] == config.hop
    assert on_disk["vocab_size"] == model.tokens.num_embeddings
    assert on_disk["pitch_values"] == model.stress.num_embeddings
    assert on_disk["n_voices"] == len(config.voices)
    assert on_disk["voices"]["names"] == list(config.voices)
    assert isinstance(on_disk["architecture_version"], int)
    assert on_disk["config"]["channels"] == config.channels
    assert on_disk["expansion"]["file"] == EXPANSION_FILE
    assert set(on_disk["expansion"]["arrays"]) >= {
        "frame_position_weight", "frame_position_bias", "frame_voices_weight", "vowel_tokens", "edge_tokens"
    }

    for name, info in manifest["files"].items():
        path = tmp_path / name
        assert path.is_file()
        assert info["bytes"] == path.stat().st_size
        assert info["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    stage1 = manifest["stages"]["stage1"]
    assert [entry["name"] for entry in stage1["inputs"]] == ["tokens", "prosody", "voice_id"]
    assert [entry["name"] for entry in stage1["outputs"]] == ["encoded", "durations"]
    assert stage1["inputs"][0]["shape"] == [1, "T"]
    assert stage1["outputs"][0]["shape"] == [1, "T", config.channels]
    assert stage1["outputs"][1]["dtype"] == "int64"

    stage2 = manifest["stages"]["stage2"]
    assert [entry["name"] for entry in stage2["inputs"]][:2] == ["frame_hidden", "voice_id"]
    assert [entry["name"] for entry in stage2["outputs"]] == ["audio", "f0", "voicing"]
    assert stage2["inputs"][0]["shape"] == [1, "F", config.channels]
    assert stage2["outputs"][0]["shape"] == [1, "S"]
    assert stage2["outputs"][1]["shape"] == [1, "F"]

    # The manifest and the ONNX graphs are also inspectable by the onnx package when it is present.
    onnx = pytest.importorskip("onnx")
    for name in (STAGE1_FILE, STAGE2_FILE):
        loaded = onnx.load(str(tmp_path / name))
        onnx.checker.check_model(loaded)
        assert loaded.opset_import[0].version == 17
        # ONNX Runtime 1.22's shape inference rejects DFT with onesided=1 and inverse=1 together.
        for node in loaded.graph.node:
            if node.op_type == "DFT":
                attributes = {attribute.name: attribute.i for attribute in node.attribute}
                assert not (attributes.get("onesided", 0) == 1 and attributes.get("inverse", 0) == 1)


def test_numpy_expansion_matches_pytorch_with_zero_and_varied_durations(tmp_path):
    model, config = make_model(varied_durations=True)
    export_onnx(model, config, tmp_path)
    synth = OnnxChibiSynthesizer(tmp_path)
    tokens, _ = token_sequence(model, 6)
    pause = pause_token(model)
    tokens[0, 2] = pause
    # Include a zero-duration pause in the middle and varied positive durations around it.
    durations = np.array([[2, 3, 0, 1, 4, 1]], dtype=np.int64)
    assert int(durations.sum()) == 11
    vocab = int(model.tokens.num_embeddings)
    rng = np.random.default_rng(7)
    encoded = rng.standard_normal((1, tokens.shape[1], config.channels)).astype(np.float32)
    frame_hidden, vowel_mask, index = synth.expand(encoded, durations, tokens, 0)

    with torch.inference_mode():
        fixed = torch.from_numpy(durations)
        hidden_t = torch.from_numpy(encoded)
        mask = torch.ones_like(torch.from_numpy(tokens), dtype=torch.bool)
        reference, ref_mask, ref_lengths = model.expand(hidden_t, fixed, mask, torch.zeros(1, dtype=torch.long))
        ends = fixed.cumsum(1)
        frame = torch.arange(int(durations.sum()))[None]
        owner = torch.searchsorted(ends, frame, right=True).clamp(max=tokens.shape[1] - 1)
        expected_vowel = (model.vowel_tokens[torch.from_numpy(tokens)].gather(1, owner) & ref_mask).to(torch.float32)
    assert frame_hidden.shape == reference.shape == (1, 11, config.channels)
    assert np.array_equal(index, owner.numpy()[0])
    assert np.array_equal(vowel_mask, expected_vowel.numpy())
    assert np.max(np.abs(frame_hidden - reference.numpy())) < 1e-6
    assert np.array_equal(durations.sum(axis=1), ref_lengths.numpy())


def test_onnx_synthesizer_parity_and_rtf(tmp_path):
    model, config = make_model()
    tokens, prosody = token_sequence(model, 10)
    export_onnx(model, config, tmp_path)
    synth = OnnxChibiSynthesizer(tmp_path)
    assert synth.sample_rate == 24000 and synth.hop == config.hop
    assert synth.voices == list(config.voices)

    wave = synth.synthesize(tokens, prosody, 0, seed=7)
    assert isinstance(wave, np.ndarray) and wave.dtype == np.float32 and wave.ndim == 1
    assert wave.size > 0 and np.isfinite(wave).all()
    assert float(np.abs(wave).max()) > 1e-3
    stages = synth.synthesize(tokens, prosody, 0, seed=7, return_stages=True)
    assert wave.size == stages["samples"] == stages["frames"].shape[1] * config.hop
    assert np.array_equal(wave, stages["wave"])
    assert stages["audio"].shape == (1, wave.size)
    assert stages["f0"].shape == (1, stages["frames"].shape[1])
    assert stages["voicing"].shape == (1, stages["frames"].shape[1])
    assert np.all((stages["voicing"] >= 0) & (stages["voicing"] <= 1))
    assert np.all(stages["f0"] >= config.f0_min) and np.all(stages["f0"] <= config.f0_max)
    # Same seed and inputs give identical samples.
    again = synth.synthesize(tokens, prosody, 0, seed=7)
    assert np.array_equal(wave, again)

    metrics = verify_onnx_parity(
        model, config, tmp_path, tokens=tokens, prosody=prosody, voice=0, seed=7, benchmark_runs=2
    )
    assert metrics["durations_match"]
    assert metrics["finite"]
    assert metrics["samples"] == wave.size
    assert metrics["max_abs_diff"] < 5e-3
    assert metrics["corr"] > 0.999
    assert metrics["f0_max_abs_diff"] < 1e-2
    assert metrics["voicing_mismatch"] == 0.0
    assert metrics["rtf"] > 0 and np.isfinite(metrics["rtf"])
    assert metrics["onnx_seconds"] > 0 and metrics["audio_seconds"] > 0
    assert metrics["torch_rtf"] is not None and metrics["torch_rtf"] > 0


def test_dynamic_lengths_and_multi_voice(tmp_path):
    model, config = make_model()
    assert len(config.voices) >= 2
    short_tokens, short_prosody = token_sequence(model, 4)
    long_tokens, long_prosody = token_sequence(model, 20)
    export_onnx(model, config, tmp_path)
    synth = OnnxChibiSynthesizer(tmp_path)

    short = synth.synthesize(short_tokens, short_prosody, 0, seed=2)
    long = synth.synthesize(long_tokens, long_prosody, 0, seed=2)
    assert short.size < long.size
    assert short.size % config.hop == 0 and long.size % config.hop == 0
    assert np.isfinite(short).all() and np.isfinite(long).all()

    first_name, second_name = config.voices[0], config.voices[1]
    first = synth.synthesize(long_tokens, long_prosody, first_name, seed=3)
    second = synth.synthesize(long_tokens, long_prosody, second_name, seed=3)
    by_id = synth.synthesize(long_tokens, long_prosody, 1, seed=3)
    assert first.size == second.size == long.size
    assert np.isfinite(first).all() and np.isfinite(second).all()
    assert np.array_equal(second, by_id)
    assert not np.array_equal(first, second)

    for tokens, prosody, voice in (
        (short_tokens, short_prosody, 0),
        (long_tokens, long_prosody, 1),
        (long_tokens, long_prosody, second_name),
    ):
        metrics = verify_onnx_parity(
            model, config, tmp_path, tokens=tokens, prosody=prosody, voice=voice, seed=3, benchmark_runs=1
        )
        assert metrics["durations_match"]
        assert metrics["finite"]
        assert metrics["max_abs_diff"] < 5e-3
        assert metrics["corr"] > 0.999
        assert metrics["voicing_mismatch"] == 0.0


def test_dynamic_onnx_session_contracts(tmp_path):
    model, config = make_model()
    tokens, prosody = token_sequence(model, 6)
    export_onnx(model, config, tmp_path)
    onnxruntime = pytest.importorskip("onnxruntime")
    stage1 = onnxruntime.InferenceSession(str(tmp_path / STAGE1_FILE), providers=["CPUExecutionProvider"])
    stage2 = onnxruntime.InferenceSession(str(tmp_path / STAGE2_FILE), providers=["CPUExecutionProvider"])
    assert [item.name for item in stage1.get_inputs()] == ["tokens", "prosody", "voice_id"]
    assert [item.name for item in stage1.get_outputs()] == ["encoded", "durations"]
    assert [item.name for item in stage2.get_inputs()] == [
        "frame_hidden", "voice_id", "vowel_mask", "noise", "harmonic_phase", "pitch_shift", "pitch_range"
    ]
    assert [item.name for item in stage2.get_outputs()] == ["audio", "f0", "voicing"]

    shapes = []
    for length in (4, 12):
        t, p = token_sequence(model, length)
        encoded, durations = stage1.run(None, {"tokens": t, "prosody": p, "voice_id": np.array([0], np.int64)})
        assert encoded.shape == (1, length, config.channels)
        assert durations.shape == (1, length)
        frames = int(durations.sum())
        shapes.append(frames)
    assert shapes[0] != shapes[1]


def test_phase_noise_pitch_range_and_voice_differences(tmp_path):
    config = small_config(phase_noise=(1.0, 0.0))
    model, config = make_model(config)
    tokens, prosody = token_sequence(model, 10)
    export_onnx(model, config, tmp_path)
    synth = OnnxChibiSynthesizer(tmp_path)
    first, second = config.voices[0], config.voices[1]

    # Voice 0 has phase noise; voice 1 has none (zeros are passed as a zero phase field).
    noisy = synth.synthesize(tokens, prosody, 0, seed=4)
    plain = synth.synthesize(tokens, prosody, 0, seed=4, phase_noise=0.0)
    no_noise = synth.synthesize(tokens, prosody, 1, seed=4)
    no_noise_zeros = synth.synthesize(tokens, prosody, 1, seed=4, harmonic_phase=np.zeros(
        (1, synth.hop // synth.synth_hop * int(no_noise.size // synth.hop) + 3, synth.synth_fft // 2 + 1),
        dtype=np.float32,
    ))
    assert not np.array_equal(noisy, plain)
    assert np.array_equal(no_noise, no_noise_zeros)

    for voice, pitch_range in ((first, 1.0), (second, 1.0), (first, 0.5)):
        metrics = verify_onnx_parity(
            model, config, tmp_path, tokens=tokens, prosody=prosody, voice=voice,
            seed=4, pitch_range=pitch_range, benchmark_runs=1,
        )
        assert metrics["durations_match"] and metrics["finite"]
        assert metrics["max_abs_diff"] < 5e-3
        assert metrics["corr"] > 0.999


def test_checksum_tampering_is_rejected(tmp_path):
    model, config = make_model()
    export_onnx(model, config, tmp_path)
    path = tmp_path / STAGE1_FILE
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256"):
        OnnxChibiSynthesizer(tmp_path)


# ---------------------------------------------------------------------------------------------------------------------
# optional int8 quantization and CLI


def test_int8_quantization_when_onnxruntime_available(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    model, config = make_model()
    tokens, prosody = token_sequence(model, 8)
    manifest = export_onnx(model, config, tmp_path, quantize_int8=True)
    int8_manifest = manifest["quantization"]
    assert int8_manifest["int8"] is True
    onnx = pytest.importorskip("onnx")
    for stage_key, filename in int8_manifest["files"].items():
        path = tmp_path / filename
        assert path.is_file() and path.stat().st_size > 0
        assert filename in manifest["files"]
        assert manifest["files"][filename]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert filename in manifest["stages"][stage_key].values()
        loaded = onnx.load(str(path))
        onnx.checker.check_model(loaded)
        # ORT 1.22 has no ConvInteger kernel for the depthwise Conv1d layers; quantize linear ops only.
        assert "ConvInteger" not in {node.op_type for node in loaded.graph.node}

    fp32 = OnnxChibiSynthesizer(tmp_path)
    int8 = OnnxChibiSynthesizer(tmp_path, quantized=True)
    wave_fp32 = fp32.synthesize(tokens, prosody, 0, seed=5)
    result = int8.synthesize(tokens, prosody, 0, seed=5, return_stages=True)
    assert result["wave"].dtype == np.float32 and result["wave"].shape == wave_fp32.shape
    assert np.isfinite(result["wave"]).all()
    assert float(np.abs(result["wave"]).max()) > 1e-3
    fp32_stages = fp32.synthesize(tokens, prosody, 0, seed=5, return_stages=True)
    assert np.array_equal(result["durations"], fp32_stages["durations"])
    # Dynamic int8 perturbs f0 slightly and therefore shifts pulse phase, but prosody stays close.
    assert np.corrcoef(result["f0"].ravel(), fp32_stages["f0"].ravel())[0, 1] > 0.99


def test_missing_quantization_dependency_is_a_clear_error(tmp_path, monkeypatch):
    model, config = make_model()

    def missing():
        raise ImportError("int8 quantization needs onnxruntime and onnx; install them with `pip install onnxruntime onnx`")

    monkeypatch.setattr(export_module, "_import_quantization", missing)
    with pytest.raises(ImportError, match="int8 quantization needs onnxruntime and onnx"):
        export_onnx(model, config, tmp_path, quantize_int8=True)


def test_cli_exports_checkpoint_folder_and_training_state(tmp_path):
    model, config = make_model()
    checkpoint_dir = tmp_path / "checkpoint"
    save(checkpoint_dir, model, IDENTITY, 42)

    out_dir = tmp_path / "from_folder"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--checkpoint", str(checkpoint_dir), "--output", str(out_dir), "--verify"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "parity ok" in completed.stdout and "max_abs_diff" in completed.stdout
    assert (out_dir / MANIFEST_FILE).is_file() and (out_dir / STAGE1_FILE).is_file()
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["architecture_version"] == 1
    assert manifest["files"][STAGE1_FILE]["sha256"] == hashlib.sha256((out_dir / STAGE1_FILE).read_bytes()).hexdigest()

    # A training state (last.pt) carries its Config and model.* weights.
    state_path = tmp_path / "last.pt"
    torch.save({
        "format": 1,
        "config": config.to_dict(),
        "system": {"model." + name: tensor for name, tensor in model.state_dict().items()},
        "identity": {key: IDENTITY[key] for key in ("name", "version", "license", "data")},
        "step": 7,
    }, state_path)
    out_pt = tmp_path / "from_pt"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--checkpoint", str(state_path), "--output", str(out_pt), "--int4"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (out_pt / MANIFEST_FILE).is_file()
    assert (out_pt / export_module.INT4_BIN_FILE).is_file()
    assert (out_pt / export_module.INT4_METADATA_FILE).is_file()
    assert "int4:" in completed.stdout


def test_cli_quantize_int8_verify_ok(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    model, config = make_model()
    checkpoint_dir = tmp_path / "checkpoint"
    save(checkpoint_dir, model, IDENTITY, 3)
    out_dir = tmp_path / "out"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--checkpoint", str(checkpoint_dir), "--output", str(out_dir),
         "--quantize-int8", "--verify"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "parity ok" in completed.stdout
    assert (out_dir / (Path(STAGE1_FILE).stem + ".int8.onnx")).is_file()
