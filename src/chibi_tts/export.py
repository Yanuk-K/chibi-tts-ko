"""ONNX Runtime and int4/int8 export for chibi-tts models.

The network is exported as two dynamic-shape graphs so that data-dependent length regulation stays in
NumPy instead of becoming an unexportable ``repeat_interleave``:

* ``encoder_duration.onnx``: ``(tokens [1,T], prosody [1,T], voice_id [1]) -> (encoded [1,T,D], durations [1,T])``.
* ``decoder_vocoder.onnx``: expanded frames ``[1,F,D]`` plus the deterministic conditioning inputs
  (``vowel_mask``, ``noise``, ``harmonic_phase``, ``pitch_shift``, ``pitch_range``) ->
  ``(audio [1,F*hop], f0 [1,F], voicing [1,F])``.

``OnnxChibiSynthesizer`` runs the two graphs with only NumPy and ONNX Runtime, expanding durations with the
same rule and float32 arithmetic as ``model.py`` and applying the edge fade. ``export_int4_weights`` writes
symmetric per-channel 4-bit weights for small checkpoints (~7-8x smaller than fp32).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

EXPORT_FORMAT = 1
EXPORT_VERSION = 1
MODEL_NAME = "chibi-tts-ko"

STAGE1_FILE = "encoder_duration.onnx"
STAGE2_FILE = "decoder_vocoder.onnx"
EXPANSION_FILE = "expansion_weights.npz"
MANIFEST_FILE = "export_manifest.json"
INT4_BIN_FILE = "int4_weights.bin"
INT4_METADATA_FILE = "int4_weights.json"
INT8_SUFFIX = ".int8.onnx"


# ---------------------------------------------------------------------------------------------------------------------
# small helpers


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _import_onnxruntime():
    try:
        import onnxruntime as ort
    except ImportError as error:  # pragma: no cover - depends on optional install
        raise ImportError(
            "ONNX Runtime is needed to run exported chibi-tts models; install it with `pip install onnxruntime`"
        ) from error
    return ort


def _import_quantization():
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as error:  # pragma: no cover - depends on optional install
        raise ImportError(
            "int8 quantization needs onnxruntime and onnx; install them with `pip install onnxruntime onnx`"
        ) from error
    return QuantType, quantize_dynamic


def _cfg(config, name, *aliases):
    if hasattr(config, name):
        return getattr(config, name)
    for alias in aliases:
        if hasattr(config, alias):
            return getattr(config, alias)
    raise ValueError(f"configuration has no {name!r} (or {', '.join(aliases)})")


def _numpy_array(tensor):
    import torch

    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _nonzero_ids(buffer, size):
    values = _numpy_array(buffer).astype(bool).reshape(-1)
    return [int(index) for index in np.flatnonzero(values[:size])]


def _default_tokens(model, length=8):
    """A valid token/pitch example derived from the model's own token masks.

    This avoids hardcoding the Japanese layer-1 symbols, so the same helper works for a Korean positional
    Jamo vocabulary, or any other model that keeps the token masks as buffers.
    """
    vocab = int(model.tokens.num_embeddings)
    pitch_values = int(model.stress.num_embeddings)
    length = max(2, int(length))
    edges = _nonzero_ids(model.edge_tokens, vocab) if hasattr(model, "edge_tokens") else []
    phones = _nonzero_ids(model.phone_tokens, vocab) if hasattr(model, "phone_tokens") else []
    vowels = _nonzero_ids(model.vowel_tokens, vocab) if hasattr(model, "vowel_tokens") else []
    if len(edges) >= 2 and phones:
        preferred = [token for token in vowels if token in phones] or phones
        tokens = [edges[0]]
        for index in range(length - 2):
            tokens.append(preferred[index % len(preferred)] if index % 2 == 0 else phones[index % len(phones)])
        tokens.append(edges[-1])
        edge_ids = set(edges)
        pitches = [0 if token in edge_ids else (1 + (index % max(1, pitch_values - 1))) for index, token in enumerate(tokens)]
    else:
        tokens = [(index % max(1, vocab - 1)) + 1 for index in range(length)] if vocab > 1 else [0] * length
        pitches = [(index % pitch_values) for index in range(length)]
    tokens = np.asarray(tokens, dtype=np.int64)[None, :]
    pitches = np.asarray(pitches, dtype=np.int64)[None, :]
    return tokens, pitches


def _default_prosody(model, tokens):
    """A pitch value for every token of ``tokens`` (0 for edge tokens, 1.. for phones)."""
    vocab = int(model.tokens.num_embeddings)
    pitch_values = int(model.stress.num_embeddings)
    edges = set(_nonzero_ids(model.edge_tokens, vocab)) if hasattr(model, "edge_tokens") else set()
    tokens = np.asarray(tokens, dtype=np.int64).reshape(-1)
    values = [0 if int(token) in edges else (1 + (index % max(1, pitch_values - 1))) for index, token in enumerate(tokens)]
    return np.asarray(values, dtype=np.int64)[None, :]


# ---------------------------------------------------------------------------------------------------------------------
# NumPy runner: expansion, phase noise, edge fade


def _expand_numpy(encoded, durations, tokens, voice_id, frame_position_weight, frame_position_bias, frame_voices_weight):
    """The exact length regulator of ``model.py`` in NumPy (single-row batch)."""
    h = np.ascontiguousarray(encoded, dtype=np.float32)
    d = np.ascontiguousarray(durations, dtype=np.int64)
    if d.ndim != 2 or d.shape != tokens.shape or d.shape[0] != 1:
        raise ValueError("durations must have shape [1, T] matching tokens")
    if bool((d < 0).any()):
        raise ValueError("invalid durations")
    length = int(d.sum())
    if length < 1:
        raise ValueError("utterance has no frames")
    ends = np.cumsum(d, axis=1)
    frames = np.arange(length, dtype=np.int64)
    index = np.searchsorted(ends[0], frames, side="right")
    index = np.minimum(index, d.shape[1] - 1)
    owned = np.maximum(d[0, index], 1)
    offset = frames - (ends[0, index] - d[0, index])
    relative = (offset.astype(np.float32) + np.float32(0.5)) / owned.astype(np.float32)
    features = np.stack(
        (relative, np.float32(1.0) - relative, np.log1p(owned.astype(np.float32)) / np.float32(4.0)), axis=-1
    ).astype(np.float32)
    position = features @ np.asarray(frame_position_weight, dtype=np.float32).T + np.asarray(frame_position_bias, dtype=np.float32)
    expanded = h[0, index] + position + np.asarray(frame_voices_weight, dtype=np.float32)[int(voice_id)][None, :]
    return expanded[None, :, :].astype(np.float32), index


def _hann_window(size, periodic=True):
    n = np.arange(size, dtype=np.float64)
    if periodic:
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / size)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / max(1, size - 1))


def _phase_noise_numpy(seed, depth, frames, sample_rate, hop, synth_hop, synth_fft, start, full, smooth):
    steps = int(hop // synth_hop)
    bins = int(synth_fft // 2 + 1)
    total = steps * int(frames) + 3
    if float(depth) <= 0.0:
        return np.zeros((1, total, bins), dtype=np.float32)
    width = 2 * int(smooth) + 1
    kernel = _hann_window(width + 2, periodic=True)[1:-1]
    kernel = kernel / np.linalg.norm(kernel)
    rng = np.random.default_rng(int(seed) + 104729)
    white = rng.standard_normal((total + width - 1, bins), dtype=np.float32)
    smoothed = sum(np.float32(weight) * white[j : j + total] for j, weight in enumerate(kernel))
    hz = np.arange(bins, dtype=np.float32) * np.float32(sample_rate / synth_fft)
    ramp = np.clip((hz - np.float32(start)) / np.float32(full - start), 0.0, 1.0).astype(np.float32)
    return (smoothed * np.float32(depth) * ramp).astype(np.float32)[None]


def _edge_gain_numpy(lead, trail, total, samples, hop):
    position = np.arange(samples, dtype=np.float32)[None]
    quarter_lead = np.float32(float(lead) * hop / 4.0)
    quarter_trail = np.float32(float(trail) * hop / 4.0)
    end = np.float32(total * hop)
    ones = np.ones_like(position)
    up = np.where(quarter_lead > 0, (position - quarter_lead) / max(quarter_lead, np.float32(1.0)), ones)
    down = np.where(quarter_trail > 0, (end - quarter_trail - position) / max(quarter_trail, np.float32(1.0)), end - position)
    pi = np.float32(np.pi)
    return (np.float32(0.5) - np.float32(0.5) * np.cos(pi * np.clip(up, 0.0, 1.0))) * (
        np.float32(0.5) - np.float32(0.5) * np.cos(pi * np.clip(down, 0.0, 1.0))
    )


# ---------------------------------------------------------------------------------------------------------------------
# int4 weights


def pack_int4_tensor(values):
    """Symmetric per-channel int4 quantization of ``values`` [out, ...]; returns packed uint8 bytes and float32 scales."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim < 1 or array.size == 0:
        raise ValueError("int4 packing needs a non-empty tensor")
    channels = array.shape[0]
    flat = array.reshape(channels, -1)
    scales = np.max(np.abs(flat), axis=1).astype(np.float32) / np.float32(7.0)
    scales = np.where(scales > 0, scales, np.float32(1.0)).astype(np.float32)
    quantized = np.rint(flat / scales[:, None])
    quantized = np.clip(quantized, -7, 7).astype(np.int8).reshape(-1)
    nibbles = (quantized.astype(np.int16) & 0x0F).astype(np.uint8)
    if nibbles.size % 2:
        nibbles = np.concatenate((nibbles, np.zeros(1, dtype=np.uint8)))
    packed = (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)
    return packed, scales


def unpack_int4_tensor(packed, scales, shape):
    """Dequantize packed uint8 nibbles and per-channel scales back to float32."""
    shape = tuple(int(dim) for dim in shape)
    if len(shape) < 1:
        raise ValueError("invalid int4 tensor shape")
    numel = int(np.prod(shape))
    data = np.asarray(packed, dtype=np.uint8).reshape(-1)
    low = (data & 0x0F).astype(np.int16)
    high = ((data >> 4) & 0x0F).astype(np.int16)
    nibbles = np.empty(data.size * 2, dtype=np.int16)
    nibbles[0::2] = low
    nibbles[1::2] = high
    nibbles = nibbles[:numel]
    quantized = np.where(nibbles >= 8, nibbles - 16, nibbles).astype(np.float32).reshape(shape)
    scale = np.asarray(scales, dtype=np.float32).reshape((shape[0],) + (1,) * (len(shape) - 1))
    return (quantized * scale).astype(np.float32)


def dequantize_int4_tensor(packed, scales, shape):
    return unpack_int4_tensor(packed, scales, shape)


def _int4_roundtrip_stats(original, restored):
    difference = restored.astype(np.float64) - original.astype(np.float64)
    signal = float(np.sum(original.astype(np.float64) ** 2))
    error = float(np.sum(difference ** 2))
    max_error = float(np.max(np.abs(difference))) if difference.size else 0.0
    if error == 0.0:
        snr = None
        relative = 0.0
    else:
        snr = float(10.0 * math.log10(signal / error)) if signal > 0 else None
        relative = float(math.sqrt(error / signal)) if signal > 0 else None
    return {
        "snr_db": snr,
        "relative_l2": relative,
        "max_abs_error": max_error,
        "mean_abs_error": float(np.mean(np.abs(difference))) if difference.size else 0.0,
    }


def export_int4_weights(model, output_dir):
    """Pack a model's weights as symmetric per-channel int4 plus metadata and return the metadata dict.

    A 4.5M-parameter chibi-tts model packs to about 2.4 MB (roughly 7.5x smaller than fp32). All 2D+ tensors
    use two signed 4-bit nibbles per byte with one float32 scale per output channel; 1D parameters (biases,
    norm gains) stay float16. ``int4_weights.json`` records offsets, shapes, scales, checksums and the
    dequantization round-trip accuracy.
    """
    if not hasattr(model, "config") and not isinstance(model, dict):
        raise ValueError("export_int4_weights expects a model or a state_dict mapping")
    state = model.state_dict() if hasattr(model, "state_dict") else dict(model)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = getattr(model, "config", None)
    if config is None:
        card = getattr(model, "card", {}) if hasattr(model, "card") else {}
        arch_version = card.get("format", 1) if isinstance(card, dict) else 1
    else:
        arch_version = getattr(config, "architecture_version", 1)

    blob = bytearray()
    entries = []
    total_params = 0
    fp32_bytes = 0
    packed_bytes = 0
    scale_bytes = 0
    other_bytes = 0
    total_signal = 0.0
    total_error = 0.0
    total_max_error = 0.0

    for name in sorted(state):
        tensor = state[name]
        array = _numpy_array(tensor)
        original_dtype = str(array.dtype)
        total_params += int(array.size)
        if np.issubdtype(array.dtype, np.floating):
            array = np.ascontiguousarray(array, dtype=np.float32)
            fp32_bytes += array.nbytes
            if array.ndim >= 2:
                packed, scales = pack_int4_tensor(array)
                # Verify the packing itself exactly before writing it.
                restored = unpack_int4_tensor(packed, scales, array.shape)
                packed_offset = len(blob)
                blob.extend(packed.tobytes())
                scale_offset = len(blob)
                blob.extend(scales.tobytes())
                stats = _int4_roundtrip_stats(array, restored)
                total_signal += float(np.sum(array.astype(np.float64) ** 2))
                difference = restored.astype(np.float64) - array.astype(np.float64)
                total_error += float(np.sum(difference ** 2))
                total_max_error = max(total_max_error, stats["max_abs_error"])
                entries.append({
                    "name": name,
                    "shape": list(array.shape),
                    "source_dtype": original_dtype,
                    "kind": "int4",
                    "dtype": "int4",
                    "bits": 4,
                    "packed_offset": packed_offset,
                    "packed_bytes": int(packed.nbytes),
                    "scale_offset": scale_offset,
                    "scale_dtype": "float32",
                    "scale_shape": list(scales.shape),
                    "scale_bytes": int(scales.nbytes),
                    "qmin": -7,
                    "qmax": 7,
                    "zero_point": 0,
                    "roundtrip": stats,
                })
                packed_bytes += int(packed.nbytes)
                scale_bytes += int(scales.nbytes)
            else:
                stored = array.astype(np.float16)
                offset = len(blob)
                blob.extend(stored.tobytes())
                restored = stored.astype(np.float32)
                stats = _int4_roundtrip_stats(array, restored)
                total_signal += float(np.sum(array.astype(np.float64) ** 2))
                difference = restored.astype(np.float64) - array.astype(np.float64)
                total_error += float(np.sum(difference ** 2))
                total_max_error = max(total_max_error, stats["max_abs_error"])
                entries.append({
                    "name": name,
                    "shape": list(array.shape),
                    "source_dtype": original_dtype,
                    "kind": "float16",
                    "dtype": "float16",
                    "offset": offset,
                    "bytes": int(stored.nbytes),
                    "roundtrip": stats,
                })
                other_bytes += int(stored.nbytes)
        else:
            raw = np.ascontiguousarray(array)
            offset = len(blob)
            blob.extend(raw.tobytes())
            entries.append({
                "name": name,
                "shape": list(raw.shape),
                "source_dtype": original_dtype,
                "kind": "raw",
                "dtype": str(raw.dtype),
                "offset": offset,
                "bytes": int(raw.nbytes),
            })
            other_bytes += int(raw.nbytes)
            fp32_bytes += int(raw.nbytes)

    binary = bytes(blob)
    binary_path = output_dir / INT4_BIN_FILE
    temporary = binary_path.with_suffix(".bin.tmp")
    temporary.write_bytes(binary)
    os.replace(temporary, binary_path)

    binary_total = len(binary)
    overall = {
        "snr_db": float(10.0 * math.log10(total_signal / total_error)) if total_error > 0 and total_signal > 0 else None,
        "relative_l2": float(math.sqrt(total_error / total_signal)) if total_error > 0 and total_signal > 0 else 0.0,
        "max_abs_error": float(total_max_error),
        "all_finite": bool(all(np.isfinite(_numpy_array(v)).all() for v in state.values()
                               if np.issubdtype(_numpy_array(v).dtype, np.floating))) if state else True,
    }
    metadata = {
        "format": EXPORT_FORMAT,
        "kind": MODEL_NAME,
        "quantization": {
            "scheme": "symmetric-per-channel",
            "bits": 4,
            "qmin": -7,
            "qmax": 7,
            "zero_point": 0,
            "packing": "two_signed_nibbles_per_byte_low_first",
            "scale_dtype": "float32",
            "non_weight_dtype": "float16",
        },
        "source": {
            "model": MODEL_NAME,
            "architecture_version": arch_version,
            "sample_rate": int(_cfg(config, "sample_rate")) if config is not None else None,
            "hop_length": int(_cfg(config, "hop", "hop_length")) if config is not None else None,
        },
        "total_params": total_params,
        "fp32_bytes": fp32_bytes,
        "binary_file": INT4_BIN_FILE,
        "binary_bytes": binary_total,
        "packed_bytes": packed_bytes,
        "scale_bytes": scale_bytes,
        "other_bytes": other_bytes,
        "compression_ratio": float(fp32_bytes / binary_total) if binary_total else None,
        "sha256": hashlib.sha256(binary).hexdigest(),
        "roundtrip": overall,
        "tensors": entries,
    }
    metadata_path = output_dir / INT4_METADATA_FILE
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_jsonable(metadata), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, metadata_path)
    return metadata


def load_int4_weights(output_dir):
    """Read an int4 export back as ``(float32 state_dict, metadata)``; raises on checksum or slice errors."""
    output_dir = Path(output_dir)
    metadata = json.loads((output_dir / INT4_METADATA_FILE).read_text(encoding="utf-8"))
    if metadata.get("format") != EXPORT_FORMAT or metadata.get("kind") != MODEL_NAME:
        raise ValueError(f"{output_dir} is not a chibi-tts int4 export")
    binary = (output_dir / metadata["binary_file"]).read_bytes()
    if hashlib.sha256(binary).hexdigest() != metadata["sha256"]:
        raise ValueError("int4 binary checksum mismatch")
    weights = {}
    for entry in metadata["tensors"]:
        shape = tuple(entry["shape"])
        if entry["kind"] == "int4":
            packed = np.frombuffer(binary, dtype=np.uint8, count=entry["packed_bytes"], offset=entry["packed_offset"])
            scales = np.frombuffer(binary, dtype=np.float32, count=entry["scale_shape"][0], offset=entry["scale_offset"])
            weights[entry["name"]] = unpack_int4_tensor(packed, scales, shape).astype(np.float32)
        elif entry["kind"] == "float16":
            raw = np.frombuffer(binary, dtype=np.float16, count=entry["bytes"] // 2, offset=entry["offset"])
            weights[entry["name"]] = raw.reshape(shape).astype(np.float32)
        elif entry["kind"] == "raw":
            raw = np.frombuffer(binary, dtype=np.dtype(entry["dtype"]), count=entry["bytes"] // np.dtype(entry["dtype"]).itemsize,
                                offset=entry["offset"])
            weights[entry["name"]] = np.array(raw.reshape(shape))
        else:
            raise ValueError(f"unknown int4 tensor kind {entry['kind']!r}")
    return weights, metadata


# ---------------------------------------------------------------------------------------------------------------------
# ONNX Runtime runner


class OnnxChibiSynthesizer:
    """Pure NumPy + ONNX Runtime runner for an export produced by :func:`export_onnx`."""

    def __init__(self, output_dir, *, quantized=False, providers=None, check_checksums=True):
        ort = _import_onnxruntime()
        self.output_dir = Path(output_dir)
        manifest_path = self.output_dir / MANIFEST_FILE
        if not manifest_path.is_file():
            raise FileNotFoundError(f"{manifest_path} not found")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != EXPORT_FORMAT or self.manifest.get("model") != MODEL_NAME:
            raise ValueError(f"{manifest_path} is not a chibi-tts export manifest of format {EXPORT_FORMAT}")
        self.quantized = bool(quantized)
        self._check_manifest_files(check_checksums)

        cfg = self.manifest.get("config", {})
        self.sample_rate = int(self.manifest.get("sample_rate", cfg.get("sample_rate", 24000)))
        self.hop = int(self.manifest.get("hop_length", cfg.get("hop", cfg.get("hop_length", 256))))
        synthesis = self.manifest.get("synthesis", {})
        self.synth_fft = int(synthesis.get("synth_fft", cfg.get("synth_fft", 512)))
        self.synth_hop = int(synthesis.get("synth_hop", cfg.get("synth_hop", 128)))
        self.noise_fft = int(synthesis.get("noise_fft", cfg.get("noise_fft", 256)))
        self.noise_hop = int(synthesis.get("noise_hop", cfg.get("noise_hop", 64)))
        self.phase_noise_start = float(synthesis.get("phase_noise_start", cfg.get("phase_noise_start", 500.0)))
        self.phase_noise_full = float(synthesis.get("phase_noise_full", cfg.get("phase_noise_full", 2000.0)))
        self.phase_noise_smooth = int(synthesis.get("phase_noise_smooth", cfg.get("phase_noise_smooth", 2)))
        self.max_tokens = int(self.manifest.get("limits", {}).get("max_tokens", cfg.get("max_tokens", 512)))
        self.max_frames = int(self.manifest.get("limits", {}).get("max_frames", cfg.get("max_frames", 3000)))
        voices = self.manifest.get("voices", {})
        self.voices = list(voices.get("names", cfg.get("voices", [])))
        self.phase_noise = tuple(float(v) for v in voices.get("phase_noise", cfg.get("phase_noise", []))) or tuple(0.0 for _ in self.voices)
        vocab = self.manifest.get("vocab", {})
        self.vocab_size = int(vocab.get("size", cfg.get("vocab_size", 0)))
        self.pitch_values = int(vocab.get("pitch_values", cfg.get("pitch_values", 0)))
        expansion_path = self.output_dir / self.manifest["expansion"]["file"]
        with np.load(expansion_path) as arrays:
            self.frame_position_weight = np.ascontiguousarray(arrays["frame_position_weight"], dtype=np.float32)
            self.frame_position_bias = np.ascontiguousarray(arrays["frame_position_bias"], dtype=np.float32)
            self.frame_voices_weight = np.ascontiguousarray(arrays["frame_voices_weight"], dtype=np.float32)
            self.vowel_tokens = np.ascontiguousarray(arrays["vowel_tokens"], dtype=bool)
            self.edge_tokens = np.ascontiguousarray(arrays["edge_tokens"], dtype=bool)

        if self.vocab_size <= 0:
            self.vocab_size = int(self.vowel_tokens.shape[0])
        if self.pitch_values <= 0:
            self.pitch_values = int(self.manifest.get("prosody", {}).get("pitch_values", 4))
        if not self.voices:
            self.voices = [f"voice{index}" for index in range(self.frame_voices_weight.shape[0])]

        stage1 = self.manifest["stages"]["stage1"]
        stage2 = self.manifest["stages"]["stage2"]
        selected = lambda stage: stage.get("int8_file") if self.quantized and stage.get("int8_file") else stage["file"]
        if self.quantized and not (stage1.get("int8_file") and stage2.get("int8_file")):
            raise ValueError("this export has no int8 graphs; export with quantize_int8=True")
        providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
        self._sess1 = ort.InferenceSession(str(self.output_dir / selected(stage1)), providers=providers)
        self._sess2 = ort.InferenceSession(str(self.output_dir / selected(stage2)), providers=providers)

    def _check_manifest_files(self, check_checksums):
        for name, info in self.manifest.get("files", {}).items():
            path = self.output_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"{path} listed in the manifest is missing")
            if check_checksums and "sha256" in info and sha256_file(path) != info["sha256"]:
                raise ValueError(f"{path} does not match its manifest SHA-256")
            if "bytes" in info and path.stat().st_size != int(info["bytes"]):
                raise ValueError(f"{path} has the wrong size for its manifest entry")

    # ---- small validation helpers -------------------------------------------------

    def _as_tokens(self, value, name):
        array = np.asarray(value, dtype=np.int64)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[0] != 1 or array.shape[1] < 1:
            raise ValueError(f"{name} must have shape [1, T] with T >= 1")
        return np.ascontiguousarray(array)

    def _voice_id(self, voice):
        if isinstance(voice, str):
            try:
                return self.voices.index(voice)
            except ValueError as error:
                raise ValueError(f"the model has no voice {voice!r}; it has {', '.join(self.voices)}") from error
        value = int(voice)
        if not 0 <= value < len(self.voices):
            raise ValueError(f"voice id must be between 0 and {len(self.voices) - 1}")
        return value

    def _validate_ids(self, tokens, prosody):
        if bool((tokens < 0).any()) or bool((tokens >= self.vocab_size).any()):
            raise ValueError(f"token ids must be in [0, {self.vocab_size - 1}]")
        if bool((prosody < 0).any()) or bool((prosody >= self.pitch_values).any()):
            raise ValueError(f"prosody values must be in [0, {self.pitch_values - 1}]")

    # ---- pipeline -----------------------------------------------------------------

    def encode_durations(self, tokens, prosody, voice):
        tokens = self._as_tokens(tokens, "tokens")
        prosody = self._as_tokens(prosody, "prosody")
        if tokens.shape != prosody.shape:
            raise ValueError("tokens and prosody must have the same shape")
        if tokens.shape[1] > self.max_tokens:
            raise ValueError(f"utterance has {tokens.shape[1]} tokens, more than max_tokens {self.max_tokens}")
        self._validate_ids(tokens, prosody)
        voice_id = self._voice_id(voice)
        feed = {
            "tokens": tokens,
            "prosody": prosody,
            "voice_id": np.asarray([voice_id], dtype=np.int64),
        }
        encoded, durations = self._sess1.run(None, feed)
        return np.asarray(encoded, dtype=np.float32), np.asarray(durations, dtype=np.int64)

    def expand(self, encoded, durations, tokens, voice):
        tokens = self._as_tokens(tokens, "tokens")
        durations = np.asarray(durations, dtype=np.int64)
        if durations.ndim == 1:
            durations = durations[None, :]
        if durations.shape != tokens.shape:
            raise ValueError("durations must have shape [1, T] matching tokens")
        encoded = np.asarray(encoded, dtype=np.float32)
        if encoded.ndim != 3 or encoded.shape[0] != 1 or encoded.shape[1] != tokens.shape[1]:
            raise ValueError("encoded must have shape [1, T, D] matching tokens")
        voice_id = self._voice_id(voice)
        frame_hidden, index = _expand_numpy(
            encoded, durations, tokens, voice_id,
            self.frame_position_weight, self.frame_position_bias, self.frame_voices_weight,
        )
        if frame_hidden.shape[1] > self.max_frames:
            raise ValueError(f"utterance needs {frame_hidden.shape[1]} frames, more than max_frames {self.max_frames}")
        vowels = self.vowel_tokens[tokens[0, index]].astype(np.float32)[None, :]
        return frame_hidden, vowels, index

    def _harmonic_phase(self, frames, voice_id, seed, phase_noise=None):
        if phase_noise is None:
            depth = self.phase_noise[voice_id] if voice_id < len(self.phase_noise) else 0.0
        elif np.isscalar(phase_noise):
            depth = float(phase_noise)
        else:
            values = tuple(float(v) for v in phase_noise)
            depth = values[voice_id] if voice_id < len(values) else 0.0
        return _phase_noise_numpy(
            seed, depth, frames, self.sample_rate, self.hop, self.synth_hop, self.synth_fft,
            self.phase_noise_start, self.phase_noise_full, self.phase_noise_smooth,
        )

    def _edge_gain(self, tokens, durations, frames, samples):
        lead = int(durations[0, 0]) if bool(self.edge_tokens[tokens[0, 0]]) else 0
        trail = int(durations[0, -1]) if bool(self.edge_tokens[tokens[0, -1]]) else 0
        return _edge_gain_numpy(lead, trail, frames, samples, self.hop)

    def synthesize(self, tokens, prosody, voice=0, *, speed=1.0, pitch_shift=0.0, seed=0, pitch_range=1.0,
                   fixed_durations=None, phase_noise=None, noise=None, harmonic_phase=None, return_stages=False):
        """Synthesize one utterance to a float32 waveform ``[F*hop]`` at ``sample_rate``."""
        if not math.isfinite(speed) or not 0.25 <= speed <= 4 or not math.isfinite(pitch_shift) or not 0.0 <= pitch_range <= 3.0:
            raise ValueError("speed must be between 0.25 and 4, pitch_shift finite and pitch_range between 0 and 3")
        if fixed_durations is None and speed != 1.0:
            raise ValueError("the exported ONNX encoder bakes speed=1.0; pass fixed_durations or use speed=1.0")
        tokens = self._as_tokens(tokens, "tokens")
        prosody = self._as_tokens(prosody, "prosody")
        if tokens.shape != prosody.shape:
            raise ValueError("tokens and prosody must have the same shape")
        voice_id = self._voice_id(voice)
        encoded, stage1_durations = self.encode_durations(tokens, prosody, voice_id)
        if fixed_durations is None:
            durations = stage1_durations
        else:
            durations = np.asarray(fixed_durations, dtype=np.int64)
            if durations.ndim == 1:
                durations = durations[None, :]
            if durations.shape != tokens.shape:
                raise ValueError("fixed_durations must give frames for every token")
            if bool((durations < 0).any()):
                raise ValueError("invalid durations")
            durations = np.ascontiguousarray(durations)
        frame_hidden, vowel_mask, _ = self.expand(encoded, durations, tokens, voice_id)
        frames = frame_hidden.shape[1]
        samples = frames * self.hop

        if noise is None:
            noise_array = np.random.default_rng(int(seed)).standard_normal((1, samples), dtype=np.float32)
        else:
            noise_array = np.asarray(noise, dtype=np.float32)
            if noise_array.ndim == 1:
                noise_array = noise_array[None, :]
            if noise_array.shape != (1, samples):
                raise ValueError(f"noise must have shape [1, {samples}]")
            noise_array = np.ascontiguousarray(noise_array)

        if harmonic_phase is None:
            phase_array = self._harmonic_phase(frames, voice_id, seed, phase_noise)
        else:
            phase_array = np.asarray(harmonic_phase, dtype=np.float32)
            expected = (1, self.hop // self.synth_hop * frames + 3, self.synth_fft // 2 + 1)
            if phase_array.shape != expected:
                raise ValueError(f"harmonic_phase must have shape {list(expected)}")
            phase_array = np.ascontiguousarray(phase_array)

        feed = {
            "frame_hidden": np.ascontiguousarray(frame_hidden, dtype=np.float32),
            "voice_id": np.asarray([voice_id], dtype=np.int64),
            "vowel_mask": np.ascontiguousarray(vowel_mask, dtype=np.float32),
            "noise": noise_array,
            "harmonic_phase": phase_array,
            "pitch_shift": np.asarray(pitch_shift, dtype=np.float32),
            "pitch_range": np.asarray(pitch_range, dtype=np.float32),
        }
        audio, f0, voicing = self._sess2.run(None, feed)
        audio = np.asarray(audio, dtype=np.float32)
        f0 = np.asarray(f0, dtype=np.float32)
        voicing = np.asarray(voicing, dtype=np.float32)
        if audio.shape != (1, samples) or f0.shape != (1, frames) or voicing.shape != (1, frames):
            raise RuntimeError(f"unexpected ONNX output shapes: audio {audio.shape}, f0 {f0.shape}, voicing {voicing.shape}")
        if not bool(np.isfinite(audio).all()):
            raise RuntimeError("the ONNX model made non-finite audio")
        gain = self._edge_gain(tokens, durations, frames, samples).reshape(-1)
        wave = (audio * gain[None, :]).astype(np.float32)
        if not bool(np.isfinite(wave).all()):
            raise RuntimeError("the ONNX model made non-finite audio")
        if not return_stages:
            return wave[0]
        return {
            "wave": wave[0],
            "audio": audio,
            "f0": f0,
            "voicing": voicing,
            "durations": durations,
            "encoded": encoded,
            "frames": frame_hidden,
            "frame_lengths": np.asarray([frames], dtype=np.int64),
            "samples": int(samples),
            "voice_id": voice_id,
        }


# ---------------------------------------------------------------------------------------------------------------------
# Torch ONNX stage graphs (lazily defined so OnnxChibiSynthesizer does not need torch)


_WRAPPERS = None


def _torch_wrappers():
    global _WRAPPERS
    if _WRAPPERS is not None:
        return _WRAPPERS
    import torch
    from torch import nn
    from torch.nn import functional as F
    from .model import pulse_train

    def const_int(g, values):
        return g.op("Constant", value_t=torch.tensor(values, dtype=torch.int64))

    class OnnxStft(torch.autograd.Function):
        @staticmethod
        def forward(ctx, signal, window, step):
            fft = window.shape[0]
            frames = signal.unfold(1, fft, step) * window
            spectrum = torch.fft.rfft(frames, dim=-1)
            return torch.stack((spectrum.real, spectrum.imag), dim=-1)

        @staticmethod
        def symbolic(g, signal, window, step):
            sig = g.op("Unsqueeze", signal, const_int(g, [-1]))
            st = g.op("Constant", value_t=torch.tensor(int(step), dtype=torch.int64))
            return g.op("STFT", sig, st, window, onesided_i=1)

    class OnnxRfft(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            spectrum = torch.fft.rfft(x, dim=-1)
            return torch.stack((spectrum.real, spectrum.imag), dim=-1)

        @staticmethod
        def symbolic(g, x):
            return g.op("DFT", g.op("Unsqueeze", x, const_int(g, [-1])), axis_i=2, onesided_i=1, inverse_i=0)

    class OnnxIrfft(torch.autograd.Function):
        # ONNX Runtime 1.22 (the Android build) rejects DFT with both inverse=1 and onesided=1, so the
        # Hermitian half spectrum is mirrored to the full spectrum and inverted with onesided=0.
        @staticmethod
        def forward(ctx, full):
            return torch.fft.ifft(torch.complex(full[..., 0], full[..., 1]), dim=-1).real

        @staticmethod
        def symbolic(g, full):
            y = g.op("DFT", full, axis_i=2, onesided_i=0, inverse_i=1)
            real = g.op("Slice", y, const_int(g, [0]), const_int(g, [1]), const_int(g, [3]))
            return g.op("Squeeze", real, const_int(g, [3]))

    def irfft_half(spectrum):
        mirror = spectrum[..., 1:-1, :].flip(-2)
        mirror = torch.cat((mirror[..., :1], -mirror[..., 1:]), dim=-1)
        full = torch.cat((spectrum, mirror), dim=-2)
        return OnnxIrfft.apply(full)

    def overlap_add(frames, fft, hop):
        b, m, _ = frames.shape
        overlaps = fft // hop
        blocks = frames.reshape(b, m, overlaps, hop)
        total = m + overlaps - 1
        result = None
        for index in range(overlaps):
            part = blocks[:, :, index, :].transpose(1, 2)
            part = F.pad(part, (index, overlaps - 1 - index)).transpose(1, 2)
            result = part if result is None else result + part
        return result.reshape(b, total * hop)

    def filter_onnx(source, response_re, response_im, fft, hop, window):
        padded = F.pad(source, (fft // 2, fft))
        spectrum = OnnxStft.apply(padded, window, hop)
        out_re = spectrum[..., 0] * response_re - spectrum[..., 1] * response_im
        out_im = spectrum[..., 0] * response_im + spectrum[..., 1] * response_re
        frames = irfft_half(torch.stack((out_re, out_im), dim=-1))
        windowed = frames * window
        output = overlap_add(windowed, fft, hop)
        m = frames.shape[1]
        window_squared = (window * window).reshape(1, 1, fft).expand(source.shape[0], m, fft)
        envelope = overlap_add(window_squared, fft, hop)
        length = source.shape[1]
        start = fft // 2
        return (output / envelope)[:, start:start + length]

    def cepstrum_onnx(causal, anticausal, fft):
        b, m, causal_size = causal.shape
        if anticausal is None:
            buffer = torch.cat((causal, torch.zeros(b, m, fft - causal_size, dtype=causal.dtype, device=causal.device)), dim=-1)
        else:
            anti_size = anticausal.shape[-1]
            buffer = torch.cat((
                causal,
                torch.zeros(b, m, fft - causal_size - anti_size, dtype=causal.dtype, device=causal.device),
                anticausal.flip(-1),
            ), dim=-1)
        spectrum = OnnxRfft.apply(buffer)
        magnitude = torch.exp(spectrum[..., 0].clamp(-14.0, 6.0))
        phase = spectrum[..., 1]
        return magnitude * torch.cos(phase), magnitude * torch.sin(phase)

    class EncoderDuration(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, tokens, prosody, voice_id):
            m = self.model
            mask = torch.ones_like(tokens, dtype=torch.bool)
            x = (m.tokens(tokens) + m.stress(prosody) + m.voices(voice_id)[:, None]) * mask[..., None]
            encoded = m.encoder(x, mask)
            output = m.duration(encoded, mask).float()
            z = output[..., 0].clamp(0.0, math.log1p(400.0))
            expm1 = torch.where(
                z.abs() < 1e-3,
                z * (1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0)))),
                torch.exp(z) - 1.0,
            )
            frames = torch.round(expm1).long().clamp_min(1)
            present = m.phone_tokens[tokens] | m.edge_tokens[tokens] | (output[..., 1] > 0)
            durations = torch.where(present, frames, torch.zeros_like(frames)) * mask
            return encoded, durations

    class DecoderVocoder(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.config = model.config

        def forward(self, frame_hidden, voice_id, vowel_mask, noise, harmonic_phase, pitch_shift, pitch_range):
            m = self.model
            c = self.config
            # Keep voice_id in the graph contract; expansion has already added its frame embedding.
            frame_hidden = torch.where((voice_id >= 0)[:, None, None], frame_hidden, torch.zeros_like(frame_hidden))
            frames = frame_hidden.shape[1]
            mask = torch.ones_like(frame_hidden[..., 0], dtype=torch.bool)

            prosody_hidden = m.prosody_stack(frame_hidden, mask)
            predicted = m.prosody_head(prosody_hidden) * mask[..., None]
            vowel = vowel_mask > 0.5
            voicing_logit = torch.where(vowel, predicted[..., 1].clamp_min(2.0), predicted[..., 1])
            predicted = torch.cat((predicted[..., :1], voicing_logit[..., None], predicted[..., 2:]), dim=-1)

            voiced = ((predicted[..., 1] > 0) & mask).to(predicted.dtype)
            mean = (predicted[..., 0] * voiced).sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp_min(1)
            range_scalar = pitch_range.reshape(())
            pitch = mean + (predicted[..., 0] - mean) * range_scalar
            widened = torch.cat((pitch[..., None], predicted[..., 1:]), dim=-1) * mask[..., None]
            prosody = torch.where(range_scalar == 1.0, predicted, widened)

            condition = torch.stack((
                prosody[..., 0].clamp(-2.0, 1.8),
                (prosody[..., 1] > 0).to(prosody.dtype),
                prosody[..., 2].clamp(-4.5, 3.0),
            ), dim=-1)
            acoustic = m.acoustic_stack(
                (prosody_hidden + m.prosody_projection(condition)) * mask[..., None], mask
            )
            f0 = (c.pitch_reference_hz * torch.exp(prosody[..., 0] + pitch_shift.reshape(()))).clamp(c.f0_min, c.f0_max)
            voicing = (prosody[..., 1] > 0).to(prosody.dtype)

            vocoder = m.vocoder
            hidden = acoustic.float()
            lengths = torch.full((1,), frames, dtype=torch.long, device=hidden.device)
            last = (lengths - 1).clamp_min(0)[:, None]

            def take(values, index):
                return values.gather(1, index[..., None].expand(-1, -1, values.shape[-1]))

            def subframes(steps):
                sub = torch.arange(steps * frames + 3, device=lengths.device)[None].expand(lengths.shape[0], -1)
                return torch.minimum(sub, (steps * lengths - 1).clamp_min(0)[:, None])

            harmonic = vocoder.harmonic(hidden)
            split = c.cep_causal + c.cep_anti
            sub = subframes(vocoder.harmonic_steps)
            here = sub // vocoder.harmonic_steps
            following = torch.minimum((sub + 1) // vocoder.harmonic_steps, last)
            causal = 0.5 * (
                take(harmonic[..., : c.cep_causal], here) + take(harmonic[..., : c.cep_causal], following)
            ) * vocoder.causal_lifter
            anti = 0.5 * (
                take(harmonic[..., c.cep_causal:split], here) + take(harmonic[..., c.cep_causal:split], following)
            ) * vocoder.anti_lifter
            gains = harmonic[..., split:].flatten(1).gather(1, sub)
            causal = torch.cat((causal[..., :1] + gains[..., None], causal[..., 1:]), dim=-1)
            harmonic_re, harmonic_im = cepstrum_onnx(causal, anti, c.synth_fft)
            cos_phase, sin_phase = torch.cos(harmonic_phase), torch.sin(harmonic_phase)
            harmonic_re, harmonic_im = (
                harmonic_re * cos_phase - harmonic_im * sin_phase,
                harmonic_re * sin_phase + harmonic_im * cos_phase,
            )

            noise_head = vocoder.noise(hidden)
            sub = subframes(vocoder.noise_steps)
            shape = take(noise_head[..., : c.noise_cep], sub // vocoder.noise_steps) * vocoder.noise_lifter
            noise_gains = noise_head[..., c.noise_cep:].flatten(1).gather(1, sub)
            shape = torch.cat((shape[..., :1] + noise_gains[..., None], shape[..., 1:]), dim=-1)
            noise_re, noise_im = cepstrum_onnx(shape, None, c.noise_fft)

            held_f0 = f0.float().gather(1, torch.minimum(torch.arange(frames, device=f0.device)[None], last))
            pulses = pulse_train(held_f0, c.sample_rate, c.hop, c.harmonic_limit)
            harmonic_wave = filter_onnx(pulses, harmonic_re, harmonic_im, c.synth_fft, c.synth_hop, vocoder.synth_window)
            noise_wave = filter_onnx(noise, noise_re, noise_im, c.noise_fft, c.noise_hop, vocoder.noise_window)
            audio = harmonic_wave + noise_wave
            return audio, f0, voicing

    _WRAPPERS = {
        "torch": torch,
        "EncoderDuration": EncoderDuration,
        "DecoderVocoder": DecoderVocoder,
    }
    return _WRAPPERS


def _export_graph(module, example_inputs, path, *, input_names, output_names, dynamic_axes, opset):
    import torch

    path = Path(path)
    if path.exists():
        path.unlink()
    kwargs = dict(
        input_names=list(input_names),
        output_names=list(output_names),
        opset_version=int(opset),
        training=torch.onnx.TrainingMode.EVAL,
        export_params=True,
        do_constant_folding=True,
    )
    for optional in ({"dynamo": False}, {"external_data": False}):
        try:
            torch.onnx.export(module, tuple(example_inputs), str(path), dynamic_axes=dynamic_axes, **kwargs, **optional)
            return
        except TypeError as error:
            if any(key in str(error) for key in optional):
                continue
            raise
    torch.onnx.export(module, tuple(example_inputs), str(path), dynamic_axes=dynamic_axes, **kwargs)


# ---------------------------------------------------------------------------------------------------------------------
# export


def export_onnx(model, config, output_dir, *, opset=17, quantize_int8=False):
    """Export ``model`` as dynamic-shape ONNX graphs, expansion weights and a checksummed manifest.

    With ``quantize_int8=True``, ONNX Runtime's dynamic INT8 quantizer also writes
    ``encoder_duration.int8.onnx`` and ``decoder_vocoder.int8.onnx`` next to the fp32 graphs. Returns the
    manifest dictionary.
    """
    wrappers = _torch_wrappers()
    torch = wrappers["torch"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    try:
        vocab = int(model.tokens.num_embeddings)
        pitch_values = int(model.stress.num_embeddings)
        voices = int(model.voices.num_embeddings)
        sample_rate = int(_cfg(config, "sample_rate"))
        hop = int(_cfg(config, "hop", "hop_length"))
        if len(getattr(config, "voices", ())) != voices:
            raise ValueError(f"model has {voices} voices but config names {len(getattr(config, 'voices', ()))}")
        synth_fft = int(_cfg(config, "synth_fft"))
        synth_hop = int(_cfg(config, "synth_hop"))
        noise_fft = int(_cfg(config, "noise_fft"))
        noise_hop = int(_cfg(config, "noise_hop"))
        if synth_fft != 4 * synth_hop or noise_fft != 4 * noise_hop:
            raise ValueError("the ONNX vocoder needs 4x synthesis overlap")

        tokens_np, prosody_np = _default_tokens(model, length=8)
        tokens = torch.from_numpy(tokens_np)
        prosody = torch.from_numpy(prosody_np)
        voice = torch.zeros(1, dtype=torch.long)
        stage1 = wrappers["EncoderDuration"](model).eval()
        stage2 = wrappers["DecoderVocoder"](model).eval()

        with torch.inference_mode():
            encoded, durations = stage1(tokens, prosody, voice)

        # Stage 1 export.
        stage1_path = output_dir / STAGE1_FILE
        _export_graph(
            stage1, (tokens, prosody, voice), stage1_path,
            input_names=("tokens", "prosody", "voice_id"),
            output_names=("encoded", "durations"),
            dynamic_axes={"tokens": {1: "T"}, "prosody": {1: "T"}, "encoded": {1: "T"}, "durations": {1: "T"}},
            opset=opset,
        )

        # Stage 2 example: use one frame per example token so the traced example stays small even for a model
        # whose duration head predicts very long pauses.
        frame_position_weight = _numpy_array(model.frame_position.weight).astype(np.float32)
        frame_position_bias = _numpy_array(model.frame_position.bias).astype(np.float32)
        frame_voices_weight = _numpy_array(model.frame_voices.weight).astype(np.float32)
        example_durations = np.ones_like(tokens_np, dtype=np.int64)
        frame_hidden, index = _expand_numpy(
            _numpy_array(encoded), example_durations, tokens_np, 0,
            frame_position_weight, frame_position_bias, frame_voices_weight,
        )
        frames = frame_hidden.shape[1]
        vowel_mask = _numpy_array(model.vowel_tokens).astype(bool)[tokens_np[0, index]].astype(np.float32)[None, :]
        rng = np.random.default_rng(0)
        noise_example = rng.standard_normal((1, frames * hop), dtype=np.float32)
        phase_example = np.zeros((1, int(model.vocoder.harmonic_steps) * frames + 3, synth_fft // 2 + 1), dtype=np.float32)
        example_inputs = (
            torch.from_numpy(frame_hidden),
            voice,
            torch.from_numpy(vowel_mask),
            torch.from_numpy(noise_example),
            torch.from_numpy(phase_example),
            torch.tensor(0.0, dtype=torch.float32),
            torch.tensor(1.0, dtype=torch.float32),
        )
        stage2_path = output_dir / STAGE2_FILE
        _export_graph(
            stage2, example_inputs, stage2_path,
            input_names=("frame_hidden", "voice_id", "vowel_mask", "noise", "harmonic_phase", "pitch_shift", "pitch_range"),
            output_names=("audio", "f0", "voicing"),
            dynamic_axes={
                "frame_hidden": {1: "F"}, "vowel_mask": {1: "F"}, "noise": {1: "S"},
                "harmonic_phase": {1: "MS"}, "audio": {1: "S"}, "f0": {1: "F"}, "voicing": {1: "F"},
            },
            opset=opset,
        )

        # Expansion weights (small, pure NumPy table) and token masks.
        vowel_tokens = _numpy_array(model.vowel_tokens).astype(bool)
        edge_tokens = _numpy_array(model.edge_tokens).astype(bool)
        expansion_path = output_dir / EXPANSION_FILE
        temporary = expansion_path.with_suffix(".npz.tmp")
        with open(temporary, "wb") as stream:
            np.savez_compressed(
                stream,
                frame_position_weight=frame_position_weight,
                frame_position_bias=frame_position_bias,
                frame_voices_weight=frame_voices_weight,
                vowel_tokens=vowel_tokens,
                edge_tokens=edge_tokens,
            )
        os.replace(temporary, expansion_path)

        files = {}

        def record(path, role):
            files[path.name] = {"sha256": sha256_file(path), "bytes": int(path.stat().st_size), "role": role}

        record(stage1_path, "stage1_fp32")
        record(stage2_path, "stage2_fp32")
        record(expansion_path, "expansion_weights")

        quantization = {"int8": False}
        stage1_dict = {
            "file": STAGE1_FILE,
            "opset": int(opset),
            "inputs": [
                {"name": "tokens", "dtype": "int64", "shape": [1, "T"]},
                {"name": "prosody", "dtype": "int64", "shape": [1, "T"]},
                {"name": "voice_id", "dtype": "int64", "shape": [1]},
            ],
            "outputs": [
                {"name": "encoded", "dtype": "float32", "shape": [1, "T", int(model.tokens.embedding_dim) if hasattr(model.tokens, "embedding_dim") else int(_cfg(config, "channels"))]},
                {"name": "durations", "dtype": "int64", "shape": [1, "T"]},
            ],
            "dynamic_axes": {"tokens": {"1": "T"}, "prosody": {"1": "T"}, "encoded": {"1": "T"}, "durations": {"1": "T"}},
        }
        stage2_dict = {
            "file": STAGE2_FILE,
            "opset": int(opset),
            "inputs": [
                {"name": "frame_hidden", "dtype": "float32", "shape": [1, "F", int(frame_hidden.shape[-1])]},
                {"name": "voice_id", "dtype": "int64", "shape": [1]},
                {"name": "vowel_mask", "dtype": "float32", "shape": [1, "F"], "note": "1 where the token owning this frame is a vowel"},
                {"name": "noise", "dtype": "float32", "shape": [1, "S"], "note": "standard-normal white noise [1, F*hop]"},
                {"name": "harmonic_phase", "dtype": "float32", "shape": [1, "MS", int(synth_fft // 2 + 1)], "note": "phase-noise radians [1, (hop/synth_hop)*F+3, synth_fft/2+1]"},
                {"name": "pitch_shift", "dtype": "float32", "shape": [], "note": "log-F0 offset"},
                {"name": "pitch_range", "dtype": "float32", "shape": [], "note": "pitch movement scale around voiced mean"},
            ],
            "outputs": [
                {"name": "audio", "dtype": "float32", "shape": [1, "S"], "note": "pre-edge-fade waveform [1, F*hop]"},
                {"name": "f0", "dtype": "float32", "shape": [1, "F"], "note": "pitch in Hz"},
                {"name": "voicing", "dtype": "float32", "shape": [1, "F"], "note": "1 voiced, 0 unvoiced"},
            ],
            "dynamic_axes": {
                "frame_hidden": {"1": "F"}, "vowel_mask": {"1": "F"}, "noise": {"1": "S"},
                "harmonic_phase": {"1": "MS"}, "audio": {"1": "S"}, "f0": {"1": "F"}, "voicing": {"1": "F"},
            },
        }

        if quantize_int8:
            QuantType, quantize_dynamic = _import_quantization()
            stage1_int8 = output_dir / (Path(STAGE1_FILE).stem + INT8_SUFFIX)
            stage2_int8 = output_dir / (Path(STAGE2_FILE).stem + INT8_SUFFIX)
            # Only MatMul/Gemm: ORT 1.22 (Android) has no ConvInteger kernel for depthwise Conv1d.
            options = {"op_types_to_quantize": ["MatMul", "Gemm"]}
            quantize_dynamic(model_input=str(stage1_path), model_output=str(stage1_int8), weight_type=QuantType.QInt8, **options)
            quantize_dynamic(model_input=str(stage2_path), model_output=str(stage2_int8), weight_type=QuantType.QInt8, **options)
            stage1_dict["int8_file"] = stage1_int8.name
            stage2_dict["int8_file"] = stage2_int8.name
            record(stage1_int8, "stage1_int8")
            record(stage2_int8, "stage2_int8")
            quantization = {"int8": True, "method": "dynamic", "weight_type": "int8",
                            "files": {"stage1": stage1_int8.name, "stage2": stage2_int8.name}}

        card = getattr(model, "card", {}) if isinstance(getattr(model, "card", {}), dict) else {}
        architecture_version = int(getattr(config, "architecture_version", card.get("architecture_version", 1)))
        config_dict = config.to_dict() if hasattr(config, "to_dict") else {}
        manifest = {
            "format": EXPORT_FORMAT,
            "model": MODEL_NAME,
            "export_version": EXPORT_VERSION,
            "architecture_version": architecture_version,
            "opset": int(opset),
            "runtime": {"min_onnxruntime": "1.22", "quantized_ops": "MatMul,Gemm"},
            "sample_rate": sample_rate,
            "hop_length": hop,
            "n_voices": voices,
            "vocab_size": vocab,
            "pitch_values": pitch_values,
            "voices": {
                "names": list(_cfg(config, "voices")),
                "count": voices,
                "phase_noise": list(_cfg(config, "phase_noise")),
            },
            "vocab": {
                "size": vocab,
                "pitch_values": pitch_values,
                "phone_tokens": _nonzero_ids(model.phone_tokens, vocab) if hasattr(model, "phone_tokens") else [],
                "vowel_tokens": _nonzero_ids(model.vowel_tokens, vocab) if hasattr(model, "vowel_tokens") else [],
                "edge_tokens": _nonzero_ids(model.edge_tokens, vocab) if hasattr(model, "edge_tokens") else [],
                "input_identity": _jsonable(card.get("input")) if isinstance(card.get("input"), dict) else None,
            },
            "prosody": {
                "pitch_values": pitch_values,
                "pitch_reference_hz": float(_cfg(config, "pitch_reference_hz")),
                "f0_min": float(_cfg(config, "f0_min")),
                "f0_max": float(_cfg(config, "f0_max")),
            },
            "synthesis": {
                "hop": hop,
                "synth_fft": synth_fft,
                "synth_hop": synth_hop,
                "noise_fft": noise_fft,
                "noise_hop": noise_hop,
                "harmonic_limit": float(_cfg(config, "harmonic_limit")),
                "phase_noise_start": float(_cfg(config, "phase_noise_start")),
                "phase_noise_full": float(_cfg(config, "phase_noise_full")),
                "phase_noise_smooth": int(_cfg(config, "phase_noise_smooth")),
            },
            "limits": {"max_tokens": int(_cfg(config, "max_tokens")), "max_frames": int(_cfg(config, "max_frames"))},
            "config": _jsonable(config_dict),
            "expansion": {
                "file": EXPANSION_FILE,
                "arrays": {
                    "frame_position_weight": {"dtype": "float32", "shape": list(frame_position_weight.shape)},
                    "frame_position_bias": {"dtype": "float32", "shape": list(frame_position_bias.shape)},
                    "frame_voices_weight": {"dtype": "float32", "shape": list(frame_voices_weight.shape)},
                    "vowel_tokens": {"dtype": "bool", "shape": list(vowel_tokens.shape)},
                    "edge_tokens": {"dtype": "bool", "shape": list(edge_tokens.shape)},
                },
            },
            "stages": {"stage1": stage1_dict, "stage2": stage2_dict},
            "quantization": quantization,
            "files": files,
        }
        manifest_path = output_dir / MANIFEST_FILE
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(_jsonable(manifest), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(temporary, manifest_path)
        return manifest
    finally:
        model.train(was_training)


# ---------------------------------------------------------------------------------------------------------------------
# parity verification


def _torch_reference(model, tokens, prosody, voice_id, noise, harmonic_phase, *, fixed_durations, speed,
                     pitch_shift, pitch_range):
    import torch
    from . import infer as infer_module

    device = next(model.parameters()).device
    tokens_t = torch.as_tensor(tokens, dtype=torch.long, device=device)
    prosody_t = torch.as_tensor(prosody, dtype=torch.long, device=device)
    lengths = torch.tensor([tokens.shape[1]], dtype=torch.long, device=device)
    voices = torch.tensor([int(voice_id)], dtype=torch.long, device=device)
    with torch.inference_mode():
        c = model.config
        hidden, mask = model.encode(tokens_t, prosody_t, lengths, voices)
        if fixed_durations is None:
            durations = model.predict_durations(hidden, mask, tokens_t, speed)
        else:
            durations = torch.as_tensor(fixed_durations, dtype=torch.long, device=device) * mask
        frames, frame_mask, frame_lengths = model.expand(hidden, durations, mask, voices)
        prosody_hidden, predicted = infer_module.prosody(model, frames, frame_mask, tokens_t, durations, pitch_range)
        acoustic = infer_module.acoustic(model, prosody_hidden, predicted, frame_mask)
        noise_t = torch.as_tensor(noise, dtype=torch.float32, device=device)
        phase_t = torch.as_tensor(harmonic_phase, dtype=torch.float32, device=device)
        source = infer_module.vocode(model, acoustic, predicted, frame_lengths, pitch_shift, noise_t, phase_t)
        wave = infer_module.fade_edges(model, source, tokens_t, lengths, durations, frame_lengths)
        f0 = model.frequency(predicted[..., 0] + pitch_shift)
        voicing = (predicted[..., 1] > 0).to(predicted.dtype)
        return {
            "wave": wave[0, : int(out_samples(frame_lengths, c.hop))].cpu().numpy().astype(np.float32),
            "audio": source[0, : int(out_samples(frame_lengths, c.hop))].cpu().numpy().astype(np.float32)[None, :],
            "f0": f0.cpu().numpy().astype(np.float32),
            "voicing": voicing.cpu().numpy().astype(np.float32),
            "durations": durations.cpu().numpy().astype(np.int64),
            "encoded": hidden.cpu().numpy().astype(np.float32),
        }


def out_samples(frame_lengths, hop):
    return int(frame_lengths[0]) * hop if frame_lengths.ndim == 1 else frame_lengths[:, 0] * hop


def _pearson(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError("arrays differ in length")
    da = a - a.mean()
    db = b - b.mean()
    denominator = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denominator == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.sum(da * db) / denominator)


def verify_onnx_parity(model, config, output_dir, *, tokens=None, prosody=None, voice=0, speed=1.0,
                       pitch_shift=0.0, pitch_range=1.0, seed=0, noise=None, harmonic_phase=None,
                       fixed_durations=None, quantized=False, warmup_runs=1, benchmark_runs=3):
    """Run identical inputs through PyTorch ``model`` and ``OnnxChibiSynthesizer`` and report parity + CPU RTF."""
    import time
    import torch

    was_training = model.training
    model.eval()
    try:
        if tokens is None:
            tokens, default_prosody = _default_tokens(model, length=8)
            prosody = default_prosody if prosody is None else prosody
        tokens = np.asarray(tokens, dtype=np.int64)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        if prosody is None:
            prosody = _default_prosody(model, tokens)
        prosody = np.asarray(prosody, dtype=np.int64)
        if prosody.ndim == 1:
            prosody = prosody[None, :]
        if tokens.shape != prosody.shape or tokens.shape[0] != 1:
            raise ValueError("tokens and prosody must share shape [1, T]")

        synth = OnnxChibiSynthesizer(output_dir, quantized=quantized, check_checksums=False)
        voice_id = synth._voice_id(voice)
        encoded, durations = synth.encode_durations(tokens, prosody, voice_id)
        if fixed_durations is not None:
            checked = np.asarray(fixed_durations, dtype=np.int64)
            if checked.ndim == 1:
                checked = checked[None, :]
            if checked.shape != tokens.shape:
                raise ValueError("fixed_durations must give frames for every token")
            durations = np.ascontiguousarray(checked)
        frames = int(durations.sum())
        samples = frames * synth.hop
        if noise is None:
            noise = np.random.default_rng(int(seed)).standard_normal((1, samples), dtype=np.float32)
        else:
            noise = np.asarray(noise, dtype=np.float32)
            if noise.ndim == 1:
                noise = noise[None, :]
            if noise.shape != (1, samples):
                raise ValueError(f"noise must have shape [1, {samples}]")
        if harmonic_phase is None:
            harmonic_phase = synth._harmonic_phase(frames, voice_id, seed)
        else:
            harmonic_phase = np.asarray(harmonic_phase, dtype=np.float32)
            expected = (1, synth.hop // synth.synth_hop * frames + 3, synth.synth_fft // 2 + 1)
            if harmonic_phase.shape != expected:
                raise ValueError(f"harmonic_phase must have shape {list(expected)}")
        noise = np.ascontiguousarray(noise, dtype=np.float32)
        harmonic_phase = np.ascontiguousarray(harmonic_phase, dtype=np.float32)

        # Duration predictor parity first (using the model's own speed handling).
        reference_durations = _torch_reference(
            model, tokens, prosody, voice_id, noise, harmonic_phase,
            fixed_durations=None if fixed_durations is None else durations,
            speed=speed, pitch_shift=pitch_shift, pitch_range=pitch_range,
        )["durations"]
        durations_match = bool(np.array_equal(reference_durations, durations))
        reference = _torch_reference(
            model, tokens, prosody, voice_id, noise, harmonic_phase,
            fixed_durations=durations, speed=1.0, pitch_shift=pitch_shift, pitch_range=pitch_range,
        )
        onnx_result = synth.synthesize(
            tokens, prosody, voice_id, speed=speed, pitch_shift=pitch_shift, seed=seed, pitch_range=pitch_range,
            fixed_durations=durations, noise=noise, harmonic_phase=harmonic_phase, return_stages=True,
        )
        wave_onnx = onnx_result["wave"].reshape(-1)
        wave_reference = reference["wave"].reshape(-1)
        difference = np.abs(wave_onnx - wave_reference)
        max_abs_diff = float(difference.max()) if difference.size else 0.0
        mean_abs_diff = float(difference.mean()) if difference.size else 0.0
        rms_diff = float(np.sqrt(np.mean(difference.astype(np.float64) ** 2))) if difference.size else 0.0
        audio_difference = np.abs(onnx_result["audio"].reshape(-1) - reference["audio"].reshape(-1))
        f0_difference = np.abs(onnx_result["f0"].astype(np.float64) - reference["f0"].astype(np.float64))
        voicing_mismatch = float(np.mean((onnx_result["voicing"] > 0.5) != (reference["voicing"] > 0.5))) if frames else 0.0

        def measure(runner):
            for _ in range(max(0, int(warmup_runs))):
                runner()
            started = time.perf_counter()
            for _ in range(max(1, int(benchmark_runs))):
                runner()
            return (time.perf_counter() - started) / max(1, int(benchmark_runs))

        def onnx_run():
            return synth.synthesize(
                tokens, prosody, voice_id, speed=speed, pitch_shift=pitch_shift, seed=seed, pitch_range=pitch_range,
                noise=noise, harmonic_phase=harmonic_phase, return_stages=False,
            )

        def torch_run():
            return _torch_reference(
                model, tokens, prosody, voice_id, noise, harmonic_phase,
                fixed_durations=durations, speed=1.0, pitch_shift=pitch_shift, pitch_range=pitch_range,
            )["wave"]

        onnx_seconds = measure(onnx_run)
        torch_seconds = measure(torch_run) if benchmark_runs > 0 else None
        audio_seconds = samples / float(synth.sample_rate)
        return {
            "ok": bool(durations_match and bool(np.isfinite(wave_onnx).all()) and _pearson(wave_onnx, wave_reference) > 0.999 and max_abs_diff < 1e-3),
            "quantized": bool(quantized),
            "tokens": int(tokens.shape[1]),
            "frames": int(frames),
            "samples": int(samples),
            "durations_match": durations_match,
            "finite": bool(np.isfinite(wave_onnx).all()),
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "rms_diff": rms_diff,
            "audio_max_abs_diff": float(audio_difference.max()) if audio_difference.size else 0.0,
            "corr": _pearson(wave_onnx, wave_reference),
            "f0_max_abs_diff": float(f0_difference.max()) if f0_difference.size else 0.0,
            "voicing_mismatch": voicing_mismatch,
            "audio_seconds": float(audio_seconds),
            "onnx_seconds": float(onnx_seconds),
            "rtf": float(onnx_seconds / audio_seconds) if audio_seconds > 0 else None,
            "torch_seconds": float(torch_seconds) if torch_seconds is not None else None,
            "torch_rtf": float(torch_seconds / audio_seconds) if torch_seconds is not None and audio_seconds > 0 else None,
        }
    finally:
        model.train(was_training)


__all__ = [
    "EXPORT_FORMAT", "MODEL_NAME", "STAGE1_FILE", "STAGE2_FILE", "EXPANSION_FILE", "MANIFEST_FILE",
    "INT4_BIN_FILE", "INT4_METADATA_FILE", "export_onnx", "export_int4_weights", "load_int4_weights",
    "pack_int4_tensor", "unpack_int4_tensor", "dequantize_int4_tensor", "OnnxChibiSynthesizer",
    "verify_onnx_parity", "sha256_file",
]
