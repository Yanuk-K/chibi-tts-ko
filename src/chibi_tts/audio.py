"""The model's audio processing: resampling, loudness, silence trimming and the features of a clip (waveform,
log-mel, pitch, voicing and energy)."""
import math
from pathlib import Path

import numpy as np
import torch


_FCPE = None


def resample(wave, source_rate, target_rate):
    """Resample mono ``wave`` from ``source_rate`` to ``target_rate``; returns float32."""
    wave = np.asarray(wave, dtype=np.float32)
    if source_rate == target_rate:
        return wave
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    from scipy.signal import resample_poly
    factor = math.gcd(int(source_rate), int(target_rate))
    up, down = int(target_rate) // factor, int(source_rate) // factor
    result = resample_poly(wave.astype(np.float64), up, down)
    return result.astype(np.float32)


def load_audio(path, sample_rate=24000):
    """Read a recording as mono float32 at ``sample_rate``."""
    import soundfile as sf
    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if wave.shape[1] > 1:
        wave = wave.mean(axis=1)
    else:
        wave = wave[:, 0]
    if not np.isfinite(wave).all():
        raise ValueError(f"audio contains non-finite samples: {path}")
    return resample(wave, rate, sample_rate)


def normalize_loudness(wave, target_db=-20.0, peak=0.95):
    """Scale ``wave`` to ``target_db`` dBFS RMS over its active speech frames, never exceeding ``peak``."""
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim != 1 or not wave.size:
        raise ValueError("expected non-empty mono audio")
    if not np.isfinite(wave).all():
        raise ValueError("audio contains non-finite samples")
    hop = 256
    frames = len(wave) // hop
    if frames < 1:
        raise ValueError("audio is too short to normalize")
    frame_rms = np.sqrt(np.mean(np.square(wave[:frames * hop].reshape(frames, hop), dtype=np.float64), axis=1))
    loudest = float(frame_rms.max())
    if loudest < 1e-6:
        raise ValueError("audio is silent")
    active = frame_rms[frame_rms > loudest * 10 ** (-40 / 20)]
    rms = float(np.sqrt(np.mean(np.square(active)))) if active.size else loudest
    if rms < 1e-6:
        raise ValueError("audio is silent")
    gain = 10 ** ((target_db - 20 * math.log10(rms)) / 20)
    scaled = wave * gain
    loudest_sample = float(np.abs(scaled).max()) if scaled.size else 0.0
    if loudest_sample > peak:
        scaled *= peak / loudest_sample
    return scaled.astype(np.float32)


_FCPE_DEVICE = None


def _spawn_fcpe(device):
    """Load torchfcpe's bundled model on CPU then move it: torch.load(map_location="cuda") segfaults under ROCm 7."""
    import torchfcpe
    from torchfcpe.models_infer import InferCFNaiveMelPE
    from torchfcpe.tools import DotDict
    path = Path(torchfcpe.__file__).resolve().parent / "assets" / "fcpe_c_v001.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["config_dict"]["model"]["conv_dropout"] = 0.0
    checkpoint["config_dict"]["model"]["atten_dropout"] = 0.0
    args = DotDict(checkpoint["config_dict"])
    model = InferCFNaiveMelPE(args, checkpoint["model"]).to(device).eval()
    return model


def fcpe_f0(wave, frames, c, device=None):
    """F0 per frame from FCPE, 0 where unvoiced."""
    global _FCPE, _FCPE_DEVICE
    import librosa
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if _FCPE is None or _FCPE_DEVICE != str(device):
        _FCPE = _spawn_fcpe(device)
        _FCPE_DEVICE = str(device)
    audio = librosa.resample(wave.astype(np.float32), orig_sr=c.sample_rate, target_sr=16000)
    audio = audio / max(1.0, float(np.abs(audio).max()))
    with torch.no_grad():
        f0 = _FCPE.infer(torch.from_numpy(audio)[None, :, None].to(device), sr=16000, decoder_mode="local_argmax",
                         threshold=0.006, f0_min=c.f0_min, f0_max=c.f0_max, interp_uv=False,
                         output_interp_target_length=frames)
    f0 = f0.reshape(-1).float().cpu().numpy()[:frames]
    return np.where(np.isfinite(f0) & (f0 > 0), f0, 0.0)


def trim_edges(wave, config):
    """``wave`` with the silence before and after the speech cut down to ``edge_lead`` and ``edge_trail``."""
    c = config
    hops = len(wave) // c.hop
    if hops < 1:
        return wave
    if float(np.max(np.abs(wave))) < 1e-6:
        return wave[:0]
    rms = np.sqrt(np.mean(np.square(wave[:hops * c.hop].reshape(hops, c.hop), dtype=np.float64), axis=1))
    level = 20 * np.log10(np.maximum(rms, 1e-10))
    loud = np.nonzero(level > level.max() - c.edge_threshold_db)[0]
    if not loud.size:
        return wave[:0]
    start = max(0, int(loud[0]) * c.hop - round(c.edge_lead * c.sample_rate))
    end = min(len(wave), (int(loud[-1]) + 1) * c.hop + round(c.edge_trail * c.sample_rate))
    return wave[start:end]


def extract(wave, config, device=None):
    import librosa
    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave) / c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave ** 2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames * c.hop - len(wave))).astype(np.float32)
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum) ** 2, 1e-5)).T
    f0 = fcpe_f0(wave, frames, c, device=device)
    voiced = f0 > 0
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1) / 200.0), 0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}
