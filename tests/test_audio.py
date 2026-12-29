"""The model's audio processing."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import soundfile as sf

from chibi_tts.audio import load_audio, normalize_loudness, resample, trim_edges
from chibi_tts.config import Config

VOICES = ("sunhi", "injoon")


class TrimTests(unittest.TestCase):
    def test_silence_before_and_after_the_speech_is_cut_to_the_margins(self):
        c = Config(voices=VOICES)
        rng = np.random.default_rng(0)
        rate = c.sample_rate

        def tone(seconds):
            return 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)

        def quiet(seconds):
            return 1e-4 * rng.standard_normal(int(seconds * rate))

        speech = np.concatenate([tone(0.6), quiet(0.4), tone(0.5)])
        wave = np.concatenate([quiet(0.9), speech, quiet(1.4)]).astype(np.float32)
        trimmed = trim_edges(wave, c)
        self.assertAlmostEqual(len(trimmed) / rate, c.edge_lead + len(speech) / rate + c.edge_trail, delta=2 * c.hop / rate)
        offset = next(int(o) for o in np.nonzero(wave == trimmed[0])[0] if np.array_equal(wave[o:o + len(trimmed)], trimmed))
        begin = int(0.9 * rate)
        self.assertLessEqual(offset, begin)
        self.assertGreaterEqual(offset + len(trimmed), begin + len(speech))
        self.assertAlmostEqual((begin - offset) / rate, c.edge_lead, delta=c.hop / rate)
        short = np.concatenate([quiet(0.05), speech, quiet(0.1)]).astype(np.float32)
        self.assertEqual(len(trim_edges(short, c)), len(short))

    def test_silent_audio_trims_to_empty_and_is_refused_by_normalization(self):
        c = Config(voices=VOICES)
        self.assertEqual(len(trim_edges(np.zeros(1000, dtype=np.float32), c)), 0)
        with self.assertRaisesRegex(ValueError, "silent"):
            normalize_loudness(np.zeros(24000, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "non-finite"):
            normalize_loudness(np.array([np.nan, 0.1], dtype=np.float32))


class ResampleAndLoudnessTests(unittest.TestCase):
    def test_resample_and_load_audio_make_24k_mono(self):
        time = np.arange(24000) / 48000
        mono = 0.3 * np.sin(2 * np.pi * 220 * time)
        with tempfile.TemporaryDirectory() as directory:
            stereo_path = Path(directory) / "stereo.wav"
            stereo = np.stack((mono, mono), axis=1)
            sf.write(stereo_path, stereo, 48000)
            loaded = load_audio(stereo_path, 24000)
            self.assertEqual(loaded.ndim, 1)
            self.assertAlmostEqual(len(loaded) / 24000, 0.5, delta=0.01)
            self.assertLess(float(np.abs(loaded).max()), 0.5)
        self.assertEqual(len(resample(mono, 48000, 48000)), len(mono))
        down = resample(mono, 48000, 24000)
        self.assertAlmostEqual(len(down) / 24000, 0.5, delta=0.01)

    def test_loudness_normalization_hits_target_and_respects_peak(self):
        rate = 24000
        time = np.arange(rate) / rate
        quiet = 0.01 * np.sin(2 * np.pi * 200 * time)
        normalized = normalize_loudness(quiet, target_db=-20.0, peak=0.95)
        rms_db = 20 * np.log10(np.sqrt(np.mean(normalized ** 2)))
        self.assertAlmostEqual(rms_db, -20.0, delta=0.5)
        spike = quiet.copy()
        spike[100] = 10.0
        scaled = normalize_loudness(spike, target_db=-20.0, peak=0.9)
        self.assertLessEqual(float(np.abs(scaled).max()), 0.9 + 1e-6)
        self.assertTrue(np.isfinite(scaled).all())
