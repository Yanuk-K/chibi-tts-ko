"""The features step: journaled, continued after a stop, and refusing clips it cannot use."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from chibi_tts.prepare.annotate import load_acoustic_rows
from chibi_tts.config import Config
from chibi_tts.prepare.dataset import recover

VOICES = ("sunhi", "injoon")


class FeatureTests(unittest.TestCase):
    def test_acoustic_preparation_continues_after_a_stop_and_names_what_it_refused(self):
        import soundfile as sf
        from chibi_tts.prepare.features import extract, prepare
        c = Config(voices=VOICES)
        time = np.arange(12000) / 24000

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "audio").mkdir()
            for rate in (24000, 16000):
                sf.write(root / f"audio/{rate}.wav", 0.1 * np.sin(2 * np.pi * 200 * time), rate)
            rows = [{"id": str(i), "text": "안녕하세요.", "voice_id": c.voices[0], "audio": "audio/24000.wav", "split": "train",
                     "reference_audio": "voices/sunhi/reference.wav", "source_license": "test-synthetic"} for i in range(4)]
            rows[1]["voice_id"] = "injoon"
            rows[2]["voice_id"] = "nobody"
            rows[3]["audio"] = "audio/16000.wav"
            source = root / "manifest.jsonl"
            source.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            output = root / "features"
            calls = {"count": 0}

            def interrupted(wave, config, device=None):
                calls["count"] += 1
                if calls["count"] == 2:
                    raise KeyboardInterrupt
                return extract(wave, config, device="cpu")
            with patch("chibi_tts.prepare.features.extract", side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    prepare(source, output, "train", c, device="cpu")
            committed = recover(output / "train.jsonl")
            self.assertEqual(len(committed), 1)
            self.assertEqual(committed[0]["acoustic"], c.acoustic_fingerprint)
            self.assertEqual(committed[0]["provenance"]["source_license"], "test-synthetic")
            first_path = output / committed[0]["path"]
            first_time = first_path.stat().st_mtime_ns
            with (output / "train.jsonl").open("ab") as stream:
                stream.write(b'{"interrupted":')
            with patch("chibi_tts.prepare.features.extract", wraps=extract) as dsp:
                self.assertEqual(prepare(source, output, "train", c, device="cpu"), (2, 2))
                self.assertEqual(dsp.call_count, 1)
            self.assertEqual(first_path.stat().st_mtime_ns, first_time)
            self.assertEqual(recover(output / "train.jsonl")[1]["speaker"], "injoon")
            reasons = [r["reason"] for r in recover(output / "train.rejected.jsonl")]
            self.assertTrue(any("nobody" in r for r in reasons) and any("24000" in r for r in reasons))
            stored = torch.load(first_path, weights_only=True)
            self.assertEqual(set(stored), {"wave", "mel", "prosody"})
            voiced = stored["prosody"][:, 1].bool()
            self.assertGreater(int(voiced.sum()), 10)
            self.assertLess(float(stored["prosody"][voiced, 0].abs().median()), 0.1)
            self.assertEqual(len(load_acoustic_rows(output, "train", c)), 2)
            source.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "new folder"):
                prepare(source, output, "train", c, device="cpu")

    def test_an_empty_split_prepares_cleanly(self):
        from chibi_tts.prepare.features import prepare
        c = Config(voices=VOICES)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "manifest.test.jsonl"
            source.write_text("", encoding="utf-8")
            self.assertEqual(prepare(source, root / "features", "test", c, device="cpu"), (0, 0))
            metadata = json.loads((root / "features" / "test.preparation.json").read_text())
            self.assertTrue(metadata["complete"])
            self.assertEqual(load_acoustic_rows(root / "features", "test", c), [])
