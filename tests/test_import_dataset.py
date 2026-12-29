"""Importing real Korean corpora: KSS, LJSpeech and multi-speaker JSONL manifests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from chibi_tts.config import Config
from chibi_tts.prepare import import_dataset as importer
from chibi_tts.prepare.import_dataset import (import_dataset, parse_kss, parse_ljspeech, parse_manifest, preprocess,
                                              split_by_text)


class ParserTests(unittest.TestCase):
    def test_kss_transcript_uses_normalized_text_and_resolves_wavs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "KSS"
            (root / "wavs" / "1" / "1").mkdir(parents=True)
            for name in ("1.wav", "2.wav"):
                sf.write(root / "wavs" / "1" / "1" / name, 0.1 * np.zeros(2400), 24000)
            (root / "transcript.v.1.4.txt").write_text(
                "1/1/1.wav|원문 하나|정규화 하나|extra\n"
                "1/1/2.wav|원문 둘||extra\n", encoding="utf-8")
            rows = parse_kss(root / "transcript.v.1.4.txt")
            self.assertEqual([r["text"] for r in rows], ["정규화 하나", "원문 둘"])
            self.assertEqual([r["id"] for r in rows], ["kss_1_1_1", "kss_1_1_2"])
            self.assertTrue(all(Path(r["audio"]).exists() for r in rows))
            self.assertEqual({r["speaker"] for r in rows}, {"kss"})

    def test_ljspeech_metadata_supports_id_and_wav_path_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "wavs").mkdir()
            for name in ("a", "b"):
                sf.write(root / "wavs" / f"{name}.wav", 0.1 * np.zeros(2400), 24000)
            (root / "metadata.csv").write_text(
                "a|첫 문장\n"
                "wavs/b.wav|둘째 문장|정규화 둘째\n", encoding="utf-8")
            rows = parse_ljspeech(root / "metadata.csv")
            self.assertEqual([r["text"] for r in rows], ["첫 문장", "정규화 둘째"])
            self.assertEqual({r["speaker"] for r in rows}, {"ljspeech"})
            self.assertTrue(all(Path(r["audio"]).exists() for r in rows))

    def test_jsonl_manifest_supports_multiple_speakers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"audio": "a.wav", "text": "안녕하세요.", "speaker": "sunhi"},
                    {"audio": "b.wav", "text": "반갑습니다.", "speaker": "injoon"},
                    {"audio": "a.wav", "text": "또 뵙겠습니다.", "speaker": "sunhi"}]
            for name in ("a.wav", "b.wav"):
                sf.write(root / name, 0.1 * np.zeros(2400), 24000)
            path = root / "manifest.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            parsed = parse_manifest(path)
            self.assertEqual([r["speaker"] for r in parsed], ["sunhi", "injoon", "sunhi"])
            self.assertEqual(len({r["id"] for r in parsed}), 3)
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                bad = root / "dup.jsonl"
                bad.write_text(json.dumps({"id": "x", "audio": "a.wav", "text": "가"}) + "\n" +
                               json.dumps({"id": "x", "audio": "b.wav", "text": "나"}) + "\n", encoding="utf-8")
                parse_manifest(bad)
            with self.assertRaisesRegex(ValueError, "needs"):
                (root / "missing.jsonl").write_text(json.dumps({"text": "가"}) + "\n", encoding="utf-8")
                parse_manifest(root / "missing.jsonl")


class SplitTests(unittest.TestCase):
    def test_split_is_deterministic_grouped_by_text_and_never_leaks(self):
        rows = [{"id": f"{i}-{voice}", "text": f"문장 {i}.", "speaker": voice}
                for i in range(20) for voice in ("sunhi", "injoon")]
        first = split_by_text([dict(r) for r in rows], validation_ratio=0.25, seed=7)
        second = split_by_text([dict(r) for r in rows], validation_ratio=0.25, seed=7)
        self.assertEqual([r["split"] for r in first], [r["split"] for r in second])
        validation_texts = {r["text"] for r in first if r["split"] == "validation"}
        train_texts = {r["text"] for r in first if r["split"] == "train"}
        self.assertTrue(validation_texts and train_texts and not (validation_texts & train_texts))
        # Both speakers of a text stay in the same split.
        for text in validation_texts:
            self.assertEqual({r["split"] for r in first if r["text"] == text}, {"validation"})
        other = split_by_text([dict(r) for r in rows], validation_ratio=0.25, seed=8)
        self.assertNotEqual([r["split"] for r in first], [r["split"] for r in other])
        with self.assertRaisesRegex(ValueError, "two distinct texts"):
            split_by_text([{"id": "a", "text": "하나.", "speaker": "s"}, {"id": "b", "text": "하나.", "speaker": "s"}])


class PreprocessTests(unittest.TestCase):
    def test_preprocess_resamples_mono_trims_and_normalizes_loudness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rate = 16000
            time = np.arange(rate) / rate
            tone = 0.05 * np.sin(2 * np.pi * 220 * time)
            stereo = np.stack((tone, tone), axis=1)
            sf.write(root / "src.wav", stereo, rate)
            rows = [{"id": "a", "text": "안녕하세요.", "speaker": "sunhi", "split": "train", "audio": str(root / "src.wav")},
                    {"id": "b", "text": "반갑습니다.", "speaker": "sunhi", "split": "validation", "audio": str(root / "src.wav")}]
            config = Config(voices=("sunhi",))
            out = root / "data"
            preprocess(rows, out, config, log=lambda _: None)
            for split, name in (("train", "a"), ("validation", "b"), ("test", None)):
                manifest = [json.loads(line) for line in (out / f"manifest.{split}.jsonl").read_text().splitlines() if line.strip()]
                if name is None:
                    self.assertEqual(manifest, [])
                else:
                    self.assertEqual(manifest[0]["id"], name)
                    wave, sr = sf.read(out / manifest[0]["audio"])
                    self.assertEqual((sr, wave.ndim), (24000, 1))
                    self.assertTrue(np.isfinite(wave).all())
                    rms_db = 20 * np.log10(np.sqrt(np.mean(wave ** 2)))
                    self.assertAlmostEqual(rms_db, -20.0, delta=0.6)
                    self.assertLessEqual(float(np.abs(wave).max()), 0.95 + 1e-3)


class ImportOrchestrationTests(unittest.TestCase):
    def test_import_dataset_builds_exact_train_and_validation_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rate = 24000
            time = np.arange(rate // 2) / rate
            for name, speaker in (("a", "sunhi"), ("b", "injoon"), ("c", "sunhi"), ("d", "injoon")):
                sf.write(root / f"{name}.wav", 0.1 * np.sin(2 * np.pi * 220 * time), rate)
                if not (root / f"{name}_16k.wav").exists():
                    sf.write(root / f"{name}_16k.wav", 0.1 * np.sin(2 * np.pi * 220 * time), 16000)
            manifest = root / "manifest.jsonl"
            rows = [{"audio": f"{name}.wav", "text": f"문장 {n}.", "speaker": speaker}
                    for n, (name, speaker) in enumerate((("a", "sunhi"), ("b", "injoon"), ("c", "sunhi"), ("d", "injoon")))]
            manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            output = root / "data"
            calls = {}

            def fake_prepare(source, features, split, config, device=None):
                target = Path(features) / f"{split}.jsonl"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("")
                (Path(features) / f"{split}.preparation.json").write_text(json.dumps({"complete": True}))
                calls.setdefault("splits", []).append(split)
                calls.setdefault("voices", config.voices)

            def fake_annotate(features, annotations, config, **kwargs):
                annotations = Path(annotations)
                annotations.mkdir(parents=True, exist_ok=True)
                summary = {"splits": {split: {"accepted": 1, "accepted_by_voice": {v: 1 for v in config.voices},
                                              "rejected": 0, "rejection_reasons": {}} for split in ("train", "validation", "test")}}
                (annotations / "summary.json").write_text(json.dumps(summary))
                (annotations / "train.jsonl").write_text(json.dumps({"id": "x", "split": "train"}) + "\n")
                (annotations / "validation.jsonl").write_text(json.dumps({"id": "y", "split": "validation"}) + "\n")
                calls["annotate_device"] = kwargs.get("device")
                calls["asr"] = kwargs.get("asr")
                return summary

            with patch.object(importer, "prepare_features", side_effect=fake_prepare), \
                    patch.object(importer, "annotate", side_effect=fake_annotate):
                result = import_dataset(manifest, output, "manifest", validation_ratio=0.25, seed=3,
                                        device="cpu", skip_asr_check=True, log=lambda _: None)
            self.assertEqual(result, output / "annotations")
            self.assertTrue((output / "annotations" / "train.jsonl").exists())
            self.assertTrue((output / "annotations" / "validation.jsonl").exists())
            self.assertEqual(calls["voices"], ("injoon", "sunhi"))
            self.assertEqual(sorted(calls["splits"]), ["test", "train", "validation"])
            self.assertIsNone(calls["asr"])
            self.assertEqual(calls["annotate_device"], "cpu")
            train_rows = [json.loads(l) for l in (output / "manifest.train.jsonl").read_text().splitlines() if l.strip()]
            val_rows = [json.loads(l) for l in (output / "manifest.validation.jsonl").read_text().splitlines() if l.strip()]
            self.assertTrue(train_rows and val_rows)
            self.assertEqual({r["voice_id"] for r in train_rows + val_rows}, {"sunhi", "injoon"})
