import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from chibi_tts.config import Config
from chibi_tts.prepare.annotate import (ASR_LIMITS, LIMITS, check_asr, gate, load_acoustic_rows, phonemize_texts, text_key)

VOICES = ("sunhi", "injoon")


class GateTests(unittest.TestCase):
    def test_quality_gate_names_every_reason(self):
        limits = dict(LIMITS)
        good = {"weak_phone_fraction": 0.02, "weak_run": 2, "token_probability_mean": 0.85, "max_phone_frames": 30,
                "vowel_voiced": 0.93, "phones_per_second": 12.5}
        self.assertEqual(gate(good, limits), [])
        bad = {"weak_phone_fraction": 0.4, "weak_run": 3, "token_probability_mean": 0.3, "max_phone_frames": 90,
               "vowel_voiced": 0.2, "phones_per_second": 40.0}
        self.assertEqual(gate(bad, limits), ["weak_alignment", "misread_word", "low_confidence", "overlong_phone",
                                             "vowels_not_voiced", "implausible_rate"])
        misread = {**good, "weak_phone_fraction": 0.07, "weak_run": 3}
        self.assertEqual(gate(misread, limits), ["misread_word"])

    def test_asr_verification_rejects_a_transcript_that_does_not_match(self):
        class ASR:
            name = "fake-asr"

            def transcribe(self, wave, rate):
                self.rate = rate
                return "안녕하세요"

        item = {"wave": torch.zeros(256)}
        row = {"text": "안녕하세요."}
        reasons, record = check_asr(row, item, ASR(), ASR_LIMITS, sample_rate=24000)
        self.assertEqual(reasons, [])
        self.assertEqual(record["cer"], 0.0)
        reasons, record = check_asr({"text": "오늘 날씨가 좋습니다."}, item, ASR(), ASR_LIMITS)
        self.assertEqual(reasons, ["asr_mismatch"])
        self.assertGreater(record["cer"], 0.15)

    def test_phonemize_texts_is_journaled_and_uses_the_korean_front_end(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "phonemes.jsonl"
            rows = [{"id": "a", "text": "한국어", "text_hash": text_key("한국어")},
                    {"id": "b", "text": "!!!", "text_hash": text_key("!!!")}]
            known = phonemize_texts(rows, cache, log=lambda *_: None)
            self.assertEqual(known[text_key("한국어")][0][0], "<bos>")
            self.assertIn("L_ㄱ", known[text_key("한국어")][0])
            self.assertTrue(isinstance(known[text_key("!!!")], str))
            again = phonemize_texts(rows, cache, log=lambda *_: None)
            self.assertEqual(again, known)


class AcousticRowTests(unittest.TestCase):
    def test_annotation_reads_features_of_these_settings_and_voices_only(self):
        from chibi_tts.text import annotation_identity
        with tempfile.TemporaryDirectory() as directory:
            first, second = VOICES
            legacy = Path(directory) / "train.jsonl"
            config = Config(voices=VOICES)
            (Path(directory) / "train.preparation.json").write_text(json.dumps({"complete": True}))
            rows = [{"id": "a", "acoustic": config.acoustic_fingerprint, "speaker": first},
                    {"id": "b", "acoustic": config.acoustic_fingerprint, "speaker": second}]
            legacy.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(len(load_acoustic_rows(Path(directory), "train", config)), 2)
            legacy.write_text(json.dumps({"id": "a", "acoustic": replace(config, f0_max=600.0).acoustic_fingerprint,
                                          "speaker": first}) + "\n")
            with self.assertRaisesRegex(ValueError, "other acoustic settings"):
                load_acoustic_rows(Path(directory), "train", config)
            legacy.write_text(json.dumps({"id": "a", "acoustic": config.acoustic_fingerprint, "speaker": first + "-other"}) + "\n")
            with self.assertRaisesRegex(ValueError, "unknown voice"):
                load_acoustic_rows(Path(directory), "train", config)
            # Missing or incomplete preparation is refused loudly.
            (Path(directory) / "train.preparation.json").write_text(json.dumps({"complete": False}))
            with self.assertRaisesRegex(ValueError, "missing or incomplete"):
                load_acoustic_rows(Path(directory), "train", config)
