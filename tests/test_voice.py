"""Adding a voice: the sentences and clips it uses, its identity, the measure that sets its phase noise, and the
full step machine with stand-ins."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from chibi_tts import config, voice
from chibi_tts.infer import load
from chibi_tts.model import ChibiTTS
from chibi_tts.prepare.dataset import Local, read_jsonl
from chibi_tts.text import annotation_identity
from chibi_tts.train import TRAINING_FORMAT, atomic_save
from chibi_tts.voice import (BANDS, CORPUS, UNFINISHED, add_voice, choose, choose_replay, choose_texts,
                             period_sameness, voice_identity)
from conftest import small_config

IDENTITY = {"name": "base", "version": "1", "license": "Apache-2.0", "source": {"repository": "test", "commit": "abc"},
            "data": [{"name": "synthetic"}]}


class SentenceTests(unittest.TestCase):
    def test_a_new_voice_reads_corpus_sentences_in_their_own_splits(self):
        corpus = read_jsonl(CORPUS)
        splits = {row["text_id"]: row["split"] for row in corpus}
        small = choose_texts(corpus, "w0005", 50, 10)
        large = choose_texts(corpus, "w0005", 200, 20)
        self.assertEqual(Counter(row["split"] for row in small), {"train": 50, "validation": 10, "test": 10})
        self.assertTrue(all(splits[row["text_id"]] == row["split"] and row["voices"] == ["w0005"] for row in large))
        self.assertLessEqual({row["text_id"] for row in small}, {row["text_id"] for row in large})
        self.assertNotEqual({row["text_id"] for row in small}, {row["text_id"] for row in choose_texts(corpus, "w0006", 50, 10)})
        with self.assertRaisesRegex(ValueError, "only"):
            choose_texts(corpus, "w0005", 50, 100_000)

    def test_the_base_clips_are_taken_in_turn_from_each_voice(self):
        rows = [{"id": f"{voice}-{split}-{n}", "voice_id": voice, "split": split}
                for voice, count in (("a", 30), ("b", 5)) for split in ("train", "test") for n in range(count)]
        for wanted, counts in ((1, {"a": 1}), (4, {"a": 2, "b": 2}), (9, {"a": 5, "b": 4}), (20, {"a": 15, "b": 5})):
            chosen = choose_replay(rows, {"train": wanted})
            self.assertTrue(all(row["split"] == "train" for row in chosen))
            self.assertEqual(Counter(row["voice_id"] for row in chosen), counts)
        self.assertEqual(Counter(r["voice_id"] for r in choose_replay(rows, {"train": 6, "test": 4})), {"a": 5, "b": 5})

    def test_a_new_voice_keeps_the_base_license_and_credits_its_recording(self):
        card = {"name": "chibi-tts-ko-small", "version": "1", "license": "Apache-2.0", "source": {}, "step": 3,
                "data": [{"name": "corpus"}]}
        identity = voice_identity(card, "me")
        self.assertEqual((identity["name"], identity["license"]), ("chibi-tts-ko-small+me", "Apache-2.0"))
        self.assertEqual(identity["data"][0], {"name": "corpus"})
        self.assertIn("me", identity["data"][-1]["use"])
        self.assertEqual(set(identity), {"name", "version", "license", "data"})


RATE, HOP = 24000, 256


def harmonics(seconds, f0, wander=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    periods = int(seconds * f0) + 2
    wave = np.zeros_like(t)
    for k in range(1, 41):
        phase = np.zeros(periods)
        if k * f0 > 1000:
            phase = np.cumsum(rng.normal(0, wander, periods)) * 0.5 + rng.normal(0, wander, periods)
        wave += np.sin(2 * math.pi * k * f0 * t + phase[(t * f0).astype(int)]) / k
    frames = len(t) // HOP
    return wave, np.full(frames, math.log(f0 / 200)), np.ones(frames)


class PhaseNoiseTests(unittest.TestCase):
    def test_a_repeating_waveform_is_more_alike_than_a_wandering_one(self):
        fixed = [np.median(v) for v in period_sameness(*harmonics(1.0, 160), RATE, HOP)]
        wandering = [np.median(v) for v in period_sameness(*harmonics(1.0, 160, wander=0.6), RATE, HOP)]
        self.assertEqual(len(fixed), len(BANDS))
        self.assertGreater(min(fixed), 0.99)
        self.assertGreater(fixed[0] - wandering[0], -0.01)
        self.assertGreater(fixed[1] - wandering[1], 0.05)
        self.assertGreater(fixed[2] - wandering[2], 0.05)

    def test_unvoiced_frames_are_not_measured(self):
        wave, pitch, voiced = harmonics(0.5, 180)
        self.assertEqual(period_sameness(wave, pitch, np.zeros_like(voiced), RATE, HOP), [[] for _ in BANDS])

    def test_the_smallest_depth_that_reaches_the_teacher_is_chosen(self):
        teacher = [0.96, 0.78, 0.65, 0.38]
        student = {0.0: [0.96, 0.86, 0.73, 0.39], 0.6: [0.96, 0.83, 0.67, 0.37], 1.0: [0.95, 0.78, 0.58, 0.35],
                   1.4: [0.95, 0.72, 0.51, 0.33]}
        self.assertEqual(choose({"teacher": teacher, "student": student}), 1.0)
        self.assertEqual(choose({"teacher": [0.99, 0.979, 0.853, 0.67], "student": {0.0: [0.99, 0.983, 0.858, 0.66],
                                                                                    0.4: [0.99, 0.97, 0.83, 0.64]}}), 0.0)
        self.assertEqual(choose({"teacher": [0.9, 0.5, 0.4, 0.3], "student": student}), 1.4)


class StoppedRunTests(unittest.TestCase):
    """A run of add-voice that stops before its end, and the same command continuing it, with a stand-in for the
    steps' work."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        c = small_config()
        (root / "base" / "model").mkdir(parents=True)
        self.base_state = {"format": TRAINING_FORMAT, "input": annotation_identity(), "config": c.to_dict(), "step": 10,
                           "system": {f"model.{k}": v for k, v in ChibiTTS(c).state_dict().items()}}
        atomic_save(self.base_state, root / "base" / "last.pt")
        card = {"format": config.FORMAT, "model": config.MODEL, "name": "base", "version": "1", "license": "Apache-2.0",
                "source": {"repository": "test"}, "data": [{"name": "synthetic"}], "step": 10,
                "input": config.input_identity(), **c.to_dict()}
        (root / "base" / "model" / "config.json").write_text(json.dumps(card))
        work = root / "work"
        (work / "reference").mkdir(parents=True)
        (work / "reference" / "preview-1.wav").write_bytes(b"")
        (work / "teacher").mkdir()
        (work / "teacher" / "manifest.ok.jsonl").write_text("")
        (work / "data" / "annotations").mkdir(parents=True)
        (work / "data" / "annotations" / "summary.json").write_text(
            json.dumps({"splits": {split: {"accepted_by_voice": {}} for split in ("train", "validation", "test")}}))
        self.args = argparse.Namespace(voice="me", reference=[], base=root / "base", work=work,
                                       sentences=3, held_out=1, steps=5, set=[], stop_after=None)

    def backend(self, reached=None):
        base = self.base_state

        class Backend:
            def make_voice(self, references, folder):
                return folder / "voice.gguf"

            def features(self, folder, voices):
                return folder / "annotations"

            def train(self, run, annotations, config, steps, init_from, identity):
                run.mkdir(parents=True, exist_ok=True)
                atomic_save({**base, "step": steps if reached is None else reached}, run / "last.pt")
        return Backend()

    def add_voice(self, backend, **changes):
        with self.assertRaises(SystemExit) as stop:
            add_voice(argparse.Namespace(**{**vars(self.args), **changes}), backend)
        return stop.exception.code

    def test_training_that_stops_before_its_last_step_writes_no_model_and_the_same_command_finishes_it(self):
        self.assertEqual(self.add_voice(self.backend(reached=12)), UNFINISHED)
        self.assertFalse((self.args.work / "model").exists())
        self.assertEqual(self.add_voice(self.backend(), stop_after="train"), 0)


class FreshPreviewTests(unittest.TestCase):
    """A fresh add-voice run synthesizes its previews with the real custom command teacher."""

    def test_fresh_work_dir_stop_after_reference_copies_both_digest_previews(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = small_config()
            base = root / "base"
            config.save(base / "model", ChibiTTS(c), IDENTITY, 10)
            base_state = {"format": TRAINING_FORMAT, "input": annotation_identity(), "config": c.to_dict(), "step": 10,
                          "system": {f"model.{k}": v for k, v in ChibiTTS(c).state_dict().items()}}
            atomic_save(base_state, base / "last.pt")
            script = root / "fake_tts.py"
            script.write_text("import sys\nfrom pathlib import Path\nimport numpy as np\nimport soundfile as sf\n"
                              "sf.write(Path(sys.argv[2]), np.zeros(2400, dtype=np.float32), 48000)\n")
            reference = root / "me.wav"
            sf.write(reference, np.zeros(4800, dtype=np.float32), 24000)
            work = root / "work"
            args = argparse.Namespace(voice="me", reference=[reference], base=base, work=work, sentences=2,
                                      held_out=1, steps=5, set=[], stop_after="reference")
            backend = Local(device="cpu", teacher="custom",
                            teacher_cmd=f"{sys.executable} {script} {{text}} {{output}}")
            with self.assertRaises(SystemExit) as stop:
                add_voice(args, backend)
            self.assertEqual(stop.exception.code, 0)
            reference_dir = work / "reference"
            manifest = reference_dir / "previews" / "manifest.jsonl"
            rows = read_jsonl(manifest)
            self.assertEqual([row["id"] for row in rows], [f"preview-{n}" for n in range(len(voice.PREVIEWS))])
            for row in rows:
                self.assertNotEqual(Path(row["audio"]).name, f"{row['id']}.wav")
                self.assertTrue((reference_dir / "previews" / row["audio"]).is_file())
                preview = reference_dir / f"{row['id']}.wav"
                self.assertTrue(preview.is_file())
                wave, rate = sf.read(preview)
                self.assertEqual(rate, 24000)
                self.assertGreater(wave.size, 0)
                self.assertTrue(np.isfinite(wave).all())


class AddVoiceWorkflowTests(unittest.TestCase):
    """The full step machine with a mock Korean teacher backend and a measured phase noise."""

    def test_add_voice_reaches_a_three_voice_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            c = small_config()
            base = root / "base"
            config.save(base / "model", ChibiTTS(c), IDENTITY, 10)
            base_state = {"format": TRAINING_FORMAT, "input": annotation_identity(), "config": c.to_dict(), "step": 10,
                          "system": {f"model.{k}": v for k, v in ChibiTTS(c).state_dict().items()}}
            atomic_save(base_state, base / "last.pt")
            (base / "replay").mkdir(parents=True)
            rows = [{"id": f"{v}-{split}-{n}", "voice_id": v, "split": split, "audio": f"wav24/{v}-{split}-{n}.wav"}
                    for v in c.voices for split in ("train", "validation", "test") for n in range(25)]
            (base / "replay" / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            work = root / "work"
            (work / "reference").mkdir(parents=True)
            (work / "reference" / "preview-1.wav").write_bytes(b"")
            (work / "teacher").mkdir()
            (work / "teacher" / "manifest.ok.jsonl").write_text("")
            args = argparse.Namespace(voice="me", reference=[], base=base, work=work, sentences=2, held_out=1, steps=5,
                                      set=[], stop_after=None)

            class Backend:
                def __init__(self):
                    self.features_called = 0

                def make_voice(self, references, folder):
                    return folder / "voice.json"

                def features(self, folder, voices):
                    self.features_called += 1
                    target = folder / "annotations"
                    target.mkdir(parents=True, exist_ok=True)
                    (target / "summary.json").write_text(json.dumps({"splits": {
                        split: {"accepted_by_voice": {v: 1 for v in voices}} for split in ("train", "validation", "test")}}))
                    return target

                def train(self, run, annotations, config, steps, init_from, identity):
                    run.mkdir(parents=True, exist_ok=True)
                    model = ChibiTTS(config)
                    system = {f"model.{k}": v for k, v in model.state_dict().items()}
                    state = {"format": TRAINING_FORMAT, "input": annotation_identity(), "config": config.to_dict(),
                             "step": steps, "identity": identity, "system": system}
                    atomic_save(state, run / "last.pt")

            backend = Backend()
            measured = {"teacher": [0.96, 0.78, 0.65, 0.38],
                        "student": {0.0: [0.96, 0.86, 0.73, 0.39], 0.4: [0.95, 0.76, 0.63, 0.37]}}
            with patch.object(voice, "measure", return_value=measured), patch.dict("os.environ", {"CHIBI_TTS_COMMIT": "test"}):
                try:
                    add_voice(args, backend)
                except SystemExit as stop:
                    self.assertEqual(stop.code, 0)
            self.assertEqual(backend.features_called, 1)
            model = load(work / "model")
            self.assertEqual(model.config.voices, ("sunhi", "injoon", "me"))
            self.assertEqual(model.card["name"], "base+me")
            self.assertEqual(model.card["source"]["commit"], "test")
            self.assertGreater(model.config.phase_noise[2], 0.0)
            self.assertEqual(model.config.phase_noise[:2], (0.0, 0.0))
