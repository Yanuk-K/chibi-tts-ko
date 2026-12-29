"""Training data: annotation rows joined with their feature files, batches and the sampler."""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from chibi_tts import text
from chibi_tts.data import AnnotatedDataset, BucketSampler, VOWEL_IDS, collate, continuous_pitch
from conftest import DURATIONS, SYMBOLS, small_config, write_annotations


class DataTests(unittest.TestCase):
    def test_dataset_reads_tokens_and_durations_from_the_annotations(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_annotations(directory, c, "train")
            data = AnnotatedDataset(manifest, c)
            item = data[1]
            self.assertEqual(item["tokens"].tolist(), data.rows[1]["tokens"])
            self.assertEqual(int(item["durations"].sum()), item["mel"].shape[0])
            self.assertEqual(item["wave"].numel(), item["mel"].shape[0] * c.hop)
            self.assertEqual(item["prosody"].shape, (item["mel"].shape[0], 3))
            self.assertTrue(bool((item["prosody"][:item["durations"][0], 0] == item["prosody"][item["durations"][0], 0]).all()))
            self.assertAlmostEqual(float(item["prosody"][0, 2]), (-3.0 - c.energy_mean) / c.energy_scale, places=6)
            stored = torch.load(Path(directory) / "features" / data.rows[1]["path"], weights_only=True)
            stored["prosody"][:, 1] = 0
            torch.save(stored, Path(directory) / "features" / data.rows[1]["path"])
            fixed = AnnotatedDataset(manifest, c)[1]
            vowel = torch.repeat_interleave(torch.tensor([t in VOWEL_IDS for t in data.rows[1]["tokens"]]), torch.tensor(data.rows[1]["durations"]))
            self.assertTrue(bool((fixed["prosody"][:, 1].bool() == vowel).all()))
            self.assertGreater(int(vowel.sum()), 0)
            self.assertEqual(float(fixed["pitch_trusted"].sum()), 0.0)
            batch = collate([data[0], data[3]])
            self.assertEqual(batch["frame_lengths"].tolist(), [data.rows[0]["frames"], data.rows[3]["frames"]])
            self.assertEqual(batch["durations"].sum(1).tolist(), batch["frame_lengths"].tolist())

    def test_stale_or_inconsistent_annotations_are_rejected_explicitly(self):
        c = small_config()
        cases = [
            (dict(edit=lambda r: r.update(input={**r["input"], "layout": "ko-l9"})), "not of layout"),
            (dict(edit=lambda r: r.update(input={**r["input"], "prosody": "prosody-v9"})), "not of layout"),
            (dict(edit=lambda r: r.pop("input")), "not of layout"),
            (dict(edit=lambda r: r.pop("durations")), "without durations"),
            (dict(edit=lambda r: r.update(acoustic="other")), "acoustic feature settings"),
            (dict(edit=lambda r: r.update(annotation="another-run")), "different annotation run"),
            (dict(edit=lambda r: r["durations"].__setitem__(4, r["durations"][4] - 1)), "do not cover the frames"),
            (dict(edit=lambda r: (r["durations"].__setitem__(1, 0), r["durations"].__setitem__(4, r["durations"][4] + 4))), "phoneme without frames"),
            (dict(edit=lambda r: r["tokens"].__setitem__(1, 200)), "invalid token"),
            (dict(complete=False), "incomplete"),
        ]
        for options, message in cases:
            with tempfile.TemporaryDirectory() as directory, self.subTest(message=message):
                manifest = write_annotations(directory, c, "train", **options)
                with self.assertRaisesRegex(ValueError, message):
                    AnnotatedDataset(manifest, c)
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "train.jsonl"
            legacy.write_text(json.dumps({"id": "a", "acoustic": c.acoustic_fingerprint, "path": "a.pt"}) + "\n")
            with self.assertRaisesRegex(ValueError, "not an annotation manifest"):
                AnnotatedDataset(legacy, c)

    def test_voiced_vowels_are_forced_voiced_while_consonants_stay_measured(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_annotations(directory, c, "train")
            data = AnnotatedDataset(manifest, c)
            row = data.rows[0]
            stored_path = Path(directory) / "features" / row["path"]
            stored = torch.load(stored_path, weights_only=True)
            stored["prosody"][:, 1] = 0
            torch.save(stored, stored_path)
            voiced = AnnotatedDataset(manifest, c)[0]["prosody"][:, 1]
            ends = torch.tensor(row["durations"]).cumsum(0)
            starts = ends - torch.tensor(row["durations"])
            spans = {i: slice(int(starts[i]), int(ends[i])) for i in range(len(row["tokens"]))}
            vowels = [i for i, token in enumerate(row["tokens"]) if token in VOWEL_IDS]
            consonants = [i for i, token in enumerate(row["tokens"]) if token not in VOWEL_IDS and row["symbols"].split()[i] != "<sil>"]
            self.assertTrue(vowels)
            for i in vowels:
                self.assertTrue(bool((voiced[spans[i]] == 1).all()), i)
            for i in consonants:
                self.assertEqual(float(voiced[spans[i]].sum()), 0.0, i)

    def test_unicode_separators_are_not_record_boundaries(self):
        c = small_config()
        with tempfile.TemporaryDirectory() as directory:
            manifest = write_annotations(directory, c, "train", edit=lambda r: r.update(text="안녕\u2028하세요\u2029반갑습니다\u0085네"))
            data = AnnotatedDataset(manifest, c)
            self.assertEqual(len(data), 4)
            self.assertEqual(data.rows[0]["text"], "안녕\u2028하세요\u2029반갑습니다\u0085네")

    def test_bucket_sampler_respects_the_frame_budget_and_restores_exactly(self):
        lengths = [50, 60, 400, 410, 55, 900, 65, 420]
        sampler = BucketSampler(lengths, frame_budget=1000, max_batch=3, seed=5, pool=16)
        batches = [sampler.next() for _ in range(40)]
        for batch in batches:
            self.assertLessEqual(len(batch), 3)
            self.assertTrue(len(batch) == 1 or len(batch) * max(lengths[i] for i in batch) <= 1000)
        self.assertEqual({i for b in batches for i in b}, set(range(len(lengths))))
        state = json.loads(json.dumps({"pending": sampler.state()["pending"]}))
        generator = sampler.state()["generator"].clone()
        following = [sampler.next() for _ in range(25)]
        restored = BucketSampler(lengths, frame_budget=1000, max_batch=3, seed=999, pool=16)
        restored.load_state({"generator": generator, "pending": state["pending"]})
        self.assertEqual([restored.next() for _ in range(25)], following)


class PitchTests(unittest.TestCase):
    def test_pitch_is_made_continuous_and_octave_errors_are_distrusted(self):
        pitch = torch.tensor([0.0, 0.0, 0.1, 0.1, 0.8, 0.1, 0.1, 0.0, 0.0, 0.3, 0.3, 0.3, 0.0])
        voiced = torch.tensor([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0.0])
        curve, trusted = continuous_pitch(pitch, voiced)
        self.assertEqual(trusted.tolist(), [0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0])
        torch.testing.assert_close(curve[:7], torch.full((7,), 0.1))
        torch.testing.assert_close(curve[6:10], torch.tensor([0.1, 0.1 + 0.2 / 3, 0.1 + 0.4 / 3, 0.3]))
        self.assertAlmostEqual(float(curve[-1]), 0.3, places=6)
        flat, none = continuous_pitch(torch.zeros(5), torch.zeros(5), default=-0.5)
        self.assertEqual(flat.tolist(), [-0.5] * 5)
        self.assertEqual(float(none.sum()), 0.0)
