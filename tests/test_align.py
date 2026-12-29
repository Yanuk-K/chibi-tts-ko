"""Korean CTC forced alignment and its checks. No recogniser is downloaded: the tests give the alignment emission
frames, or a stand-in recogniser with made-up scores."""
import itertools
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from chibi_tts.config import Config
from chibi_tts.prepare import align
from chibi_tts.prepare.align import (ALIGNER_RATE, ALIGNER_STRIDE, MMS_LABELS, AlignmentSettings, BaseRecognizer,
                                     MMSPhoneRecognizer, align_utterance, assemble, frame_energy_db, pause_carrier,
                                     quality, silence_mask, token_spans)
from chibi_tts.text import PHONE_SET, SYMBOL_TO_ID, UNK, layer1

SETTINGS = AlignmentSettings()
HOP, RATE = 256, 24000


class FakeRecognizer(BaseRecognizer):
    """Every mapped phone has one label emitted at its given 20 ms frame, blank elsewhere."""

    blank = 0
    labels = tuple(f"L{i}" for i in range(12))

    def __init__(self, skins, mapping, frames):
        self.mapping, self.jar = mapping, np.zeros((frames, len(self.labels)), dtype=np.float32)

    def labels_for(self, symbol):
        return self.mapping.get(symbol, [0])

    def log_probs(self, wave, sample_rate):
        return self.jar


def make_fake(symbols, onsets, frames):
    phones = [s for s in symbols if s in PHONE_SET or s == UNK]
    mapping = {}
    for index, symbol in enumerate(dict.fromkeys(phones), start=1):
        mapping[symbol] = [index]
    jar = np.full((frames, 12), np.log(0.01 / max(len(mapping), 1)), dtype=np.float32)
    jar[:, 0] = np.log(0.99)
    for label, frame in enumerate(onsets, start=1):
        jar[frame] = np.log(0.01 / max(len(mapping), 1))
        jar[frame, label] = np.log(0.99)
    recognizer = FakeRecognizer(None, mapping, frames)
    recognizer.jar = jar
    return recognizer


def collapse(path, blank=0):
    out, previous = [], blank
    for label in path:
        if label != blank and label != previous:
            out.append(label)
        previous = label
    return out


class AlignmentTests(unittest.TestCase):
    def test_the_spans_are_those_of_the_best_path_by_exhaustive_search(self):
        rng = np.random.default_rng(3)
        for labels in ([1, 2], [1, 1, 2], [2, 1, 2]):
            log_probs = np.log(rng.dirichlet(np.ones(3), size=7)).astype(np.float32)
            best, best_path = -np.inf, None
            for path in itertools.product(range(3), repeat=7):
                if collapse(path) == labels:
                    score = sum(log_probs[t, s] for t, s in enumerate(path))
                    if score > best:
                        best, best_path = score, path
            spans, previous = [], 0
            for frame, label in enumerate(best_path):
                if label and label != previous:
                    spans.append((frame, frame))
                elif label:
                    spans[-1] = (spans[-1][0], frame)
                previous = label
            self.assertEqual(token_spans(log_probs, labels), spans)
        with self.assertRaises(ValueError):
            token_spans(np.zeros((2, 3), dtype=np.float32), [1, 1])

    def test_durations_follow_emission_onsets_and_cover_every_frame(self):
        symbols = ("<bos>", "L_ㅎ", "V_ㅏ", "<sp>", "L_ㄴ", "V_ㅏ", ",", "<sil>", "L_ㄱ", "V_ㅏ", "?", "<eos>")
        spans = [(10, 10), (15, 16), (30, 30), (34, 34), (70, 70), (75, 75)]
        frames = 190
        silent = np.zeros(frames, dtype=bool)
        silent[:16] = True
        silent[90:120] = True
        silent[170:] = True
        durations = assemble(symbols, spans, frames, silent, HOP, RATE, SETTINGS)
        self.assertEqual(int(durations.sum()), frames)
        self.assertEqual(len(durations), len(symbols))
        self.assertTrue(all(durations[i] >= 1 for i in (1, 2, 4, 5, 8, 9)))
        self.assertEqual(durations[0], 16)
        self.assertEqual(durations[3], 0)
        self.assertEqual(durations[7], 30)                       # SIL carries the interior pause
        self.assertEqual(durations[6], 0)
        self.assertEqual(durations[10], 0)
        self.assertEqual(durations[11], 20)
        start = int(np.ceil((15 * 0.02 + SETTINGS.onset_offset_seconds) * RATE / HOP))
        self.assertEqual(int(durations[:2].sum()), start)
        # A pause between two words with no punctuation goes to <sp>.
        silent = np.zeros(frames, dtype=bool)
        silent[35:50] = True
        symbols2 = ("<bos>", "L_ㅎ", "V_ㅏ", "<sp>", "L_ㄴ", "V_ㅏ", "<eos>")
        spans2 = [(10, 10), (15, 16), (30, 30), (34, 34)]
        durations = assemble(symbols2, spans2, frames, silent, HOP, RATE, SETTINGS)
        self.assertEqual((durations[3], durations[6]), (15, 0))
        self.assertEqual(int(durations.sum()), frames)

    def test_the_pause_goes_to_the_strongest_token_between_two_phones(self):
        symbols = ("L_ㅏ", "<sil>", ",", "?", "<sp>", "L_ㄱ")
        self.assertEqual(pause_carrier(symbols, [1, 2, 3]), 1)     # <sil> outranks punctuation
        self.assertEqual(pause_carrier(symbols, [2, 3]), 2)        # comma outranks <sp>
        self.assertEqual(pause_carrier(symbols, [4]), 4)
        self.assertEqual(pause_carrier(symbols, [3]), 3)

    def test_short_silences_stay_with_phones_and_bad_input_is_rejected(self):
        symbols = ("<bos>", "L_ㄱ", "V_ㅏ", "<sp>", "L_ㄷ", "V_ㅗ", "<eos>")
        spans = [(5, 5), (12, 12), (22, 22), (30, 30)]
        silent = np.zeros(80, dtype=bool)
        silent[28:32] = True
        durations = assemble(symbols, spans, 80, silent, HOP, RATE, SETTINGS)
        self.assertEqual(durations[3], 0)
        self.assertEqual(int(durations.sum()), 80)
        with self.assertRaises(ValueError):
            assemble(symbols, spans[:-1], 80, silent, HOP, RATE, SETTINGS)
        with self.assertRaises(ValueError):
            assemble(symbols, [(0, 0), (1, 1), (2, 2), (3, 3)], 3, np.zeros(3, dtype=bool), HOP, RATE, SETTINGS)

    def test_multiple_labels_for_one_jamo_merge_into_one_token_duration(self):
        symbols = ("<bos>", "V_ㅓ", "<eos>")
        recognizer = make_fake(("V_ㅓ",), [5], 30)
        recognizer.mapping["V_ㅓ"] = [1, 2]
        jar = np.full((30, 12), np.log(0.01), dtype=np.float32)
        jar[:, 0] = np.log(0.99)
        jar[5] = np.log(0.01)
        jar[5, 1] = np.log(0.99)
        jar[8] = np.log(0.01)
        jar[8, 2] = np.log(0.99)
        recognizer.jar = jar
        c = Config(voices=("sunhi",))
        wave = np.zeros(100 * c.hop, dtype=np.float32)
        voiced = np.ones(100, dtype=np.float32)
        durations, qc = align_utterance(recognizer, symbols, wave, voiced, c, SETTINGS)
        self.assertEqual(sum(durations), 100)
        self.assertEqual(len(durations), 3)
        self.assertGreater(durations[1], 0)
        self.assertGreater(qc["token_probability_mean"], 0.9)

    def test_alignment_with_a_stand_in_recogniser(self):
        c = Config(voices=("sunhi",))
        symbols = layer1("가노.")[0]
        frames = 120
        wave = np.zeros(frames * c.hop, dtype=np.float32)
        time = np.arange(frames * c.hop) / c.sample_rate
        speech = (time > 0.3) & (time < 0.95)
        wave[speech] = (0.3 * np.sin(2 * np.pi * 220 * time[speech])).astype(np.float32)
        voiced = speech[::c.hop][:frames].astype(np.float32)
        phones = [s for s in symbols if s in PHONE_SET]
        onsets = [16 + 6 * i for i in range(len(phones))]
        recognizer = make_fake(symbols, onsets, int(len(wave) / c.sample_rate * 50))
        durations, qc = align_utterance(recognizer, symbols, wave, voiced, c, SETTINGS)
        self.assertEqual(sum(durations), frames)
        self.assertEqual(len(durations), len(symbols))
        self.assertTrue(all(d >= 1 for s, d in zip(symbols, durations) if s in PHONE_SET))
        self.assertGreater(durations[0], 20)
        self.assertGreater(qc["token_probability_mean"], 0.9)
        with self.assertRaises(ValueError):
            align_utterance(recognizer, symbols, wave[:-1], voiced, c, SETTINGS)

    def test_a_recording_is_heard_between_its_pauses_without_losing_a_frame(self):
        class Local(torch.nn.Module):
            dtype = torch.float32

            def forward(self, values):
                frames = values[0].unfold(0, 400, align.ALIGNER_STRIDE)
                return SimpleNamespace(logits=torch.stack((frames.mean(1), frames.abs().max(1).values, frames[:, 0]), -1)[None])
        recognizer = object.__new__(align.MMSPhoneRecognizer)
        recognizer.torch, recognizer.device, recognizer.model = torch, torch.device("cpu"), Local()
        recognizer.labels, recognizer.blank = tuple("-ab"), 0
        rng = np.random.default_rng(3)
        speech = lambda seconds: rng.normal(0, 0.1, int(16000 * seconds))
        pause = lambda seconds: np.zeros(int(16000 * seconds))
        wave = np.concatenate((speech(1.3), pause(0.5), speech(2.1), pause(0.15), speech(0.7), pause(0.6), speech(1.05)))
        self.assertEqual(len(align.pause_cuts(wave)), 4)
        whole = recognizer._recognize(wave)
        heard = recognizer.log_probs(wave, 16000)
        self.assertEqual(heard.shape, whole.shape)
        np.testing.assert_allclose(heard, whole, rtol=0, atol=1e-6)
        single = speech(3.0)
        np.testing.assert_allclose(recognizer.log_probs(single, 16000), recognizer._recognize(single), rtol=0, atol=0)

    def test_every_korean_phone_maps_to_mms_labels(self):
        from torchaudio.pipelines import MMS_FA
        labels = set(MMS_FA.get_labels(star=None))
        self.assertEqual(set(MMS_LABELS), set(PHONE_SET))
        for phone, chars in MMS_LABELS.items():
            self.assertTrue(set(chars) <= labels, (phone, chars))
            self.assertTrue(chars, phone)
        self.assertTrue(MMS_FA.sample_rate == ALIGNER_RATE == 16000)
        self.assertEqual(ALIGNER_STRIDE / ALIGNER_RATE, 0.02)

    def test_energy_silence_detection(self):
        wave = np.zeros(HOP * 100)
        wave[HOP * 30:HOP * 70] = 0.3 * np.sin(np.arange(HOP * 40) * 0.2)
        wave += 1e-4 * np.random.default_rng(0).standard_normal(len(wave))
        level = frame_energy_db(wave, HOP)
        silent, threshold = silence_mask(level, SETTINGS)
        self.assertEqual(len(level), 100)
        self.assertTrue(silent[:28].all() and silent[72:].all())
        self.assertFalse(silent[31:69].any())
        self.assertLess(threshold, -30)

    def test_weak_run_counts_consecutive_weak_phones(self):
        symbols = ["<bos>", "L_ㅎ", "V_ㅏ", "L_ㄴ", "V_ㅏ", "<eos>"]
        phones = len(symbols) - 2
        durations = [2] + [3] * phones + [2]
        frames = sum(durations)
        spans = [(i, i) for i in range(phones)]
        voiced = np.ones(frames, dtype=bool)
        for weak, expected in (([], 0), ([0, 1, 2], 3), ([0, 2, 4], 1), ([2, 3], 2)):
            probabilities = [0.01 if i in weak else 0.9 for i in range(phones)]
            qc = quality(symbols, durations, spans, probabilities, voiced, 256, 24000)
            self.assertEqual(qc["weak_run"], expected, weak)
