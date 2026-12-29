"""Forced alignment of Korean Jamo tokens with a CTC recogniser (annotation and verification only).

The clip's surface Jamo tokens (``L_ㄱ``, ``V_ㅏ``, ``T_ㄴ``) are mapped to a recogniser's CTC labels: MMS_FA via
romanized characters, or any HuggingFace Korean wav2vec2 CTC model whose vocabulary holds the Jamo tokens (or the
same romanized characters). Labels are aligned with CTC Viterbi, merged back to the Jamo tokens, assigned 24 kHz
acoustic frames (``hop`` samples each, 256 by default) and summed so that every clip's durations equal its frame count.
"""
from dataclasses import dataclass
import math
import numpy as np

from ..text import PHONE_SET, PUNCTUATION, SIL, SP, UNK, VOWEL_SET

ALIGNER_CHOICES = ("mms", "wav2vec2")
MMS_MODEL = "torchaudio/pipelines/MMS_FA"
ALIGNER_RATE = 16000
ALIGNER_STRIDE = 320          # samples at 16 kHz: 20 ms
ALIGNER_PAD_FRAMES = 25       # 0.5 s of silence added on both sides before recognition
ALIGNER_CENTER = 200          # a frame's centre: 12.5 ms after its start
ALIGNMENT_VERSION = 7
ALIGNER_PAUSE_FRAMES = 12     # 0.24 s
ALIGNER_PAUSE_DB = 35.0
PAUSING = (SIL, ",", ".", "?", "!", "…")
PAUSE_PRIORITY = (SIL,) + PUNCTUATION + (SP,)
# Every inventory phone is mapped to one or more labels of the recogniser.
MMS_LABELS = {
    "L_ㄱ": ("g",), "L_ㄲ": ("k", "k"), "L_ㄴ": ("n",), "L_ㄷ": ("d",), "L_ㄸ": ("t", "t"),
    "L_ㄹ": ("r",), "L_ㅁ": ("m",), "L_ㅂ": ("b",), "L_ㅃ": ("p", "p"), "L_ㅅ": ("s",),
    "L_ㅆ": ("s", "s"), "L_ㅈ": ("j",), "L_ㅉ": ("j", "j"), "L_ㅊ": ("c", "h"), "L_ㅋ": ("k",),
    "L_ㅌ": ("t",), "L_ㅍ": ("p",), "L_ㅎ": ("h",),
    "V_ㅏ": ("a",), "V_ㅐ": ("e",), "V_ㅑ": ("y", "a"), "V_ㅒ": ("y", "e"), "V_ㅓ": ("e", "o"),
    "V_ㅔ": ("e",), "V_ㅕ": ("y", "e", "o"), "V_ㅖ": ("y", "e"), "V_ㅗ": ("o",), "V_ㅘ": ("w", "a"),
    "V_ㅙ": ("w", "e"), "V_ㅚ": ("w", "e"), "V_ㅛ": ("y", "o"), "V_ㅜ": ("u",), "V_ㅝ": ("w", "e", "o"),
    "V_ㅞ": ("w", "e"), "V_ㅟ": ("w", "i"), "V_ㅠ": ("y", "u"), "V_ㅡ": ("e", "u"), "V_ㅢ": ("e", "u", "i"),
    "V_ㅣ": ("i",),
    "T_ㄱ": ("k",), "T_ㄴ": ("n",), "T_ㄷ": ("t",), "T_ㄹ": ("l",), "T_ㅁ": ("m",), "T_ㅂ": ("p",),
    "T_ㅇ": ("n", "g"),
}
# Labels that do not exist in every variant are spelled with the generic character when needed.
MMS_FALLBACK = {"c": ("k",), "'": ()}


@dataclass(frozen=True)
class AlignmentSettings:
    onset_offset_seconds: float = -0.003   # phone onset relative to the start of its first emission frame
    min_pause_frames: int = 7              # ~75 ms of silence
    silence_below_peak_db: float = 45.0
    silence_above_floor_db: float = 8.0
    silence_ceiling_below_peak_db: float = 30.0
    energy_window: int = 512

    def to_dict(self):
        return {"alignment_version": ALIGNMENT_VERSION, **self.__dict__}


def token_spans(log_probs, labels, blank=0):
    """Inclusive ``(first, last)`` emission frames of every label on the best CTC path."""
    count = len(labels)
    repeats = sum(1 for a, b in zip(labels[:-1], labels[1:]) if a == b)
    if log_probs.shape[0] < count + repeats:
        raise ValueError("audio is too short for this phoneme sequence")
    import torch
    from torchaudio.functional import forced_align
    path, _ = forced_align(torch.from_numpy(np.ascontiguousarray(log_probs, dtype=np.float32))[None],
                           torch.tensor([list(labels)], dtype=torch.long), blank=blank)
    spans, previous = [], blank
    for frame, label in enumerate(path[0].tolist()):
        if label != blank and (previous == blank or label != previous):
            spans.append([frame, frame])
        elif label != blank:
            spans[-1][1] = frame
        previous = label
    if len(spans) != count:
        raise ValueError("forced alignment did not visit every phoneme")
    return [(a, b) for a, b in spans]


def frame_energy_db(wave, hop, window=512):
    """RMS level per acoustic frame, window centred on the frame centre i*hop."""
    frames = len(wave) // hop
    padded = np.pad(np.asarray(wave, dtype=np.float64), (window // 2, window // 2))
    squares = np.concatenate(([0.0], np.cumsum(padded ** 2)))
    starts = np.arange(frames) * hop
    mean = (squares[starts + window] - squares[starts]) / window
    return 10 * np.log10(np.maximum(mean, 1e-12))


def silence_mask(level_db, settings):
    loud, floor = np.percentile(level_db, 95), np.percentile(level_db, 2)
    threshold = min(loud - settings.silence_ceiling_below_peak_db,
                    max(loud - settings.silence_below_peak_db, floor + settings.silence_above_floor_db))
    return level_db < threshold, float(threshold)


def pause_carrier(symbols, group):
    """Index of the token that receives a pause inside a run of non-phone tokens (prefers ``<sil>``)."""
    for wanted in PAUSE_PRIORITY:
        for index in group:
            if symbols[index] == wanted:
                return index
    return group[0]


def assemble(symbols, spans, frames, silent, hop, sample_rate, settings):
    """Durations in acoustic frames for every token (sums to ``frames``)."""
    phones = [i for i, s in enumerate(symbols) if s in PHONE_SET or s == UNK]
    count = len(phones)
    if count != len(spans) or count < 1:
        raise ValueError("phoneme count differs from alignment")
    stride = ALIGNER_STRIDE / ALIGNER_RATE
    emission = np.array([first for first, _ in spans], dtype=np.float64) * stride
    seconds = np.arange(frames) * hop / sample_rate
    keep = np.clip(np.round((emission + ALIGNER_CENTER / ALIGNER_RATE) * sample_rate / hop).astype(np.int64), 0, frames - 1)
    for k in range(1, count):
        keep[k] = max(keep[k], keep[k - 1] + 1)
    if keep[-1] > frames - 1:
        raise ValueError("audio is too short for this phoneme sequence")
    starts = np.minimum(np.searchsorted(seconds, emission + settings.onset_offset_seconds, side="left"), keep)
    starts[0] = 0
    for k in range(1, count):
        starts[k] = max(starts[k], keep[k - 1] + 1)
    token = np.empty(frames, dtype=np.int64)
    bounds = np.append(starts, frames)
    for k in range(count):
        token[bounds[k]:bounds[k + 1]] = phones[k]
    quiet = np.flatnonzero(silent[:keep[0]])
    if quiet.size:
        token[:quiet[-1] + 1] = 0
    quiet = np.flatnonzero(silent[keep[-1] + 1:]) + keep[-1] + 1
    if quiet.size:
        token[quiet[0]:] = len(symbols) - 1
    for k in range(count - 1):
        left, right = phones[k], phones[k + 1]
        if right == left + 1:
            continue
        quiet = np.flatnonzero(silent[keep[k] + 1:keep[k + 1]]) + keep[k] + 1
        if quiet.size < settings.min_pause_frames:
            continue
        token[keep[k] + 1:quiet[0]] = left
        token[quiet[0]:quiet[-1] + 1] = pause_carrier(symbols, range(left + 1, right))
        token[quiet[-1] + 1:keep[k + 1]] = right
    if np.any(np.diff(token) < 0):
        raise ValueError("alignment is not monotonic")
    durations = np.bincount(token, minlength=len(symbols)).astype(np.int64)
    if durations.sum() != frames or np.any(durations[phones] < 1):
        raise ValueError("durations do not cover the acoustic frames")
    return durations


def quality(symbols, durations, spans, token_probability, voiced, hop, sample_rate):
    """Label-free checks of one alignment against the recording itself, for ``annotate.gate``."""
    durations = np.asarray(durations)
    ends = np.cumsum(durations)
    starts = ends - durations
    token_probability = np.asarray(token_probability, dtype=np.float64)
    phone_durations = np.array([d for s, d in zip(symbols, durations) if s in PHONE_SET or s == UNK])

    def voiced_share(wanted):
        total = hits = 0
        for symbol, start, end in zip(symbols, starts, ends):
            if wanted(symbol) and end - start >= 3:
                total += end - start - 2
                hits += float(voiced[start + 1:end - 1].sum())
        return round(hits / total, 4) if total else None

    pause = np.zeros(len(voiced), dtype=bool)
    for symbol, start, end in zip(symbols, starts, ends):
        if symbol not in PHONE_SET and symbol != UNK:
            pause[start:end] = True
    speech_seconds = float((~pause).sum() * hop / sample_rate)
    weak_run = run = 0
    for weak in token_probability < 0.1:
        run = run + 1 if weak else 0
        weak_run = max(weak_run, run)
    return {
        "token_probability_mean": round(float(token_probability.mean()), 4),
        "weak_phone_fraction": round(float((token_probability < 0.1).mean()), 4),
        "weak_run": int(weak_run),
        "max_phone_frames": int(phone_durations.max()),
        "phones_per_second": round(len(phone_durations) / max(speech_seconds, 1e-6), 2),
        "vowel_voiced": voiced_share(lambda s: s in VOWEL_SET),
    }


def pause_cuts(audio):
    """Frame indices that split 16 kHz ``audio`` at the middle of its long pauses, from 0 to its frame count."""
    frames = max(0, (len(audio) - 400) // ALIGNER_STRIDE + 1)
    if frames < 1:
        return [0, max(frames, 0)]
    level = 10 * np.log10(np.mean(audio[:frames * ALIGNER_STRIDE].reshape(frames, ALIGNER_STRIDE) ** 2, axis=1) + 1e-12)
    silent = level < level.max() - ALIGNER_PAUSE_DB
    cuts, f = [0], 0
    while f < frames:
        g = f
        while g < frames and silent[g] == silent[f]:
            g += 1
        if silent[f] and 0 < f and g < frames and g - f >= ALIGNER_PAUSE_FRAMES:
            cuts.append((f + g) // 2)
        f = g
    return cuts + [frames]


class BaseRecognizer:
    """Shared percussion: token-to-label expansion, label decoding and audio frame counting."""

    kind = "base"
    model_id = ""
    revision = ""
    labels = ()
    blank = 0

    def labels_for(self, symbol):
        raise NotImplementedError

    def log_probs(self, wave, sample_rate):
        raise NotImplementedError

    def identity(self):
        return {"kind": self.kind, "model": self.model_id, "revision": self.revision,
                "labels": list(self.labels), "blank": int(self.blank)}

    def encode(self, symbols):
        """``(positions, expanded_labels, owners, per_phone_labels)`` for the phone tokens of ``symbols``."""
        positions, expanded, owners, per_phone = [], [], [], []
        for position, symbol in enumerate(symbols):
            if symbol not in PHONE_SET and symbol != UNK:
                continue
            labels = list(self.labels_for(symbol))
            if not labels:
                raise ValueError(f"recogniser has no label for {symbol}")
            positions.append(position)
            per_phone.append(labels)
            for label in labels:
                expanded.append(label)
                owners.append(len(positions) - 1)
        return positions, expanded, owners, per_phone

    def greedy(self, log_probs):
        """Greedy CTC label indices, collapsed."""
        path = np.asarray(log_probs).argmax(-1)
        out, previous = [], None
        for index in path.tolist():
            if index != previous and index != self.blank:
                out.append(int(index))
            previous = index
        return out

    def text_labels(self, text):
        """Romanized/CTC label string of a Korean text, for comparisons."""
        from ..text import layer1, PHONE_SET as PHONES
        symbols, _ = layer1(text)
        out = []
        for symbol in symbols:
            if symbol in PHONES:
                out.extend(self.labels[i] for i in self.labels_for(symbol))
        return out


class MMSPhoneRecognizer(BaseRecognizer):
    """torchaudio ``MMS_FA``: a 16 kHz wav2vec2 CTC model over romanized multilingual characters."""

    kind = "mms"
    model_id = MMS_MODEL

    def __init__(self, device="cpu"):
        import torch
        import torchaudio
        from torchaudio.pipelines import MMS_FA
        self.torch = torch
        self.device = torch.device(device)
        self.model = MMS_FA.get_model(with_star=False).to(self.device).eval()
        self.labels = tuple(MMS_FA.get_labels(star=None))
        self.vocabulary = {label: index for index, label in enumerate(self.labels)}
        self.blank = self.vocabulary.get("-", 0)
        self.revision = f"torchaudio-{torchaudio.__version__}"
        missing = [symbol for symbol in sorted(PHONE_SET) if any(c not in self.vocabulary for c in MMS_LABELS[symbol])]
        if missing:
            raise ValueError(f"MMS_FA has no label for Korean phones {missing}")

    def labels_for(self, symbol):
        if symbol == UNK:
            return [self.blank]
        try:
            romanized = MMS_LABELS[symbol]
        except KeyError as error:
            raise ValueError(f"unknown Korean phone {symbol!r}") from error
        return [self.vocabulary[c] for c in romanized]

    def _recognize(self, audio):
        torch = self.torch
        pad = ALIGNER_PAD_FRAMES * ALIGNER_STRIDE
        expected = max(1, (len(audio) - 400) // ALIGNER_STRIDE + 1)
        # Extra frames on the right only cover rounding in the convolution stack; the stored slice keeps frame 0 at
        # sample 0 and one frame per 20 ms.
        padded = np.pad(audio.astype(np.float32), (pad, pad + 2 * ALIGNER_STRIDE))
        with torch.inference_mode():
            values = torch.from_numpy(padded)[None].to(self.device)
            output = self.model(values)
            logits = output[0] if isinstance(output, tuple) else getattr(output, "logits", output)
            log_probs = logits[0].float().log_softmax(-1).cpu().numpy()
        if log_probs.shape[0] < ALIGNER_PAD_FRAMES + expected:
            raise ValueError("recogniser returned too few frames")
        return log_probs[ALIGNER_PAD_FRAMES:ALIGNER_PAD_FRAMES + expected]

    def log_probs(self, wave, sample_rate):
        """Log posteriors [frames, labels], one frame per 20 ms."""
        from scipy.signal import resample_poly
        factor = math.gcd(sample_rate, ALIGNER_RATE)
        audio = resample_poly(np.asarray(wave, dtype=np.float64), ALIGNER_RATE // factor, sample_rate // factor)
        cuts = pause_cuts(audio)
        if len(cuts) == 2:
            return self._recognize(audio)
        parts = [self._recognize(audio[a * ALIGNER_STRIDE:b * ALIGNER_STRIDE + 400 - ALIGNER_STRIDE])
                 for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
        if not parts:
            return self._recognize(audio)
        return np.concatenate(parts)

    def label_text(self, indices):
        return "".join(self.labels[int(index)] for index in indices)


class Wav2Vec2PhoneRecognizer(BaseRecognizer):
    """A HuggingFace Korean wav2vec2 CTC model, mapped through Jamo tokens or romanized labels."""

    kind = "wav2vec2"

    def __init__(self, model_id, device="cpu"):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor
        if not model_id:
            raise ValueError("--aligner wav2vec2 needs --aligner-model")
        self.torch = torch
        self.model_id = str(model_id)
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.model = AutoModelForCTC.from_pretrained(self.model_id).to(self.device).eval()
        self.vocabulary = dict(self.tokenizer.get_vocab())
        self.labels = tuple(sorted(self.vocabulary, key=self.vocabulary.get))
        self.blank = int(getattr(self.model.config, "pad_token_id", 0))
        self.revision = str(getattr(self.model.config, "_name_or_path", self.model_id))
        self._label_cache = {}
        missing = []
        for symbol in sorted(PHONE_SET):
            try:
                self.labels_for(symbol)
            except ValueError:
                missing.append(symbol)
        if missing:
            raise ValueError(f"vocabulary of {self.model_id} cannot map Korean phones {missing}; "
                             "use a Jamo/romanized CTC model or --aligner mms")

    def labels_for(self, symbol):
        if symbol in self._label_cache:
            return self._label_cache[symbol]
        if symbol == UNK:
            return [self.blank]
        bare = symbol.split("_", 1)[1] if "_" in symbol else symbol
        candidates = (symbol, bare, bare.upper(), bare.lower())
        for candidate in candidates:
            if candidate in self.vocabulary:
                self._label_cache[symbol] = [int(self.vocabulary[candidate])]
                return self._label_cache[symbol]
        # Fall back to the MMS romanization when the model's vocabulary is Latin CTC.
        ids = []
        for char in MMS_LABELS[symbol]:
            for candidate in (char, char.upper()):
                if candidate in self.vocabulary:
                    ids.append(int(self.vocabulary[candidate]))
                    break
            else:
                raise ValueError(f"vocabulary of {self.model_id} has no label for {symbol} (missing {char!r})")
        self._label_cache[symbol] = ids
        return ids

    def log_probs(self, wave, sample_rate):
        from scipy.signal import resample_poly
        factor = math.gcd(sample_rate, ALIGNER_RATE)
        audio = resample_poly(np.asarray(wave, dtype=np.float64), ALIGNER_RATE // factor, sample_rate // factor)
        pad = ALIGNER_PAD_FRAMES * ALIGNER_STRIDE
        expected = max(1, (len(audio) - 400) // ALIGNER_STRIDE + 1)
        padded = np.pad(audio.astype(np.float32), (pad, pad + 2 * ALIGNER_STRIDE))
        torch = self.torch
        with torch.inference_mode():
            values = torch.from_numpy(padded)[None].to(self.device)
            try:
                output = self.model(values).logits
            except AttributeError:
                output = self.model(values)
            log_probs = output[0].float().log_softmax(-1).cpu().numpy()
        if log_probs.shape[0] < ALIGNER_PAD_FRAMES + expected:
            raise ValueError("recogniser returned too few frames")
        return log_probs[ALIGNER_PAD_FRAMES:ALIGNER_PAD_FRAMES + expected]

    def label_text(self, indices):
        return "".join(self.labels[int(index)] for index in indices)


PhoneRecognizer = MMSPhoneRecognizer


def make_recognizer(kind="mms", model=None, device="cpu"):
    """Build the anchor recogniser for ``--aligner mms|wav2vec2``."""
    kind = (kind or "mms").lower()
    if kind == "mms":
        return MMSPhoneRecognizer(device)
    if kind in ("wav2vec2", "hf"):
        if not model:
            raise ValueError("--aligner wav2vec2 needs --aligner-model (a HuggingFace Korean wav2vec2 CTC repository)")
        return Wav2Vec2PhoneRecognizer(model, device)
    raise ValueError(f"--aligner must be one of {', '.join(ALIGNER_CHOICES)}, not {kind!r}")


def align_utterance(recognizer, symbols, wave, voiced, config, settings):
    """Return ``(durations, qc)`` for one recording of ``symbols`` or raise ``ValueError``."""
    frames = len(wave) // config.hop
    if len(wave) != frames * config.hop or len(voiced) != frames:
        raise ValueError("waveform length must be frames * hop")
    positions, expanded_labels, owners, per_phone = recognizer.encode(symbols)
    if not expanded_labels:
        raise ValueError("no phones to align")
    log_probs = recognizer.log_probs(wave, config.sample_rate)
    if log_probs.shape[1] != len(recognizer.labels):
        raise ValueError("recogniser posteriors do not match its label inventory")
    expanded_spans = token_spans(log_probs, expanded_labels, recognizer.blank)
    probabilities = [[] for _ in positions]
    merged = [None] * len(positions)
    for (a, b), owner, label in zip(expanded_spans, owners, expanded_labels):
        probabilities[owner].append(float(np.exp(log_probs[a:b + 1, label]).mean()))
        if merged[owner] is None:
            merged[owner] = [a, b]
        else:
            merged[owner][1] = b
    token_probability = np.array([float(np.mean(values)) for values in probabilities])
    level = frame_energy_db(wave, config.hop, settings.energy_window)
    silent, _ = silence_mask(level, settings)
    durations = assemble(symbols, [tuple(span) for span in merged], frames, silent, config.hop, config.sample_rate, settings)
    return durations.tolist(), quality(symbols, durations, merged, token_probability, np.asarray(voiced) > 0.5,
                                       config.hop, config.sample_rate)
