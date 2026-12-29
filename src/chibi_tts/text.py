"""What the model reads: Korean text normalization, G2P, positional Jamo tokens and prosody classes.

Layer 1 of layout ``ko-l1-1`` is a sentence between ``<bos>`` and ``<eos>``: every surface Hangul syllable is
decomposed into positional Jamo tokens (``L_`` onset, ``V_`` vowel, ``T_`` neutralized coda), words are separated by
``<sp>``, punctuation by its own token, and a pause carrier ``<sil>`` follows each punctuation mark. Every token carries
one of four intonation classes (0 statement, 1 continuation, 2 question, 3 exclamation) read from its clause ending.

The G2P is deterministic pure Python: it normalizes numbers, units and punctuation, then applies the standard Korean
phonological rules (palatalization, ㅎ coalescence/deletion, double-coda simplification, liaison, coda neutralization,
tensification, nasalization and liquidization) before decomposing the surface syllables.
"""
from dataclasses import dataclass
import re

from .g2p import (CODAS_FULL, FINAL_CODAS, HANGUL_FIRST, HANGUL_LAST, ONSETS, VOWELS_JAMO, _CLOSING, _OPENING,
                  _STRAY, _TRAILING_MARKS, decompose, decompose_text, g2p, is_hangul, jamo_tokens, native_korean,
                  normalize, pronounce_word, sino_korean)

LAYOUT = "ko-l1-1"
PROSODY = "ko-intonation-v1"
DEVOICE = "none"
PITCH_VALUES = 4
STATEMENT, CONTINUATION, QUESTION, EXCLAMATION = 0, 1, 2, 3

PAD, BOS, EOS, SIL, SP, UNK = "<pad>", "<bos>", "<eos>", "<sil>", "<sp>", "<unk>"
PUNCTUATION = (",", ".", "?", "!", "…")

ONSETS = tuple("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
VOWELS_JAMO = tuple("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
CODAS_FULL = tuple("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
FINAL_CODAS = ("ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅇ")
# The silent onset ㅇ has no token: a vowel's first frame is its onset, which keeps CTC alignment clean.
ONSET_TOKENS = tuple(f"L_{j}" for j in ONSETS if j != "ㅇ")
VOWEL_TOKENS = tuple(f"V_{j}" for j in VOWELS_JAMO)
CODA_TOKENS = tuple(f"T_{j}" for j in FINAL_CODAS)
PHONES = ONSET_TOKENS + VOWEL_TOKENS + CODA_TOKENS
SYMBOLS = (PAD, BOS, EOS, SIL, SP, UNK) + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES)
VOWELS = VOWEL_TOKENS
VOWEL_SET = frozenset(VOWELS)
VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)
MORA_END = frozenset(VOWELS)
FINAL = (".", "?", "!", "…", EOS)
LAYER1_SYMBOLS = frozenset(SYMBOLS) - {PAD, UNK}

HANGUL_FIRST, HANGUL_LAST = 0xAC00, 0xD7A3


def identity():
    """What a model reads, as checkpoints and annotations record it."""
    return {"layout": LAYOUT, "devoice": DEVOICE, "prosody": PROSODY, "symbols": list(SYMBOLS),
            "pitch_values": PITCH_VALUES}


def annotation_identity():
    return {"layout": LAYOUT, "devoice": DEVOICE, "prosody": PROSODY, "symbols": list(SYMBOLS)}


_PUNCT_CLASS = {",": CONTINUATION, "…": CONTINUATION, ".": STATEMENT, "?": QUESTION, "!": EXCLAMATION}


def layer1(text):
    """``(symbols, intonation)`` of ``text``: layer 1 of layout ``ko-l1-1``; raises NothingToRead when empty."""
    normalized = normalize(text)
    tokens, need_space = [], False
    for piece in re.findall(r"[\uac00-\ud7a3]+|[,.!?…]|\s+", normalized):
        if piece[0] in ",.!?…":
            if tokens and tokens[-1] == SP:
                tokens.pop()
            tokens.extend(list(piece))
            need_space = False
        elif piece.isspace():
            need_space = True
        else:
            if need_space and tokens and tokens[-1] not in PUNCTUATION:
                tokens.append(SP)
            need_space = False
            tokens.extend(jamo_tokens(pronounce_word(piece)))
    with_pauses = []
    for index, symbol in enumerate(tokens):
        with_pauses.append(symbol)
        if symbol in PUNCTUATION and (index + 1 == len(tokens) or tokens[index + 1] not in PUNCTUATION):
            with_pauses.append(SIL)
    if not any(symbol in PHONE_SET for symbol in with_pauses):
        raise NothingToRead("nothing to read")
    symbols, stress = [BOS], [STATEMENT]
    clause = []
    for symbol in with_pauses:
        clause.append(symbol)
        if symbol == SIL:
            ending = next((s for s in reversed(clause) if s in PUNCTUATION), None)
            value = _PUNCT_CLASS.get(ending, STATEMENT)
            symbols.extend(clause)
            stress.extend([value] * len(clause))
            clause = []
    if clause:
        ending = next((s for s in reversed(clause) if s in PUNCTUATION), None)
        value = _PUNCT_CLASS.get(ending, STATEMENT)
        symbols.extend(clause)
        stress.extend([value] * len(clause))
    symbols.append(EOS)
    stress.append(STATEMENT)
    return tuple(symbols), tuple(stress)


class NothingToRead(ValueError):
    """The text has no Korean syllable to read."""


@dataclass(frozen=True)
class Reading:
    symbols: tuple
    pitch: tuple


class KoreanReader:
    """Pure-Python Korean reader; the only front end of the Korean model."""

    def read(self, text):
        symbols, pitch = layer1(text)
        return Reading(symbols, pitch)


def reader(folder=None, words=None, device="cpu"):
    """The Korean reader. The arguments are accepted for API compatibility and ignored."""
    return KoreanReader()


def read(reader, text):
    """``text`` read by ``reader`` as layer 1 ``(symbols, pitch)``, or None when it has nothing to read."""
    try:
        reading = reader.read(text)
    except NothingToRead:
        return None
    return tuple(reading.symbols), tuple(reading.pitch)


def reading(reader, text):
    """The phone tokens of ``text`` without pauses or punctuation."""
    layer = read(reader, text)
    return [s for s in layer[0] if s in PHONE_SET] if layer else []


def _layer1_valid(symbols, pitch):
    if not symbols or symbols[0] != BOS or symbols[-1] != EOS or not any(s in PHONE_SET for s in symbols):
        raise ValueError("layer 1 runs from <bos> to <eos> with phonemes between")
    strange = sorted(set(symbols) - LAYER1_SYMBOLS)
    if strange:
        raise ValueError(f"not symbols of layer 1 of {LAYOUT}: {strange}")
    if len(symbols) != len(pitch) or any(not 0 <= p < PITCH_VALUES for p in pitch):
        raise ValueError(f"every token has an intonation value from 0 to {PITCH_VALUES - 1}")


def model_input(symbols, pitch):
    """Layer 1 -> ``(symbols, ids, stress)`` as the model reads them."""
    symbols, pitch = tuple(symbols), tuple(int(p) for p in pitch)
    _layer1_valid(symbols, pitch)
    return symbols, tuple(SYMBOL_TO_ID[s] for s in symbols), pitch


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def character_error_rate(reference, hypothesis):
    """CER over normalized Korean characters without spaces or punctuation."""
    def clean(text):
        return "".join(char for char in normalize(text) if is_hangul(char))
    ref = clean(reference)
    return edit_distance(ref, clean(hypothesis)) / max(len(ref), 1)


def jamo_error_rate(reference, hypothesis):
    """Jamo phoneme error rate between two texts."""
    truth = decompose_text(reference)
    return edit_distance(truth, decompose_text(hypothesis)) / max(len(truth), 1)


def phoneme_error_rate(reader, script, transcript):
    """Edit distance between the Jamo readings of ``script`` and ``transcript`` per phone of the script."""
    truth = reading(reader, script)
    return edit_distance(truth, reading(reader, transcript)) / max(len(truth), 1)


# --- Sentences and pieces -----------------------------------------------------------------------------------

_JS_SPACE = "\t\n\x0b\x0c\r \xa0  -     　﻿"
_SPACE = re.compile(f"[{_JS_SPACE}]+")
_ENDS = ".!?…。！？．"
_OPENING_ALL = _OPENING + "("
_CLOSING_ALL = _CLOSING + ")"
_CLAUSE_END = re.compile(r"(?<=[,;:，；：])")
_TEXT_END = re.compile(f"[{_JS_SPACE}]+$")


def _decimal_point(chars, i):
    return chars[i] in ".．" and 0 < i < len(chars) - 1 and chars[i - 1].isdecimal() and chars[i + 1].isdecimal()


def sentences(text):
    """The sentences of ``text``. A sentence ends after . ! ? … (outside brackets), with trailing brackets and marks,
    and at line breaks. Parts without a letter or digit join the sentence before them."""
    parts = []
    for line in re.split(r"[\r\n]+", text):
        chars = list(_SPACE.sub(" ", line).strip(" "))
        current, depth, ended = "", 0, False
        for i, char in enumerate(chars):
            if ended and (char in _CLOSING_ALL or char in _ENDS):
                parts[-1] += char
                continue
            ended = False
            current += char
            if char in _OPENING_ALL:
                depth += 1
            elif char in _CLOSING_ALL and depth:
                depth -= 1
            elif char in _ENDS and not depth and not _decimal_point(chars, i):
                parts.append(current)
                current, ended = "", True
        if current.strip(" "):
            parts.append(current)
    merged = []
    for part in parts:
        if merged and not any(char.isalnum() for char in part):
            merged[-1] += part
        else:
            merged.append(part)
    return [part.strip(" ") for part in merged if any(char.isalnum() for char in part)]


def finished(text):
    """``text`` with ``.`` added when it ends without a final mark."""
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    marked = body.rstrip(_CLOSING_ALL)[-1:] in _TRAILING_MARKS
    return text if marked else body + "."


def shorter(text):
    """``text`` cut after commas and the like, else in two halves; ``[]`` for a single character."""
    pieces = [piece for piece in _CLAUSE_END.split(text) if piece]
    if len(pieces) > 1:
        return pieces
    if len(text) < 2:
        return []
    half = (len(text) + 1) // 2
    return [text[:half], text[half:]]
