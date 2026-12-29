"""Quality checks for the CC0-1.0 Korean corpus used by training and ``add-voice``.

The checks use only the standard library and an independent Hangul decomposition, so they stay meaningful even when
``chibi_tts.text`` is being changed by another workstream.
"""
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS = REPO_ROOT / "src" / "chibi_tts" / "corpus" / "texts.jsonl"
LICENSE = REPO_ROOT / "src" / "chibi_tts" / "corpus" / "LICENSE"
GENERATOR = REPO_ROOT / "scripts" / "generate_korean_corpus.py"

ONSETS = tuple("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
VOWELS = tuple("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
CODAS_FULL = tuple("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
SURFACE_CODAS = frozenset("ㄱㄴㄷㄹㅁㅂㅇ")
DOUBLE_CODAS = frozenset("ㄳㄵㄶㄺㄻㄼㄽㄾㄿㅀㅄ")
NEUTRALIZE = {
    "ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄴ": "ㄴ",
    "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
    "ㄹ": "ㄹ", "ㅁ": "ㅁ", "ㅂ": "ㅂ", "ㅍ": "ㅂ", "ㅇ": "ㅇ",
    "ㄳ": "ㄱ", "ㄵ": "ㄴ", "ㄶ": "ㄴ", "ㄺ": "ㄱ", "ㄻ": "ㅁ", "ㄼ": "ㄹ", "ㄽ": "ㄹ",
    "ㄾ": "ㄹ", "ㄿ": "ㅂ", "ㅀ": "ㄹ", "ㅄ": "ㅂ",
}
EXPECTED_KEYS = {"text_id", "text", "split", "voices", "topic", "style", "morae", "origin", "source_license"}
EXPECTED_STYLES = {"해요체", "합쇼체", "반말", "질문", "감탄"}
EXPECTED_TOPICS = {
    "일상", "대화", "감정", "AI 동반자", "뉴스", "정보", "숫자", "쇼핑", "음식", "여행",
    "날씨", "건강", "교통", "기술", "문화", "학교", "직장", "가족", "취미", "반려동물",
}
ALLOWED_CHARACTERS = re.compile(r"^[가-힣0-9A-Za-z ,.!?…%℃\-]+$")
UNIT_TOKENS = {
    "m", "km", "kg", "cm", "mm", "ml", "L", "GB", "MB", "KB", "TB", "Hz", "kHz", "MHz", "GHz",
}

# Canonical 표준발음법 example words that must be present in the corpus for each rule.
RULE_MARKERS = {
    "liaison": ["꽃이", "옷을", "밥을", "책을", "음악을", "부엌에", "밭에", "앞에", "물이",
                "밤이", "꽃을", "옷이", "낮에"],
    "coda_neutralization": ["꽃", "옷", "낮", "밭", "부엌", "앞", "밖", "히읗", "잎", "숲", "옆", "끝"],
    "nasalization": ["국물", "먹는", "합니다", "국민", "백만", "앞문", "꽃나무", "집념", "국립",
                     "협력", "꿈", "한국말"],
    "liquidization": ["신라", "한라산", "전라도", "전라북도", "칼날", "물난리", "난로", "천리",
                      "설날", "실내", "달나라", "물놀이"],
    "palatalization": ["같이", "굳이", "끝이", "밭이", "해돋이", "미닫이", "붙이다", "굳히", "닫히",
                       "걷히", "묻히"],
    "tensification": ["학교", "국수", "책상", "옷장", "꽃집", "밥상", "낮잠", "국밥", "국가", "역시",
                      "책가방", "옷걸이", "합격", "꽃다발", "밭둑", "앞길", "좁다", "먹다", "축구",
                      "숙제", "옷감"],
    "aspiration_h_deletion": ["좋다", "놓고", "많다", "싫다", "않다", "끓다", "넣다", "쌓다",
                              "좋아요", "놓아요", "많아요", "싫어요", "괜찮아요", "않아요", "넣어요",
                              "쌓여요", "축하", "입학", "백화점", "못해요", "많이"],
    "double_coda": ["읽다", "읽고", "읽어", "앉다", "앉아", "많아요", "삶의", "삶이", "값이", "넋",
                    "몫", "여덟", "넓다", "넓어요", "짧다", "짧아요", "닭", "닭고기", "흙", "흙이",
                    "핥다", "핥아", "읊다", "읊어", "밟다", "밟아", "젊다", "젊어요", "굶다", "굶어요",
                    "없어요", "없다", "없이", "외곬", "끓다"],
}
CONTEXT_MINIMUMS = {
    "liaison": 1000,
    "coda_neutralization": 1000,
    "nasalization": 300,
    "liquidization": 50,
    "palatalization": 20,
    "tensification": 500,
    "aspiration_h_deletion": 500,
    "double_coda": 200,
}
COMMON_LOANWORDS = [
    "컴퓨터", "이메일", "스마트폰", "노트북", "카페", "태블릿", "인터넷", "프린터", "카메라", "이어폰",
    "충전기", "리모컨", "텔레비전", "스피커", "스마트워치", "텀블러", "커피", "아메리카노", "라테", "케이크",
    "아이스크림", "피자", "샐러드", "파스타", "햄버거", "주스", "초콜릿", "쇼핑몰", "쇼핑백", "슈퍼마켓",
    "세트", "메뉴", "영화관", "프로젝트", "스트레스", "스포츠", "축구", "야구", "버스", "택시", "지하철",
    "엘리베이터", "에스컬레이터", "아파트", "호텔", "공항", "테니스", "피아노", "드라마", "라디오", "뉴스",
    "뮤지컬", "콘서트", "팬", "앨범", "포스터", "달력", "노트", "펜", "핸드백", "티셔츠", "청바지", "스웨터",
    "코트", "비타민", "와플", "도넛", "베이글", "샌드위치", "스프", "스테이크", "와인", "요거트", "바나나",
    "버터", "치즈", "올리브", "레몬", "토마토", "액자", "기타",
]


def decompose(syllable):
    code = ord(syllable) - 0xAC00
    if not 0 <= code < 11172:
        raise ValueError(f"not a Hangul syllable: {syllable!r}")
    return (ONSETS[code // 588], VOWELS[(code % 588) // 28],
            None if code % 28 == 0 else CODAS_FULL[code % 28 - 1])


def compose(onset, vowel, coda=None):
    return chr(0xAC00 + ONSETS.index(onset) * 588 + VOWELS.index(vowel) * 28 +
               (0 if coda is None else CODAS_FULL.index(coda) + 1))


def is_hangul(char):
    return 0xAC00 <= ord(char) <= 0xD7A3


def hangul_chars(text):
    return [char for char in text if is_hangul(char)]


def length_bin(length):
    return min(50, (length // 10) * 10)


@pytest.fixture(scope="module")
def rows():
    raw = CORPUS.read_bytes()
    text = raw.decode("utf-8")
    assert text.endswith("\n")
    assert "\n\n" not in text
    return [json.loads(line) for line in text.splitlines()]


@pytest.fixture(scope="module")
def stats(rows):
    onsets, vowels, codas_full, codas_surface = set(), set(), set(), set()
    onset_vowel_pairs, coda_onset_pairs, syllable_types = set(), set(), set()
    contexts = Counter()
    marker_hits = {rule: {marker: 0 for marker in markers} for rule, markers in RULE_MARKERS.items()}
    for row in rows:
        text = row["text"]
        for char in hangul_chars(text):
            onset, vowel, coda = decompose(char)
            onsets.add(onset)
            vowels.add(vowel)
            syllable_types.add((onset, vowel, coda))
            if coda is not None:
                codas_full.add(coda)
                codas_surface.add(NEUTRALIZE[coda])
                if coda not in SURFACE_CODAS:
                    contexts["coda_neutralization"] += 1
                if coda in DOUBLE_CODAS:
                    contexts["double_coda"] += 1
        for run in re.findall(r"[가-힣]+", text):
            syllables = [decompose(char) for char in run]
            for (onset, vowel, coda), (next_onset, next_vowel, _) in zip(syllables, syllables[1:]):
                onset_vowel_pairs.add((onset, vowel))
                coda_onset_pairs.add((coda, next_onset))
                if coda in ("ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ") and next_onset == "ㅇ":
                    contexts["liaison"] += 1
                if ((coda in ("ㄱ", "ㄷ", "ㅂ") and next_onset in ("ㄴ", "ㅁ")) or
                        (coda in ("ㄱ", "ㄷ", "ㅂ") and next_onset == "ㄹ") or
                        (coda in ("ㅇ", "ㅁ") and next_onset == "ㄹ")):
                    contexts["nasalization"] += 1
                if (coda == "ㄴ" and next_onset == "ㄹ") or (coda == "ㄹ" and next_onset == "ㄴ"):
                    contexts["liquidization"] += 1
                if ((coda in ("ㄷ", "ㅌ") and next_onset == "ㅇ" and next_vowel == "ㅣ") or
                        (coda in ("ㄷ", "ㅌ") and next_onset == "ㅎ" and next_vowel == "ㅣ")):
                    contexts["palatalization"] += 1
                if coda in ("ㅎ", "ㄶ", "ㅀ") or (next_onset == "ㅎ" and coda is not None):
                    contexts["aspiration_h_deletion"] += 1
                if coda is not None and NEUTRALIZE[coda] in ("ㄱ", "ㄷ", "ㅂ") and \
                        next_onset in ("ㄱ", "ㄷ", "ㅂ", "ㅅ", "ㅈ"):
                    contexts["tensification"] += 1
        for rule, markers in RULE_MARKERS.items():
            for marker in markers:
                if marker in text:
                    marker_hits[rule][marker] += 1
    return {
        "onsets": onsets, "vowels": vowels, "codas_full": codas_full, "codas_surface": codas_surface,
        "onset_vowel_pairs": onset_vowel_pairs, "coda_onset_pairs": coda_onset_pairs,
        "syllable_types": syllable_types, "contexts": contexts, "marker_hits": marker_hits,
    }


def test_corpus_schema_matches_chibi_tts_jsonl(rows):
    assert len(rows) >= 3000
    assert len({row["text_id"] for row in rows}) == len(rows)
    for row in rows:
        assert set(row) == EXPECTED_KEYS, row["text_id"]
        assert isinstance(row["text_id"], str) and row["text_id"]
        assert isinstance(row["text"], str) and row["text"]
        assert row["split"] in {"train", "validation", "test"}
        assert isinstance(row["voices"], list) and row["voices"]
        assert all(isinstance(voice, str) and voice for voice in row["voices"])
        assert isinstance(row["topic"], str) and row["topic"]
        assert isinstance(row["style"], str) and row["style"]
        assert isinstance(row["morae"], int) and not isinstance(row["morae"], bool)
        assert row["origin"] == "chibi-tts-ko corpus (written for this project)"
        assert row["source_license"] == "CC0-1.0"
        assert re.fullmatch(r"ko-\d{4}", row["text_id"])


def test_corpus_is_unique_clean_utf8_and_nfc(rows):
    texts = [row["text"] for row in rows]
    assert len(texts) == len(set(texts)), "duplicate sentences"
    assert len({re.sub(r"\s+", " ", text) for text in texts}) == len(rows)
    for row in rows:
        text = row["text"]
        assert unicodedata.is_normalized("NFC", text), row["text_id"]
        assert unicodedata.normalize("NFC", text) == text
        assert "  " not in text and text == text.strip()
        assert ALLOWED_CHARACTERS.fullmatch(text), (row["text_id"], text)
        for token in re.findall(r"[A-Za-z]+", text):
            assert token in UNIT_TOKENS, (row["text_id"], token)
        assert not any(0x3040 <= ord(char) <= 0x30FF for char in text)  # no kana
        assert not any(0x4E00 <= ord(char) <= 0x9FFF for char in text)  # no Hanja
        assert not any(ord(char) < 0x20 for char in text)
        assert row["morae"] == len(hangul_chars(text))
        assert 10 <= row["morae"] <= 60


def test_corpus_license_is_cc0_1_0():
    text = LICENSE.read_text(encoding="utf-8")
    assert "CC0 1.0 Universal" in text
    assert "CC0-1.0" in text
    assert "public domain" in text.lower()
    assert "Creative Commons" in text


def test_sentence_length_distribution_is_balanced(rows):
    lengths = [len(hangul_chars(row["text"])) for row in rows]
    assert min(lengths) == 10
    assert max(lengths) <= 60
    bins = Counter(length_bin(length) for length in lengths)
    assert set(bins) == {10, 20, 30, 40, 50}
    for bucket in (10, 20, 30, 40, 50):
        assert bins[bucket] * 100 >= len(rows) * 8, (bucket, bins[bucket], len(rows))
    assert max(bins.values()) * 100 <= len(rows) * 35
    assert 20 <= sum(lengths) / len(rows) <= 35


def test_full_hangul_inventory_and_diverse_transitions(rows, stats):
    assert stats["onsets"] == set(ONSETS)
    assert stats["vowels"] == set(VOWELS)
    assert stats["codas_surface"] == SURFACE_CODAS
    assert stats["codas_full"] == set(CODAS_FULL)
    assert len(stats["onset_vowel_pairs"]) >= 150
    assert len(stats["coda_onset_pairs"]) >= 120
    assert len(stats["syllable_types"]) >= 400


def test_all_major_phonological_rule_contexts_are_covered(rows, stats):
    for rule, markers in RULE_MARKERS.items():
        missing = [marker for marker in markers if stats["marker_hits"][rule][marker] == 0]
        assert not missing, (rule, missing)
        assert stats["contexts"][rule] >= CONTEXT_MINIMUMS[rule], (rule, stats["contexts"][rule])


def test_punctuation_pauses_and_register_categories(rows):
    texts = [row["text"] for row in rows]
    assert sum("." in text for text in texts) >= 3000
    assert sum("," in text for text in texts) >= 500
    assert sum("…" in text for text in texts) >= 30
    assert sum(text.endswith("?") for text in texts) >= 80
    assert sum(text.endswith("!") for text in texts) >= 50

    styles = Counter(row["style"] for row in rows)
    assert set(styles) == EXPECTED_STYLES
    assert styles["해요체"] >= 1000
    assert styles["합쇼체"] >= 200
    assert styles["반말"] >= 100
    assert styles["질문"] >= 80
    assert styles["감탄"] >= 50
    for row in rows:
        assert (row["style"] == "질문") == row["text"].endswith("?"), row["text_id"]
        assert (row["style"] == "감탄") == row["text"].endswith("!"), row["text_id"]

    assert sum(bool(re.search(r"(습니다|합니다|입니다|됩니다|하십시오)\.$", text)) for text in texts) >= 200
    assert sum(bool(re.search(r"요[.!?…]?$", text)) for text in texts) >= 1500
    assert sum(bool(re.search(r"(다|야|어|지|네|자|래|줘|마|봐|돼)[.!?…]?$", text)) for text in texts) >= 150


def test_topics_include_companion_news_information_and_everyday_life(rows):
    topics = Counter(row["topic"] for row in rows)
    assert set(topics) == EXPECTED_TOPICS
    for topic in EXPECTED_TOPICS:
        assert topics[topic] >= 30, (topic, topics[topic])
    assert topics["AI 동반자"] >= 100
    assert topics["감정"] >= 50
    assert topics["뉴스"] + topics["정보"] + topics["날씨"] >= 300
    companion = [row["text"] for row in rows if row["topic"] in ("AI 동반자", "감정", "대화")]
    assert sum(bool(re.search(r"(당신|함께|기분|마음|걱정|응원|이야기)", text)) for text in companion) >= 150


def test_numbers_dates_times_prices_counters_and_units(rows):
    texts = [row["text"] for row in rows]
    assert sum(bool(re.search(r"[0-9]", text)) for text in texts) >= 250
    assert sum(bool(re.search(r"\d+시", text)) for text in texts) >= 40
    assert sum(bool(re.search(r"\d+(년|월|일)", text)) for text in texts) >= 80
    assert sum(bool(re.search(r"\d[\d,]*원", text)) for text in texts) >= 40
    assert sum(bool(re.search(r"\d+\s*(시|개|명|마리|잔|병|권|장|살|번)", text)) for text in texts) >= 40
    assert sum(bool(re.search(r"\d+\s*(년|월|일|분|초|층|호|원|달러|유로|인치)", text)) for text in texts) >= 150
    assert sum(bool(re.search(r"\d+(?:\.\d+)?%", text)) for text in texts) >= 3
    assert sum(bool(re.search(r"-?\d+(?:\.\d+)?℃", text)) for text in texts) >= 3
    assert sum(bool(re.search(r"\d+(?:[.,]\d+)?(?:km|kg|cm|ml|L|GB|MB|인치)", text)) for text in texts) >= 10
    # Native and Sino-Korean readings are both exercised by digit + counter pairs.
    assert sum("시 " in text and bool(re.search(r"\d+시 ", text)) for text in texts) >= 20
    assert sum(bool(re.search(r"\d+월", text)) for text in texts) >= 20


def test_everyday_hangul_loanwords_are_present(rows):
    texts = [row["text"] for row in rows]
    present = {word for word in COMMON_LOANWORDS if any(word in text for text in texts)}
    assert len(present) >= 30
    assert {"컴퓨터", "스마트폰", "커피", "카페", "인터넷", "프로젝트"} <= present
    assert sum(any(word in text for word in COMMON_LOANWORDS) for text in texts) >= 150


def test_splits_support_training_and_700_sentence_add_voice(rows):
    splits = Counter(row["split"] for row in rows)
    assert set(splits) == {"train", "validation", "test"}
    assert splits["train"] >= 2500
    assert splits["validation"] >= 150
    assert splits["test"] >= 100
    assert splits["train"] >= 700                  # add-voice default training sentences
    assert splits["validation"] >= 24 and splits["test"] >= 24  # add-voice default held-out
    for split in ("train", "validation", "test"):
        styles = {row["style"] for row in rows if row["split"] == split}
        assert len(styles) >= 4, (split, styles)
        assert len({row["topic"] for row in rows if row["split"] == split}) >= 15


def test_decomposition_helpers_cover_all_modern_syllables():
    assert len(ONSETS) * len(VOWELS) * (len(CODAS_FULL) + 1) == 11172
    for code in range(11172):
        syllable = chr(0xAC00 + code)
        onset, vowel, coda = decompose(syllable)
        assert compose(onset, vowel, coda) == syllable


def test_generator_is_deterministic_and_matches_committed_corpus(tmp_path):
    output = tmp_path / "texts.jsonl"
    result = subprocess.run(
        [sys.executable, str(GENERATOR), "--output", str(output)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.read_bytes() == CORPUS.read_bytes()
    checked = subprocess.run(
        [sys.executable, str(GENERATOR), "--check"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert checked.returncode == 0, checked.stderr
