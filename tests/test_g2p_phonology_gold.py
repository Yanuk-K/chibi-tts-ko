"""Gold Korean phonology cases for 표준발음법, checked independently of chibi_tts.

``GOLD_PHONOLOGY_CASES`` is a standalone table: every ``input`` is a pure Hangul word or a short text with numbers or
punctuation, and every ``expected`` is its surface pronunciation. The table covers liaison, coda neutralization,
nasalization, liquidization, palatalization, aspiration/h-deletion, tensification, double-coda simplification, numbers
and punctuation.

The table and its Hangul decomposition invariants always run. When ``chibi_tts`` provides the Korean G2P (``g2p`` and,
when present, ``pronounce_word``/``decompose``, either in ``chibi_tts.text`` or in ``chibi_tts.g2p`` /
``chibi_tts.korean_g2p``), the tests exercise it automatically; otherwise only the integration tests skip.
"""
import importlib
import unicodedata

import pytest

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
RULE_CATEGORIES = (
    "liaison", "coda_neutralization", "nasalization", "liquidization",
    "palatalization", "aspiration", "tensification", "double_coda",
)
ALL_CATEGORIES = RULE_CATEGORIES + ("numbers", "punctuation")

_RAW_GOLD_BY_CATEGORY = {
    "liaison": [
        ("꽃이", "꼬치", "ㅊ coda moves to 이"),
        ("옷이", "오시"),
        ("옷을", "오슬"),
        ("밥을", "바블"),
        ("책을", "채글"),
        ("음악이", "으마기"),
        ("부엌에", "부어케"),
        ("밭에", "바테"),
        ("앞에", "아페"),
        ("산에", "사네"),
        ("물이", "무리"),
        ("밤이", "바미"),
        ("꽃을", "꼬츨"),
        ("낮에", "나제"),
        ("밭을", "바틀"),
        ("부엌이", "부어키"),
        ("앞이", "아피"),
        ("밖이", "바끼"),
        ("책이", "채기"),
        ("집에", "지베"),
        ("산을", "사늘"),
        ("마음이", "마으미"),
        ("하늘을", "하느를"),
    ],
    "coda_neutralization": [
        ("꽃", "꼳"),
        ("옷", "옫"),
        ("낮", "낟"),
        ("밭", "받"),
        ("부엌", "부억"),
        ("앞", "압"),
        ("밖", "박"),
        ("히읗", "히읃"),
        ("잎", "입"),
        ("숲", "숩"),
        ("옆", "엽"),
        ("끝", "끋"),
        ("솥", "솓"),
        ("녘", "녁"),
        ("빛", "빋"),
        ("맛", "맏"),
        ("팥", "팓"),
        ("겉", "걷"),
        ("낱", "낟"),
        ("샅", "삳"),
        ("뭍", "묻"),
        ("무릎", "무릅"),
    ],
    "nasalization": [
        ("국물", "궁물"),
        ("먹는", "멍는"),
        ("합니다", "함니다"),
        ("국민", "궁민"),
        ("백만", "뱅만"),
        ("앞문", "암문"),
        ("꽃나무", "꼰나무"),
        ("집념", "짐념"),
        ("독립", "동닙"),
        ("국립", "궁닙"),
        ("협력", "혐녁"),
        ("백로", "뱅노"),
        ("십만", "심만"),
        ("한국말", "한궁말"),
        ("입니다", "임니다"),
        ("붙는", "분는"),
        ("좋네요", "존네요", "ㅎ before ㄴ nasalizes to ㄴ"),
        ("종로", "종노", "ㅇ coda before ㄹ turns ㄹ into ㄴ"),
        ("대통령", "대통녕", "ㅇ coda before ㄹ turns ㄹ into ㄴ"),
        ("강릉", "강능", "ㅇ coda before ㄹ turns ㄹ into ㄴ"),
        ("음료", "음뇨", "ㅁ coda before ㄹ turns ㄹ into ㄴ"),
        ("담력", "담녁", "ㅁ coda before ㄹ turns ㄹ into ㄴ"),
        ("심리", "심니", "ㅁ coda before ㄹ turns ㄹ into ㄴ"),
        ("맞는다", "만는다"),
        ("앞날", "암날"),
        ("옛날", "옌날"),
        ("맛나다", "만나다"),
        ("있는", "인는"),
        ("받는", "반는"),
        ("먹는다", "멍는다"),
    ],
    "liquidization": [
        ("신라", "실라"),
        ("한라산", "할라산"),
        ("전라도", "절라도"),
        ("전라북도", "절라북또"),
        ("칼날", "칼랄"),
        ("물난리", "물랄리"),
        ("난로", "날로"),
        ("천리", "철리"),
        ("설날", "설랄"),
        ("실내", "실래"),
        ("달나라", "달라라"),
        ("별나라", "별라라"),
        ("솔나무", "솔라무"),
        ("물놀이", "물로리"),
        ("난리", "날리"),
        ("진리", "질리"),
        ("온라인", "올라인"),
        ("일년", "일련"),
        ("권력", "궐력"),
        ("원리", "월리"),
        ("연락", "열락"),
        ("근로", "글로"),
    ],
    "palatalization": [
        ("같이", "가치"),
        ("굳이", "구지"),
        ("끝이", "끄치"),
        ("밭이", "바치"),
        ("해돋이", "해도지"),
        ("미닫이", "미다지"),
        ("붙이다", "부치다"),
        ("굳히다", "구치다"),
        ("닫히다", "다치다"),
        ("걷히다", "거치다"),
        ("묻히다", "무치다"),
        ("받히다", "바치다"),
    ],
    "aspiration": [
        ("좋다", "조타"),
        ("놓고", "노코"),
        ("않다", "안타"),
        ("끓다", "끌타"),
        ("넣다", "너타"),
        ("쌓다", "싸타"),
        ("닿다", "다타"),
        ("좋고", "조코"),
        ("놓지", "노치"),
        ("좋게", "조케"),
        ("많고", "만코"),
        ("않고", "안코"),
        ("싫고", "실코"),
        ("입학", "이팍"),
        ("축하", "추카"),
        ("백화점", "배콰점"),
        ("급하다", "그파다"),
        ("못하다", "모타다", "neutralized ㅅ before ㅎ aspirates to ㅌ"),
        ("각하", "가카"),
        ("놓아요", "노아요"),
        ("좋아요", "조아요"),
        ("많아요", "마나요"),
        ("싫어요", "시러요"),
        ("괜찮아요", "괜차나요"),
        ("않아요", "아나요"),
        ("넣어요", "너어요"),
        ("쌓여요", "싸여요"),
        ("많이", "마니"),
        ("놓는", "논는"),
        ("쌓는", "싼는"),
        ("앓아", "아라"),
        ("끓어", "끄러"),
        ("앓다", "알타"),
    ],
    "tensification": [
        ("학교", "학꾜"),
        ("국수", "국쑤"),
        ("책상", "책쌍"),
        ("옷장", "옫짱"),
        ("꽃집", "꼳찝"),
        ("밥상", "밥쌍"),
        ("낮잠", "낟짬"),
        ("국밥", "국빱"),
        ("국가", "국까"),
        ("역시", "역씨"),
        ("있다", "읻따"),
        ("책가방", "책까방"),
        ("옷걸이", "옫꺼리"),
        ("합격", "합껵"),
        ("십자가", "십짜가"),
        ("꽃다발", "꼳따발"),
        ("밭둑", "받뚝"),
        ("앞길", "압낄"),
        ("좁다", "좁따"),
        ("잡다", "잡따"),
        ("먹다", "먹따"),
        ("축구", "축꾸"),
        ("숙제", "숙쩨"),
        ("옷감", "옫깜"),
        ("먹방", "먹빵"),
        ("역도", "역또"),
        ("국경", "국꼉"),
    ],
    "double_coda": [
        ("읽다", "익따"),
        ("읽고", "일꼬"),
        ("읽어", "일거"),
        ("읽는", "잉는"),
        ("앉다", "안따"),
        ("앉아", "안자"),
        ("앉는", "안는"),
        ("많다", "만타"),
        ("많아", "마나"),
        ("싫다", "실타"),
        ("싫어", "시러"),
        ("삶", "삼"),
        ("삶이", "살미"),
        ("삶과", "삼꽈"),
        ("값", "갑"),
        ("값이", "갑씨"),
        ("값을", "갑쓸"),
        ("없다", "업따"),
        ("없어요", "업써요"),
        ("없이", "업씨"),
        ("여덟", "여덜"),
        ("넓다", "널따"),
        ("넓어요", "널버요"),
        ("짧다", "짤따"),
        ("짧아요", "짤바요"),
        ("넋", "넉"),
        ("넋과", "넉꽈"),
        ("넋이", "넉씨"),
        ("몫", "목"),
        ("몫이", "목씨"),
        ("닭", "닥"),
        ("닭고기", "달꼬기"),
        ("닭도", "닥또"),
        ("흙", "흑"),
        ("흙이", "흘기"),
        ("흙과", "흑꽈", "noun ㄺ before ㄱ keeps ㄱ; ㄹ reduction is for verb stems only"),
        ("핥다", "할따"),
        ("핥아", "할타"),
        ("핥고", "할꼬"),
        ("읊다", "읍따"),
        ("읊어", "을퍼"),
        ("읊고", "읍꼬"),
        ("젊다", "점따"),
        ("젊어요", "절머요"),
        ("굶다", "굼따"),
        ("굶어요", "굴머요"),
        ("외곬", "외골"),
        ("밟다", "밥따", "lexical exception: 밟다 is [밥따]"),
        ("밟아요", "발바요", "before a vowel 밟 splits to [발바]"),
    ],
    "numbers": [
        ("3시", "세시", "native hour"),
        ("12시", "열두시", "native hour"),
        ("7시 30분", "일곱씨 삼십뿐", "tensification inside each counter word"),
        ("20분", "이십뿐"),
        ("30분", "삼십뿐"),
        ("5개", "다섣깨", "native counter with tensification"),
        ("2024년", "이처니십싸년"),
        ("2025년", "이처니시보년"),
        ("2023년", "이처니십쌈년"),
        ("2026년", "이처니시븅년"),
        ("6월", "유월", "calendar reading exception"),
        ("10월", "시월", "calendar reading exception"),
        ("3월", "사뭘"),
        ("5월", "오월"),
        ("17일", "십치릴"),
        ("3일", "사밀"),
        ("1,500원", "처노배권"),
        ("4,500원", "사처노배권"),
        ("3,500원", "삼처노배권"),
        ("2,400원", "이천사배권"),
        ("1,000원", "처눤"),
        ("10,000원", "마눤"),
        ("45%", "사시보퍼센트"),
        ("95%", "구시보퍼센트"),
        ("28℃", "이십팔도"),
        ("3.14", "삼저밀사"),
        ("1.5km", "일저모킬로미터"),
        ("500ml", "오뱅밀리리터"),
        ("12kg", "시비킬로그램"),
        ("100cm", "백쎈티미터"),
        ("100m", "뱅미터"),
        ("1,500", "처노백"),
        ("45", "사시보"),
        ("20", "이십"),
        ("15", "시보"),
    ],
    "punctuation": [
        ("안녕하세요?", "안녕하세요?"),
        ("정말요?", "정마료?"),
        ("감사합니다!", "감사함니다!"),
        ("괜찮아요, 걱정하지 마세요.", "괜차나요, 걱쩡하지 마세요."),
        ("정말 고맙습니다!", "정말 고맙씀니다!"),
        ("오늘 날씨가 좋아요!", "오늘 날씨가 조아요!"),
        ("정말 맛있어요!", "정말 마시써요!"),
        ("어디에 가요?", "어디에 가요?"),
        ("무엇을 먹을까요?", "무어슬 머글까요?"),
        ("집에 갈 수 있어요.", "지베 갈 수 이써요."),
        ("음… 잠깐만 기다려 주세요.", "음… 잠깐만 기다려 주세요."),
        ("안녕하세요！", "안녕하세요!", "full-width punctuation normalizes to ASCII"),
        ("정말요？", "정마료?", "full-width punctuation normalizes to ASCII"),
        ("괜찮아요，걱정하지 마세요。", "괜차나요,걱쩡하지 마세요.", "full-width comma and full stop"),
        ("그는 (조용히) 앉았어요.", "그는 조용히 안자써요.", "brackets are removed during normalization"),
        ("정말... 기다렸어요!", "정말… 기다려써요!", "ASCII ellipsis normalizes to …"),
        ("오늘은 비가 와요?", "오느른 비가 와요?"),
        ("다시 한번 말씀해 주세요!", "다시 한번 말씀해 주세요!"),
        ("좋아요, 함께 가요.", "조아요, 함께 가요."),
        ("너무 고마워요!", "너무 고마워요!"),
    ],
}

GOLD_PHONOLOGY_CASES = [
    {"category": category, "input": case[0], "expected": case[1], "note": case[2] if len(case) == 3 else ""}
    for category, cases in _RAW_GOLD_BY_CATEGORY.items()
    for case in cases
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


def pairs(word):
    syllables = [decompose(char) for char in word]
    return syllables, list(zip(syllables, syllables[1:]))


def has_rule_trigger(category, word):
    syllables, adjacent = pairs(word)
    if category == "liaison":
        return any(coda is not None and len(coda) == 1 and coda not in ("ㅇ", "ㅎ") and next_onset == "ㅇ"
                   for (_, _, coda), (next_onset, _, _) in adjacent)
    if category == "coda_neutralization":
        return any(coda is not None and coda not in SURFACE_CODAS for _, _, coda in syllables)
    if category == "nasalization":
        return any(
            coda is not None and (
                (NEUTRALIZE[coda] in ("ㄱ", "ㄷ", "ㅂ") and next_onset in ("ㄴ", "ㅁ")) or
                (NEUTRALIZE[coda] in ("ㄱ", "ㄷ", "ㅂ") and next_onset == "ㄹ") or
                (coda in ("ㅇ", "ㅁ") and next_onset == "ㄹ") or
                (coda == "ㅎ" and next_onset in ("ㄴ", "ㅁ")))
            for (_, _, coda), (next_onset, _, _) in adjacent
        )
    if category == "liquidization":
        return any((coda == "ㄴ" and next_onset == "ㄹ") or (coda == "ㄹ" and next_onset == "ㄴ")
                   for (_, _, coda), (next_onset, _, _) in adjacent)
    if category == "palatalization":
        return any(coda in ("ㄷ", "ㅌ") and (
            (next_onset == "ㅇ" and next_vowel == "ㅣ") or
            (next_onset == "ㅎ" and next_vowel == "ㅣ"))
            for (_, _, coda), (next_onset, next_vowel, _) in adjacent)
    if category == "aspiration":
        return any(coda in ("ㅎ", "ㄶ", "ㅀ") or (next_onset == "ㅎ" and coda is not None)
                   for (_, _, coda), (next_onset, _, _) in adjacent)
    if category == "tensification":
        return any(coda is not None and NEUTRALIZE[coda] in ("ㄱ", "ㄷ", "ㅂ") and
                   next_onset in ("ㄱ", "ㄷ", "ㅂ", "ㅅ", "ㅈ")
                   for (_, _, coda), (next_onset, _, _) in adjacent)
    if category == "double_coda":
        return any(coda in DOUBLE_CODAS for _, _, coda in syllables)
    raise AssertionError(category)


def pure_hangul_case(case):
    return case["category"] in RULE_CATEGORIES


def expected_syllables(case):
    return [char for char in case["expected"] if is_hangul(char)]


def _find_korean_tools():
    tools = {}
    for module_name in ("chibi_tts.text", "chibi_tts.g2p", "chibi_tts.korean_g2p"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for key, attribute in (("g2p", "g2p"), ("pronounce_word", "pronounce_word"), ("decompose", "decompose")):
            if key not in tools and callable(getattr(module, attribute, None)):
                tools[key] = getattr(module, attribute)
    return tools


def test_gold_phonology_table_structure():
    assert len(GOLD_PHONOLOGY_CASES) >= 100
    seen_inputs = set()
    counts = {category: 0 for category in ALL_CATEGORIES}
    for case in GOLD_PHONOLOGY_CASES:
        assert set(case) == {"category", "input", "expected", "note"}
        assert case["category"] in ALL_CATEGORIES
        assert isinstance(case["input"], str) and case["input"]
        assert isinstance(case["expected"], str) and case["expected"]
        assert isinstance(case["note"], str)
        assert case["input"] not in seen_inputs, f"duplicate gold input: {case['input']}"
        seen_inputs.add(case["input"])
        assert unicodedata.is_normalized("NFC", case["input"])
        assert unicodedata.is_normalized("NFC", case["expected"])
        counts[case["category"]] += 1
    for category in RULE_CATEGORIES:
        assert counts[category] >= 10, (category, counts[category])
    assert counts["numbers"] >= 25
    assert counts["punctuation"] >= 15


def test_gold_rule_cases_are_well_formed_and_trigger_their_rule():
    for case in GOLD_PHONOLOGY_CASES:
        if not pure_hangul_case(case):
            continue
        word, expected = case["input"], case["expected"]
        assert word.isalpha() and all(is_hangul(char) for char in word), case
        assert expected.isalpha() and all(is_hangul(char) for char in expected), case
        assert expected != word, case
        assert len(word) == len(expected), case
        assert unicodedata.normalize("NFC", word) == word
        assert unicodedata.normalize("NFC", expected) == expected
        assert has_rule_trigger(case["category"], word), case


def test_gold_expected_pronunciations_only_use_surface_codas():
    for case in GOLD_PHONOLOGY_CASES:
        for syllable in expected_syllables(case):
            onset, vowel, coda = decompose(syllable)
            assert onset in ONSETS and vowel in VOWELS
            assert coda is None or coda in SURFACE_CODAS, (case["input"], coda)
        assert case["expected"].strip() == case["expected"]
        assert unicodedata.is_normalized("NFC", case["expected"])


def test_gold_numbers_and_punctuation_cases_are_well_formed():
    for case in GOLD_PHONOLOGY_CASES:
        if case["category"] == "numbers":
            assert any(char.isdigit() for char in case["input"]), case
            assert not any(char.isdigit() for char in case["expected"]), case
            assert case["expected"] != case["input"]
            assert all(char in " ,.!?…" or is_hangul(char) for char in case["expected"]), case
        if case["category"] == "punctuation":
            assert any(char in ",.!?…。！？，" for char in case["input"]), case
            assert any(char in ",.!?…" for char in case["expected"]), case
            assert is_hangul(case["expected"][0]), case


def test_hangul_decomposition_invariants_and_inventory():
    assert len(ONSETS) == 19
    assert len(VOWELS) == 21
    assert len(CODAS_FULL) == 27
    assert len(ONSETS) * len(VOWELS) * (len(CODAS_FULL) + 1) == 11172
    seen_onsets, seen_vowels, seen_codas = set(), set(), set()
    for code in range(11172):
        syllable = chr(0xAC00 + code)
        onset, vowel, coda = decompose(syllable)
        seen_onsets.add(onset)
        seen_vowels.add(vowel)
        if coda is not None:
            seen_codas.add(coda)
        assert compose(onset, vowel, coda) == syllable
    assert seen_onsets == set(ONSETS)
    assert seen_vowels == set(VOWELS)
    assert seen_codas == set(CODAS_FULL)
    for case in GOLD_PHONOLOGY_CASES:
        for syllable in expected_syllables(case):
            onset, vowel, coda = decompose(syllable)
            assert compose(onset, vowel, coda) == syllable


def test_gold_table_is_deterministic_and_ordered():
    assert len(GOLD_PHONOLOGY_CASES) == sum(len(cases) for cases in _RAW_GOLD_BY_CATEGORY.values())
    categories = [case["category"] for case in GOLD_PHONOLOGY_CASES]
    assert categories == sorted(categories, key=ALL_CATEGORIES.index)


def test_integrated_korean_g2p_matches_all_gold_cases():
    tools = _find_korean_tools()
    if "g2p" not in tools:
        pytest.skip("Korean G2P (chibi_tts.text.g2p or chibi_tts.g2p.g2p) is not on this branch yet")
    g2p = tools["g2p"]
    failures = []
    for case in GOLD_PHONOLOGY_CASES:
        try:
            got = g2p(case["input"])
        except Exception as error:  # noqa: BLE001 - report every failing case in one assertion
            failures.append(f"{case['category']}: {case['input']!r} raised {error!r}")
            continue
        if got != case["expected"]:
            failures.append(f"{case['category']}: {case['input']!r} expected {case['expected']!r}, got {got!r}")
    assert not failures, "Korean G2P mismatches:\n" + "\n".join(failures[:40])


def test_integrated_pronounce_word_matches_pure_hangul_gold_cases():
    tools = _find_korean_tools()
    if "pronounce_word" not in tools:
        pytest.skip("Korean pronounce_word is not on this branch yet")
    pronounce_word = tools["pronounce_word"]
    failures = []
    for case in GOLD_PHONOLOGY_CASES:
        if not pure_hangul_case(case):
            continue
        got = pronounce_word(case["input"])
        if got != case["expected"]:
            failures.append(f"{case['category']}: {case['input']!r} expected {case['expected']!r}, got {got!r}")
    assert not failures, "Korean pronounce_word mismatches:\n" + "\n".join(failures[:40])


def test_integrated_decompose_matches_independent_decomposition():
    tools = _find_korean_tools()
    if "decompose" not in tools:
        pytest.skip("Korean decompose is not on this branch yet")
    integrated = tools["decompose"]
    for code in range(11172):
        syllable = chr(0xAC00 + code)
        assert tuple(integrated(syllable)) == decompose(syllable), syllable
    for case in GOLD_PHONOLOGY_CASES:
        for syllable in expected_syllables(case):
            onset, vowel, coda = integrated(syllable)
            assert onset in ONSETS and vowel in VOWELS
            assert coda is None or coda in SURFACE_CODAS
