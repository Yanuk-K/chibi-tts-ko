"""Korean pronunciation: Hangul decomposition, standard phonological rules, text normalization and numbers.

Pure Python and deterministic. ``text.py`` composes these symbols into positional Jamo layer-1 tokens.
"""
import re
import unicodedata


ONSETS = tuple("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
VOWELS_JAMO = tuple("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
CODAS_FULL = tuple("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
FINAL_CODAS = ("ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅇ")
HANGUL_FIRST, HANGUL_LAST = 0xAC00, 0xD7A3


# --- Hangul decomposition and the pronunciation rules -------------------------------------------------------

def is_hangul(char):
    return HANGUL_FIRST <= ord(char) <= HANGUL_LAST


def decompose(syllable):
    code = ord(syllable) - HANGUL_FIRST
    if not 0 <= code < 11172:
        raise ValueError(f"not a Hangul syllable: {syllable!r}")
    return (ONSETS[code // 588], VOWELS_JAMO[(code % 588) // 28],
            None if code % 28 == 0 else CODAS_FULL[code % 28 - 1])


def compose(onset, vowel, coda=None):
    return chr(HANGUL_FIRST + ONSETS.index(onset) * 588 + VOWELS_JAMO.index(vowel) * 28 +
               (0 if coda is None else CODAS_FULL.index(coda) + 1))


_DOUBLE_SPLIT = {"ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"),
                 "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"),
                 "ㅄ": ("ㅂ", "ㅅ")}
_DOUBLE_REDUCE = {"ㄳ": "ㄱ", "ㄵ": "ㄴ", "ㄶ": "ㄴ", "ㄺ": "ㄱ", "ㄻ": "ㅁ", "ㄼ": "ㄹ", "ㄽ": "ㄹ",
                  "ㄾ": "ㄹ", "ㄿ": "ㅂ", "ㅀ": "ㄹ", "ㅄ": "ㅂ"}
_ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ"}
_CODA_ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ", "ㅅ": "ㅌ", "ㅆ": "ㅌ"}
_LG_VERB_STEMS = frozenset(("읽", "맑", "밝", "늙", "긁", "얽", "굵"))
_LG_L_WORDS = ("닭고기", "닭갈비", "닭강정", "닭곰탕")
_TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}
_NEUTRALIZE = {"ㄱ": "ㄱ", "ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㄴ": "ㄴ",
               "ㄷ": "ㄷ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ", "ㅎ": "ㄷ",
               "ㄹ": "ㄹ", "ㅁ": "ㅁ", "ㅂ": "ㅂ", "ㅍ": "ㅂ", "ㅇ": "ㅇ"}
_NASAL = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}


def _pronounce_syllables(syllables, word=None):
    """Apply the Korean phonological rules to a list of ``[onset, vowel, coda]`` syllables in place."""
    n = len(syllables)

    # 1. Palatalization: coda ㄷ/ㅌ before 이 (and ㄷ/ㅌ + 히) becomes ㅈ/ㅊ.
    for i in range(n - 1):
        coda, (onset, vowel, _) = syllables[i][2], syllables[i + 1]
        if coda in ("ㄷ", "ㅌ"):
            if onset == "ㅇ" and vowel == "ㅣ":
                syllables[i][2] = None
                syllables[i + 1][0] = "ㅈ" if coda == "ㄷ" else "ㅊ"
            elif onset == "ㅎ" and vowel == "ㅣ":
                syllables[i][2] = None
                syllables[i + 1][0] = "ㅊ"

    # 2. ㅎ coalescence and deletion (aspiration / ㅎ-drop / ㅎ+ㅅ -> ㅆ).
    for i in range(n - 1):
        coda, onset = syllables[i][2], syllables[i + 1][0]
        if coda in ("ㅎ", "ㄶ", "ㅀ"):
            keep = {"ㅎ": None, "ㄶ": "ㄴ", "ㅀ": "ㄹ"}[coda]
            if onset in _ASPIRATE:
                syllables[i][2], syllables[i + 1][0] = keep, _ASPIRATE[onset]
            elif onset == "ㅅ":
                syllables[i][2], syllables[i + 1][0] = keep, "ㅆ"
            elif onset == "ㅇ":
                syllables[i][2] = keep
            elif onset in ("ㄴ", "ㅁ"):
                syllables[i][2] = (("ㄴ" if onset == "ㄴ" else "ㅁ") if coda == "ㅎ" else keep)
            else:
                syllables[i][2] = keep
        elif onset == "ㅎ" and coda:
            first, last = (coda[0], coda[1]) if len(coda) == 2 else (None, coda)
            if last in _CODA_ASPIRATE:
                syllables[i][2], syllables[i + 1][0] = first, _CODA_ASPIRATE[last]
            elif last == "ㅎ":
                syllables[i][2], syllables[i + 1][0] = None, "ㅎ"
        elif coda == "ㅎ" and onset == "ㅎ":
            syllables[i][2] = None
            syllables[i + 1][0] = "ㅎ"

    # 3. Double codas: split by liaison before a vowel, reduce to one coda before a consonant or at the end.
    for i in range(n):
        coda = syllables[i][2]
        if coda not in _DOUBLE_SPLIT and coda not in ("ㄶ", "ㅀ"):
            continue
        onset = syllables[i + 1][0] if i + 1 < n else None
        if i + 1 < n and onset == "ㅇ":
            if coda in ("ㄶ", "ㅀ"):
                syllables[i][2] = "ㄴ" if coda == "ㄶ" else "ㄹ"
            else:
                first, second = _DOUBLE_SPLIT[coda]
                syllables[i][2], syllables[i + 1][0] = first, second
        else:
            if coda == "ㄺ" and onset == "ㄱ":
                stem = word[i] if word is not None and i < len(word) else compose(*syllables[i])
                if stem in _LG_VERB_STEMS or (word is not None and word.startswith(_LG_L_WORDS)):
                    reduced, tense = "ㄹ", True
                else:
                    reduced, tense = "ㄱ", True
            elif coda == "ㄼ" and word is not None and word.startswith("밟"):
                reduced, tense = "ㅂ", True
            else:
                reduced, tense = _DOUBLE_REDUCE[coda], True
            syllables[i][2] = reduced
            if i + 1 < n and onset in _TENSE and tense:
                syllables[i + 1][0] = _TENSE[onset]

    # 4. Liaison: a single coda before a vowel-initial syllable becomes that syllable's onset.
    for i in range(n - 1):
        coda = syllables[i][2]
        if coda and len(coda) == 1 and coda not in ("ㅇ", "ㅎ") and syllables[i + 1][0] == "ㅇ":
            syllables[i][2], syllables[i + 1][0] = None, coda

    # 5. Coda neutralization: every remaining coda is one of the seven surface codas.
    for syllable in syllables:
        if syllable[2] is not None:
            syllable[2] = _NEUTRALIZE[syllable[2]]

    # 6. Tensification after a surface obstruent coda.
    for i in range(n - 1):
        if syllables[i][2] in ("ㄱ", "ㄷ", "ㅂ") and syllables[i + 1][0] in _TENSE:
            syllables[i + 1][0] = _TENSE[syllables[i + 1][0]]

    # 7. Nasalization: obstruent coda before ㄴ/ㅁ (and obstruent+ㄹ -> nasal+ㄴ).
    for i in range(n - 1):
        coda, onset = syllables[i][2], syllables[i + 1][0]
        if coda in _NASAL and onset in ("ㄴ", "ㅁ"):
            syllables[i][2] = _NASAL[coda]
        elif coda in _NASAL and onset == "ㄹ":
            if coda == "ㄷ":
                syllables[i][2], syllables[i + 1][0] = "ㄹ", "ㄹ"
            else:
                syllables[i][2], syllables[i + 1][0] = _NASAL[coda], "ㄴ"
        elif coda in ("ㅇ", "ㅁ") and onset == "ㄹ":
            syllables[i + 1][0] = "ㄴ"

    # 8. Liquidization: ㄴ+ㄹ -> ㄹ+ㄹ and ㄹ+ㄴ -> ㄹ+ㄹ.
    for i in range(n - 1):
        coda, onset = syllables[i][2], syllables[i + 1][0]
        if coda == "ㄴ" and onset == "ㄹ":
            syllables[i][2] = "ㄹ"
        elif coda == "ㄹ" and onset == "ㄴ":
            syllables[i + 1][0] = "ㄹ"
    return syllables


def pronounce_word(word):
    """Surface pronunciation of one Hangul word (no spaces or punctuation)."""
    syllables = [list(decompose(char)) for char in word]
    _pronounce_syllables(syllables, word)
    return "".join(compose(*syllable) for syllable in syllables)


# --- Text normalization, numbers and units ----------------------------------------------------------------

_SINO_DIGITS = "영일이삼사오육칠팔구"
_SINO_UNITS = ("", "십", "백", "천")
_SINO_GROUPS = ("", "만", "억", "조", "경")
_NATIVE_ONES = {1: "한", 2: "두", 3: "세", 4: "네", 5: "다섯", 6: "여섯", 7: "일곱", 8: "여덟", 9: "아홉"}
_NATIVE_TENS = {1: "열", 2: "스물", 3: "서른", 4: "마흔", 5: "쉰", 6: "예순", 7: "일흔", 8: "여든", 9: "아흔"}


def _sino4(number):
    out = ""
    for position in range(3, -1, -1):
        digit = (number // 10 ** position) % 10
        if digit:
            out += ("" if digit == 1 and position > 0 else _SINO_DIGITS[digit]) + _SINO_UNITS[position]
    return out


def sino_korean(number):
    """Sino-Korean reading of a non-negative integer."""
    if number == 0:
        return "영"
    out, group = "", 0
    while number:
        number, part = divmod(number, 10000)
        if part:
            if group == 1 and part == 1:
                text = "만"
            else:
                text = _sino4(part) + (_SINO_GROUPS[group] if group < len(_SINO_GROUPS) else "")
            out = text + out
        group += 1
    return out


def native_korean(number, before_counter=True):
    """Native Korean reading of 1-99; larger numbers and zero are Sino-Korean."""
    if number <= 0 or number >= 100:
        return sino_korean(number)
    tens, ones = divmod(number, 10)
    if tens == 0:
        return _NATIVE_ONES[ones]
    if ones == 0:
        return "스무" if before_counter and tens == 2 else _NATIVE_TENS[tens]
    return _NATIVE_TENS[tens] + _NATIVE_ONES[ones]


def _decimal_korean(text):
    parts = text.split(".")
    if len(parts) > 2:
        return "점".join(sino_korean(int(part)) for part in parts)
    whole, _, fraction = text.partition(".")
    if not fraction:
        return sino_korean(int(whole))
    return sino_korean(int(whole)) + "점" + "".join(_SINO_DIGITS[int(d)] for d in fraction)


_NATIVE_COUNTERS = (
    "시간", "그릇", "켤레", "봉지", "상자", "접시", "방울", "마리", "걸음", "사람", "모금", "개", "명",
    "살", "시", "번", "장", "권", "잔", "병", "벌", "대", "채", "쪽", "줄", "알", "쌍", "끼",
)
_SINO_COUNTERS = (
    "개월", "학년", "인치", "피트", "마일", "칼로리", "년", "월", "일", "분", "초", "층", "호", "반",
    "회", "등", "위", "원", "달러", "유로", "엔",
)
_UNIT_READINGS = {
    "%": "퍼센트", "℃": "도", "°c": "도", "°": "도",
    "km": "킬로미터", "kg": "킬로그램", "cm": "센티미터", "mm": "밀리미터", "ml": "밀리리터",
    "l": "리터", "gb": "기가바이트", "mb": "메가바이트", "kb": "킬로바이트", "tb": "테라바이트",
    "hz": "헤르츠", "khz": "킬로헤르츠", "mhz": "메가헤르츠", "ghz": "기가헤르츠",
    "mah": "밀리암페어시", "w": "와트", "v": "볼트", "a": "암페어", "m": "미터",
    "제곱미터": "제곱미터", "제곱킬로미터": "제곱킬로미터", "제곱센티미터": "제곱센티미터",
    "제곱밀리미터": "제곱밀리미터", "세제곱미터": "세제곱미터", "세제곱킬로미터": "세제곱킬로미터",
    "세제곱센티미터": "세제곱센티미터", "세제곱밀리미터": "세제곱밀리미터",
}
_COUNTER_KEYS = tuple(sorted(set(_NATIVE_COUNTERS + _SINO_COUNTERS + tuple(_UNIT_READINGS)), key=len, reverse=True))

_ENCLOSED_DIGITS = {}
for _start, _count, _base in (
    (0x2460, 20, 1), (0x2474, 20, 1), (0x2488, 20, 1),
    (0x24EB, 10, 11), (0x24F5, 10, 1),
    (0x2776, 10, 1), (0x2780, 10, 1), (0x278A, 10, 1),
):
    for _offset in range(_count):
        _ENCLOSED_DIGITS[chr(_start + _offset)] = str(_base + _offset)
_ENCLOSED_DIGITS["⓪"] = "0"
_ENCLOSED_DIGITS["⓿"] = "0"
_ENCLOSED_DIGIT_TRANS = str.maketrans({ord(char): value for char, value in _ENCLOSED_DIGITS.items()})

_SUPERSCRIPTS = {"⁰": 0, "¹": 1, "²": 2, "³": 3, "⁴": 4, "⁵": 5, "⁶": 6, "⁷": 7, "⁸": 8, "⁹": 9}
_SUPERSCRIPT_RE = re.compile("[" + "".join(_SUPERSCRIPTS) + "]+")
_SUBSCRIPTS = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9"}
_SUBSCRIPT_TRANS = str.maketrans(_SUBSCRIPTS)
_AREA_UNIT_RE = re.compile(r"(?i)(?<![A-Za-z])(km|cm|mm|m)([²³])")
_AREA_UNIT_BASE = {"km": "킬로미터", "cm": "센티미터", "mm": "밀리미터", "m": "미터"}
_UNICODE_AREA_UNITS = {
    "㎡": "제곱미터", "㎢": "제곱킬로미터", "㎟": "제곱밀리미터", "㎠": "제곱센티미터",
    "㎥": "세제곱미터", "㎦": "세제곱킬로미터", "㎣": "세제곱밀리미터", "㎤": "세제곱센티미터",
}
_UNICODE_AREA_TRANS = str.maketrans(_UNICODE_AREA_UNITS)
_FRACTION_WORDS = {
    "½": "이분의 일", "⅓": "삼분의 일", "⅔": "삼분의 이", "¼": "사분의 일", "¾": "사분의 삼",
    "⅕": "오분의 일", "⅖": "오분의 이", "⅗": "오분의 삼", "⅘": "오분의 사",
    "⅙": "육분의 일", "⅚": "육분의 오", "⅛": "팔분의 일", "⅜": "팔분의 삼", "⅝": "팔분의 오", "⅞": "팔분의 칠",
    "⅐": "칠분의 일", "⅑": "구분의 일", "⅒": "십분의 일",
}
_FRACTION_TRANS = str.maketrans(_FRACTION_WORDS)
_MIXED_FRACTION_RE = re.compile(r"(?<=\d)([" + "".join(_FRACTION_WORDS) + "])")
_FRACTION_SLASH_RE = re.compile(r"(?<![\d/⁄])(\d+)\s*[/⁄]\s*(\d+)(?!\s*[/⁄]\s*\d)")


def _unicode_decimal_digits(text):
    out = []
    for char in text:
        if "0" <= char <= "9":
            out.append(char)
        elif char.isdecimal():
            out.append(str(unicodedata.decimal(char)))
        else:
            out.append(char)
    return "".join(out)


def _area_unit_words(text):
    text = text.translate(_UNICODE_AREA_TRANS)

    def replace(match):
        base = _AREA_UNIT_BASE[match.group(1).lower()]
        return ("제곱" if match.group(2) == "²" else "세제곱") + base

    return _AREA_UNIT_RE.sub(replace, text)


def _superscript_korean(match):
    digits = "".join(str(_SUPERSCRIPTS[char]) for char in match.group(0))
    value = int(digits)
    if value == 1:
        word = "일제곱"
    elif value == 2:
        word = "제곱"
    elif value == 3:
        word = "세제곱"
    elif value <= 9:
        word = native_korean(value) + "제곱"
    else:
        word = sino_korean(value) + "제곱"
    previous = match.string[match.start() - 1] if match.start() else ""
    return ("의 " if previous and (previous.isalnum() or previous in ")]}") else "") + word


def _unicode_fraction_words(text):
    text = _MIXED_FRACTION_RE.sub(lambda match: "과 " + _FRACTION_WORDS[match.group(1)], text)
    return text.translate(_FRACTION_TRANS)


def _slash_fraction_words(text):
    def slash(match):
        numerator, denominator = int(match.group(1)), int(match.group(2))
        return f"{sino_korean(denominator)}분의 {sino_korean(numerator)}"

    return _FRACTION_SLASH_RE.sub(slash, text)


_DATE_RE = re.compile(
    r"(?<!\d)(\d{4})\s*([.\-/])\s*(0?[1-9]|1[0-2])\s*\2\s*(0?[1-9]|[12]\d|3[01])(?!\d)"
)
_NUMBER_RE = re.compile(r"(?<!\d)(\d+(?:\.\d+)*)(?!\d)(\s*)([%℃°]|°C|[A-Za-z]+|[\uac00-\ud7a3]+)?")

_LETTER_NAMES = {
    "a": "에이", "b": "비", "c": "씨", "d": "디", "e": "이", "f": "에프", "g": "지", "h": "에이치",
    "i": "아이", "j": "제이", "k": "케이", "l": "엘", "m": "엠", "n": "엔", "o": "오", "p": "피",
    "q": "큐", "r": "아르", "s": "에스", "t": "티", "u": "유", "v": "브이", "w": "더블유", "x": "엑스",
    "y": "와이", "z": "제트",
}
_SYMBOL_WORDS = {
    "%": "퍼센트", "℃": "도", "°": "도", "₩": "원", "$": "달러", "€": "유로", "¥": "엔",
    "+": "플러스", "×": "곱하기", "÷": "나누기", "&": "앤드", "@": "골뱅이", "#": "샵",
    "♥": "하트", "♡": "하트", "=": "같음",
}


_PUNCT_MAP = {"，": ",", "。": ".", "？": "?", "！": "!", "；": ",", "：": ",", "、": ",", "．": "."}
_FULLWIDTH = {code: code - 0xFEE0 for code in range(0xFF10, 0xFF5B)}
_OPENING = "「『（(【〈《“‘"
_CLOSING = "」』）)】〉》”’"
_STRAY = "\"'[]{}<>"
_TRAILING_MARKS = (".", "!", "?", "…", ",", "。", "！", "？")


def _date_korean(match):
    year, month, day = int(match.group(1)), int(match.group(3)), int(match.group(4))
    if month == 6:
        month_text = "유"
    elif month == 10:
        month_text = "시"
    else:
        month_text = sino_korean(month)
    return f"{sino_korean(year)}년 {month_text}월 {sino_korean(day)}일"


def _expand_number(match):
    number, space, suffix = match.group(1), match.group(2), match.group(3)
    if not suffix:
        return _decimal_korean(number)
    key = None
    for candidate in _COUNTER_KEYS:
        if suffix.lower().startswith(candidate) or suffix.startswith(candidate):
            key = candidate
            break
    if key is None:
        return _decimal_korean(number) + space + suffix
    rest = suffix[len(key):]
    if key == "월" and "." not in number and int(number) in (6, 10):
        reading = "유" if int(number) == 6 else "시"
    elif "." in number:
        reading = _decimal_korean(number)
    elif key in _NATIVE_COUNTERS:
        value = int(number)
        reading = native_korean(value) if value <= 99 else sino_korean(value)
    else:
        reading = sino_korean(int(number))
    spoken = _UNIT_READINGS.get(key.lower(), key)
    return reading + spoken + rest


def normalize(text):
    """Canonical Korean text: NFC, punctuation, whitespace, numbers and common units/symbols."""
    text = unicodedata.normalize("NFC", text).translate(_FULLWIDTH)
    for source, target in _PUNCT_MAP.items():
        text = text.replace(source, target)
    text = _unicode_decimal_digits(text).translate(_ENCLOSED_DIGIT_TRANS).translate(_SUBSCRIPT_TRANS)
    text = _area_unit_words(text)
    text = _unicode_fraction_words(text)
    text = _SUPERSCRIPT_RE.sub(_superscript_korean, text)
    # Dates must be recognized before the negative-sign rewrite and before decimal grouping.
    text = _DATE_RE.sub(_date_korean, text)
    text = _slash_fraction_words(text)
    text = re.sub(r"\.{2,}|…+", "…", text)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"-(?=\d)", "마이너스 ", text)
    text = _NUMBER_RE.sub(_expand_number, text)
    out = []
    for char in text:
        if is_hangul(char):
            out.append(char)
        elif char in " ,.!?…":
            out.append(char)
        elif char.isdecimal():
            raise ValueError(f"unexpanded digit in normalized text: {text!r}")
        elif char.lower() in _LETTER_NAMES:
            out.append(_LETTER_NAMES[char.lower()])
        elif char in _SYMBOL_WORDS:
            out.append(_SYMBOL_WORDS[char])
        elif char in _OPENING or char in _CLOSING or char in _STRAY or char.isspace() or char == "-":
            out.append(" ")
        else:
            out.append("")
    text = "".join(out)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?…])", r"\1", text)
    return text.strip()


def g2p(text):
    """Surface pronunciation of normalized ``text``, keeping spaces and punctuation."""
    normalized = normalize(text)
    pieces = re.split(r"([\uac00-\ud7a3]+)", normalized)
    return "".join(pronounce_word(piece) if piece and is_hangul(piece[0]) else piece for piece in pieces)


def decompose_text(text):
    """Positional Jamo tokens of the surface pronunciation of ``text`` (no spaces/punctuation)."""
    tokens = []
    for char in g2p(text):
        if is_hangul(char):
            onset, vowel, coda = decompose(char)
            if onset != "ㅇ":
                tokens.append(f"L_{onset}")
            tokens.append(f"V_{vowel}")
            if coda is not None:
                tokens.append(f"T_{coda}")
    return tokens


def jamo_tokens(surface_word):
    tokens = []
    for char in surface_word:
        onset, vowel, coda = decompose(char)
        if onset != "ㅇ":
            tokens.append(f"L_{onset}")
        tokens.append(f"V_{vowel}")
        if coda is not None:
            tokens.append(f"T_{coda}")
    return tokens
