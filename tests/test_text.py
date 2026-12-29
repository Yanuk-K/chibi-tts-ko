import pytest

from chibi_tts import text
from chibi_tts.text import (BOS, CONTINUATION, EOS, EXCLAMATION, PUNCTUATION, QUESTION, SIL, SP, STATEMENT,
                            SYMBOL_TO_ID, SYMBOLS, character_error_rate, decompose_text, finished, g2p, jamo_error_rate,
                            layer1, model_input, normalize, phoneme_error_rate, read, reading, sentences, shorter)
from conftest import Reader


PHONOLOGY = [
    # liaison
    ("한국어", "한구거"), ("꽃이", "꼬치"), ("옷이", "오시"), ("끝이", "끄치"), ("밖에", "바께"),
    # nasalization
    ("국민", "궁민"), ("학년", "항년"), ("밥물", "밤물"), ("닫는", "단는"), ("독립", "동닙"),
    # liquidization
    ("신라", "실라"), ("칼날", "칼랄"), ("설날", "설랄"), ("한여름", "하녀름"),
    # palatalization
    ("같이", "가치"), ("굳이", "구지"), ("밭이", "바치"), ("굳히다", "구치다"), ("닫히다", "다치다"),
    # aspiration and ㅎ deletion
    ("좋다", "조타"), ("좋아", "조아"), ("놓고", "노코"), ("놓지", "노치"), ("축하", "추카"),
    ("입학", "이팍"), ("잡히다", "자피다"), ("많다", "만타"), ("많아", "마나"), ("싫다", "실타"), ("싫어", "시러"),
    # tensification
    ("국밥", "국빱"), ("학교", "학꾜"), ("악기", "악끼"), ("옷고름", "옫꼬름"), ("꽃다발", "꼳따발"),
    # double codas
    ("읽고", "일꼬"), ("읽다", "익따"), ("읽어", "일거"), ("없다", "업따"), ("없이", "업씨"),
    ("앉다", "안따"), ("앉아", "안자"), ("닭", "닥"), ("삶이", "살미"), ("값이", "갑씨"),
    # coda neutralization
    ("꽃", "꼳"), ("부엌", "부억"), ("앞", "압"), ("옷", "옫"), ("밖", "박"),
]


@pytest.mark.parametrize("word, expected", PHONOLOGY)
def test_korean_phonological_rules(word, expected):
    assert g2p(word) == expected


def test_normalization_nfc_whitespace_and_punctuation():
    assert normalize("  안녕   하세요！！ ") == "안녕 하세요!!"
    assert normalize("정말？　좋아요…") == "정말? 좋아요…"
    assert normalize("가，나、다。") == "가,나,다."
    assert normalize("ＡＢＣ") == "에이비씨"
    assert normalize("rgb") == "아르지비"
    # NFC composes decomposed Hangul into one syllable.
    decomposed = "\u1112\u1161\u11ab\u1100\u116e\u11a8"
    assert normalize(decomposed) == "한국"


@pytest.mark.parametrize("source, expected", [
    ("3개", "세개"), ("20살", "스무살"), ("12시", "열두시"), ("1번", "한번"),
    ("2024년", "이천이십사년"), ("3월", "삼월"), ("30분", "삼십분"), ("100원", "백원"),
    ("3.14", "삼점일사"), ("5kg", "오킬로그램"), ("50%", "오십퍼센트"), ("2GB", "이기가바이트"),
    ("1,400원", "천사백원"), ("0", "영"), ("-3", "마이너스 삼"),
])
def test_numbers_counters_units_and_symbols_are_expanded(source, expected):
    assert normalize(source) == expected


@pytest.mark.parametrize("source, expected", [
    ("2026.12.28", "이천이십육년 십이월 이십팔일"),
    ("2026.12.29", "이천이십육년 십이월 이십구일"),
    ("2026.06.10", "이천이십육년 유월 십일"),
    ("2026.10.05", "이천이십육년 시월 오일"),
    ("2026-06-15", "이천이십육년 유월 십오일"),
    ("2026/10/03", "이천이십육년 시월 삼일"),
    ("3.14", "삼점일사"),
    ("1.2.3", "일점이점삼"),
    ("v1.2.3", "브이일점이점삼"),
    ("v2.0.1", "브이이점영점일"),
    ("a.b.c", "에이.비.씨"),
    ("192.168.0.1", "백구십이점백육십팔점영점일"),
])
def test_dates_and_multi_dot_numbers_are_spoken_in_full(source, expected):
    normalized = normalize(source)
    assert normalized == expected
    assert not any(char.isdigit() for char in normalized)


def test_unicode_units_digits_fractions_and_superscripts_normalize_cleanly():
    assert normalize("면적은 30m²입니다.") == "면적은 삼십제곱미터입니다."
    assert layer1("면적은 30m²입니다.") == layer1("면적은 삼십제곱미터입니다.")
    assert normalize("30m³") == "삼십세제곱미터"
    assert normalize("5km²") == "오제곱킬로미터"
    assert normalize("3cm²") == "삼제곱센티미터"
    assert normalize("㎡") == "제곱미터"
    assert normalize("① 첫 번째") == "일 첫 번째"
    assert layer1("① 첫 번째") == layer1("일 첫 번째")
    assert normalize("② 둘째") == "이 둘째"
    assert normalize("⑴") == "일"
    assert normalize("٣٠") == "삼십"
    assert normalize("½") == "이분의 일"
    assert normalize("1½") == "일과 이분의 일"
    assert normalize("1/2") == "이분의 일"
    assert normalize("x²") == "엑스의 제곱"
    assert normalize("10³") == "십의 세제곱"
    assert normalize("²") == "제곱"
    assert layer1("½")[0] and layer1("x²")[0]
    for source in ("면적은 30m²입니다.", "① 첫 번째", "½", "x²", "٣٠"):
        assert not any(char.isdecimal() for char in normalize(source))


def test_dotted_date_day_reaches_layer1_and_changes_it():
    symbols, _ = layer1("2026.12.28")
    later, _ = layer1("2026.12.29")
    assert symbols != later
    assert layer1("2026.12.28") == layer1("이천이십육년 십이월 이십팔일")


def test_pronounciation_applies_rules_across_words_with_punctuation():
    assert g2p("안녕하세요, 반갑습니다.") == "안녕하세요, 반갑씀니다."
    assert g2p("한국어를 공부해요.") == "한구거를 공부해요."
    assert g2p("국밥 먹고 학교 가요.") == "국빱 먹꼬 학꾜 가요."


def test_positional_jamo_tokens_skip_silent_onset_and_use_neutralized_codas():
    tokens = decompose_text("한국어")
    assert tokens == ["L_ㅎ", "V_ㅏ", "T_ㄴ", "L_ㄱ", "V_ㅜ", "L_ㄱ", "V_ㅓ"]
    assert all(token in text.PHONE_SET for token in tokens)
    tokens = decompose_text("꽃")
    assert tokens == ["L_ㄲ", "V_ㅗ", "T_ㄷ"]


def test_layer_1_places_boundaries_punctuation_and_silence():
    symbols, stress = layer1("안녕하세요, 반갑습니다.")
    assert symbols[0] == BOS and symbols[-1] == EOS
    assert symbols.count(SIL) == 2
    assert SP not in symbols                     # no word space around punctuation
    assert "," in symbols and "." in symbols
    spaced, _ = layer1("안녕하세요 반갑습니다.")
    assert SP in spaced
    # no silent onset token was written for the vowel-initial syllables
    assert "L_ㅇ" not in symbols
    assert len(symbols) == len(stress)
    assert stress[0] == STATEMENT and stress[-1] == STATEMENT


def test_intonation_classes_come_from_clause_punctuation():
    for sentence, expected in (("평범한 문장.", STATEMENT), ("정말 그래요?", QUESTION),
                               ("정말 좋아요!", EXCLAMATION), ("잠깐…", CONTINUATION)):
        symbols, stress = layer1(sentence)
        phones = [p for s, p in zip(symbols, stress) if s in text.PHONE_SET]
        assert phones and set(phones) == {expected}
        assert all(0 <= p < 4 for p in stress)
    symbols, stress = layer1("계속 이어져, 다음 말.")
    phones_before = [p for s, p in zip(symbols, stress) if s in text.PHONE_SET]
    # tokens through the comma's <sil> are continuation; the next clause is a statement
    comma = symbols.index(",")
    sil = symbols.index(SIL, comma)
    assert set(stress[1:sil + 1]) == {CONTINUATION}
    assert set(stress[sil + 1:-1]) == {STATEMENT}
    assert len(phones_before) > 0


def test_model_input_accepts_korean_layer_1_and_refuses_bad_layers():
    symbols, stress = layer1("학교에 가요.")
    got_symbols, ids, got_stress = model_input(symbols, stress)
    assert got_symbols == symbols and got_stress == stress
    assert ids == tuple(SYMBOL_TO_ID[s] for s in symbols)
    assert len(set(SYMBOLS)) == len(SYMBOLS) and SYMBOLS[0] == "<pad>"
    for layer in [
        (("<bos>", "V_ㅏ", "<eos>"), (0, 1, 0)),                # valid minimal layer is accepted below
    ]:
        assert model_input(*layer)[0] == layer[0]
    for bad in [
        (("<bos>", "<sil>", "<eos>"), (0, 0, 0)),                # nothing to say
        (("<bos>", "V_ㅏ", "<eos>"), (0, 4, 0)),                 # out of range intonation
        (("<bos>", "V_ㅏ", "<eos>"), (0, 1)),                    # length mismatch
        (("V_ㅏ", "<eos>"), (0, 0)),                             # no <bos>
        (("<bos>", "x", "<eos>"), (0, 0, 0)),                    # unknown symbol
        (("<bos>", "<pad>", "<eos>"), (0, 0, 0)),                # pad is not layer 1
    ]:
        with pytest.raises(ValueError):
            model_input(*bad)


def test_a_text_with_nothing_to_read_gives_no_layer_but_other_errors_pass():
    assert read(Reader(), "😀!!!") is None
    assert reading(Reader(), "😀!!!") == []
    layer = read(Reader(), "안녕")
    assert layer is not None and layer[0][0] == BOS and layer[0][-1] == EOS

    class Broken:
        def read(self, text):
            raise ValueError("the model is broken")
    with pytest.raises(ValueError, match="broken"):
        read(Broken(), "안녕")


SENTENCES = (
    ("하나. 둘! 셋?", ["하나.", "둘!", "셋?"]),
    ("그는 「가자.」라고 말했다. 다음.", ["그는 「가자.」라고 말했다.", "다음."]),
    ("정말?! 그래.", ["정말?!", "그래."]),
    ("가자!」 다음.", ["가자!」", "다음."]),
    ("첫 줄\n둘째 줄", ["첫 줄", "둘째 줄"]),
    ("……!!! 안녕. 🙂", ["안녕. 🙂"]),
    ("1.5배입니다. 원주율은 3.14입니다.", ["1.5배입니다.", "원주율은 3.14입니다."]),
    ("   ", []),
)


@pytest.mark.parametrize("value, expected", SENTENCES)
def test_sentences(value, expected):
    assert sentences(value) == expected


@pytest.mark.parametrize("value, expected", [
    ("안녕하세요", "안녕하세요."), ("안녕하세요 \n", "안녕하세요."), ("하나. 둘", "하나. 둘."),
    ("그는 「네」라고 했다", "그는 「네」라고 했다."), ("또 봐요🙂", "또 봐요🙂."),
    ("안녕하세요.", "안녕하세요."), ("정말?!", "정말?!"), ("잠깐…", "잠깐…"), ("그리고,", "그리고,"),
    ("「가자!」", "「가자!」"), ("", "")])
def test_a_text_that_ends_without_a_mark_gets_a_full_stop(value, expected):
    assert finished(value) == expected


def test_shorter_pieces():
    assert shorter("하나, 둘; 셋: 넷, 다섯") == ["하나,", " 둘;", " 셋:", " 넷,", " 다섯"]
    assert shorter("가나다라마") == ["가나다", "라마"]
    assert shorter("가") == []


def test_korean_evaluation_metrics():
    assert character_error_rate("안녕하세요.", "안녕하세요!") == 0.0
    assert character_error_rate("안녕하세요", "안녕하세여") == pytest.approx(0.2)
    assert jamo_error_rate("한국어", "한국어") == 0.0
    assert jamo_error_rate("안녕", "안녕") == 0.0
    assert jamo_error_rate("한국어", "한구거") == 0.0       # surface reading matches
    assert phoneme_error_rate(Reader(), "한국어", "한구거") == 0.0
    assert 0 < jamo_error_rate("안녕하세요", "안녕") <= 1.0
