"""The bundled Korean CC0 corpus and its deterministic validator."""
from chibi_tts.prepare.dataset import read_jsonl
from chibi_tts.voice import CORPUS, validate_corpus
import pytest


def test_corpus_is_diverse_cc0_and_readable_by_the_korean_front_end():
    first = validate_corpus()
    second = validate_corpus()
    assert first == second
    assert first["rows"] == 3600
    assert first["splits"] == {"train": 3096, "validation": 306, "test": 198}
    assert first["topics"] >= 15 and first["styles"] >= 5
    rows = read_jsonl(CORPUS)
    assert all(row["origin"] == "chibi-tts-ko corpus (written for this project)" for row in rows)
    with pytest.raises(ValueError, match="empty"):
        validate_corpus([])
    bad = [dict(rows[0], source_license="proprietary")]
    with pytest.raises(ValueError, match="CC0"):
        validate_corpus(bad)
    duplicate = [rows[0], rows[0]]
    with pytest.raises(ValueError, match="duplicate"):
        validate_corpus(duplicate)
