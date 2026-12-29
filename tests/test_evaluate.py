"""Korean evaluation: CER/PER with a command ASR backend and the report."""
import json
from pathlib import Path
import sys

import soundfile as sf

from chibi_tts import evaluate
from chibi_tts.config import save as save_checkpoint
from chibi_tts.model import ChibiTTS
from chibi_tts.prepare.asr import CommandASR, load_asr
from conftest import small_config, write_annotations

IDENTITY = {"name": "eval", "version": "1", "license": "Apache-2.0", "source": {"repository": "test", "commit": "abc"},
            "data": [{"name": "synthetic", "license": "CC0-1.0"}]}


def test_command_asr_backend_and_none_backend(tmp_path):
    script = tmp_path / "asr.py"
    script.write_text('import pathlib, sys\npathlib.Path(sys.argv[2]).write_text("안녕하세요", encoding="utf-8")\n')
    asr = load_asr("command", cmd=f"{sys.executable} {script} {{audio}} {{output}}")
    self_text = asr.transcribe(__import__("numpy").zeros(2400, dtype="float32"), 24000)
    assert self_text == "안녕하세요"
    assert asr.name.startswith("command")
    assert load_asr("none") is None
    assert load_asr("faster-whisper", cmd=f"{sys.executable} {script} {{audio}} {{output}}").name.startswith("faster-whisper")


def test_evaluate_writes_a_korean_report_with_cer_and_per(tmp_path, monkeypatch):
    c = small_config()
    model = ChibiTTS(c).eval()
    checkpoint = tmp_path / "model"
    save_checkpoint(checkpoint, model, IDENTITY, 5)
    annotations = tmp_path / "annotations"
    write_annotations(tmp_path, c, "test", count=2)
    script = tmp_path / "asr.py"
    script.write_text(
        'import pathlib, sys\n'
        'text = "안녕하세요."\n'
        'pathlib.Path(sys.argv[2]).write_text(text, encoding="utf-8")\n')
    monkeypatch.setattr(evaluate, "PER_VOICE", 1)
    monkeypatch.setattr(evaluate, "NOVEL_SENTENCES", ("안녕하세요.",))
    output = tmp_path / "eval"
    evaluate.main(["--model", str(checkpoint), "--annotations", str(annotations), "--output", str(output),
                   "--device", "cpu", "--asr-backend", "command",
                   "--asr-cmd", f"{sys.executable} {script} {{audio}} {{output}}"])
    report = json.loads((output / "report.json").read_text())
    assert report["asr_model"].startswith("command")
    assert report["front_end_token_mismatches"]
    samples = report["samples"]
    assert samples and all("generated_cer" in s and "generated_per" in s for s in samples)
    assert all(s["generated_cer"] is not None and s["generated_per"] is not None for s in samples)
    assert any(s["group"] == "novel" for s in samples)
    generated = list((output / "audio").glob("*-generated.wav"))
    assert generated
    assert all(sf.info(path).samplerate == 24000 for path in generated)
