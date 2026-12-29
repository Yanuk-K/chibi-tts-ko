"""The Korean teacher abstraction, its command/HTTP adapters, and the CTC check."""
import base64
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from chibi_tts.prepare.align import BaseRecognizer
from chibi_tts.prepare.dataset import read_jsonl, teacher_jobs
from chibi_tts.prepare import teacher as teacher_module
from chibi_tts.prepare.teacher import (CustomCommandTeacher, EdgeTeacher, HttpTeacher, compare, create_teacher,
                                       hear, judge, make_voice, speak, check)
from chibi_tts.text import KoreanReader, layer1


FAKE_TTS = textwrap.dedent('''\
    #!{python}
    import json, os, sys, numpy as np, soundfile as sf
    from pathlib import Path
    Path(sys.argv[0] + ".args").write_text(json.dumps(sys.argv[1:]))
    Path(sys.argv[0] + ".env").write_text(json.dumps(dict(os.environ)))
    output = Path(sys.argv[2])
    rate = 48000
    wave = 0.5 * np.sin(np.arange(rate // 2) * 2 * np.pi * 200 / rate)
    sf.write(output, wave, rate)
''')


class CheckTests(unittest.TestCase):
    def test_missing_phonemes_in_a_row_fail_a_clip_that_the_error_rate_would_pass(self):
        reader = KoreanReader()
        text = "신발 한 짝만 젖었어요."
        truth = [s for s in layer1(text)[0] if s.startswith(("L_", "V_", "T_"))]
        self.assertEqual(compare(truth, truth), (0.0, 0))
        dropped = truth[2:]
        per, missing = compare(truth, dropped)
        self.assertLess(per, 0.15)
        self.assertEqual(missing, 2)
        self.assertFalse(judge(reader, text, dropped)["ok"])
        scattered = truth[:3] + truth[4:10] + truth[11:]
        self.assertEqual(compare(truth, scattered)[1], 1)
        self.assertTrue(judge(reader, text, scattered)["ok"])
        other = [s for s in layer1("오늘은 맑은 날씨입니다.")[0] if s.startswith(("L_", "V_", "T_"))]
        self.assertFalse(judge(reader, text, other)["ok"])

    def test_the_recogniser_is_heard_by_greedy_decoding(self):
        class Recognizer:
            blank, labels = 0, ("<pad>", "L_ㄱ", "V_ㅏ", "<sil>")

            def log_probs(self, wave, rate):
                path = [0, 1, 1, 0, 2, 3, 2, 2, 0, 0]
                return np.eye(4)[path]
        self.assertEqual(hear(Recognizer(), None, 16000), ["L_ㄱ", "V_ㅏ", "<sil>", "V_ㅏ"])


class CommandTeacherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.script = self.root / "fake_tts.py"
        self.script.write_text(FAKE_TTS.format(python=sys.executable))
        self.script.chmod(self.script.stat().st_mode | stat.S_IEXEC)
        self.cmd = f"{sys.executable} {self.script} {{text}} {{output}}"

    def tearDown(self):
        self.directory.cleanup()

    def test_the_command_teacher_speaks_every_clip_once_at_24k(self):
        jobs = teacher_jobs([{"text_id": f"t{n}", "text": "안녕하세요.", "split": "train"} for n in range(3)], ["sunhi"])
        folder = self.root / "teacher"
        teacher = CustomCommandTeacher(self.cmd, name="custom")
        voice = teacher.make_voice([self.root / "ref.wav"], self.root / "voices" / "sunhi")
        self.assertEqual(json.loads(voice.read_text())["engine"], "command")
        manifest = speak(jobs[:2], {"sunhi": voice}, folder, teacher, log=lambda _: None)
        speak(jobs, {"sunhi": voice}, folder, teacher, log=lambda _: None)
        rows = read_jsonl(manifest)
        self.assertEqual([row["id"] for row in rows], ["t0_sunhi", "t1_sunhi", "t2_sunhi"])
        wave, rate = sf.read(folder / rows[0]["audio"])
        self.assertEqual((rate, len(wave)), (24000, 12000))
        self.assertAlmostEqual(float(np.abs(wave).max()), teacher_module.PEAK, places=3)
        self.assertEqual(rows[0]["teacher_model"], "custom:command")
        self.assertEqual(rows[0]["stop"], "complete")

    def test_command_placeholders_and_environment_reach_the_teacher(self):
        output = self.root / "out.wav"
        voice = self.root / "voice.json"
        voice.write_text(json.dumps({"engine": "command", "references": [str(self.root / "ref.wav")]}))
        teacher = CustomCommandTeacher(self.cmd, name="custom")
        teacher.speak_one("안녕하세요.", voice, output, seed=7, voice_id="sunhi")
        self.assertTrue(output.exists())
        env = json.loads(Path(str(self.script) + ".env").read_text())
        self.assertEqual(env["CHIBI_TTS_LANGUAGE"], "ko")
        self.assertEqual(env["CHIBI_TTS_VOICE_ID"], "sunhi")
        self.assertEqual(env["CHIBI_TTS_SEED"], "7")
        self.assertTrue(env["CHIBI_TTS_TEXT"] == "안녕하세요.")
        self.assertEqual(json.loads(Path(str(self.script) + ".args").read_text())[:2], ["안녕하세요.", str(output.resolve())])

    def test_traversal_text_ids_stay_inside_the_teacher_output_folder(self):
        absolute = str(self.root / "outside" / "evil")
        jobs = teacher_jobs([
            {"text_id": absolute, "text": "안녕하세요.", "split": "train"},
            {"text_id": "../../escape", "text": "반갑습니다.", "split": "train"},
        ], ["sunhi"])
        folder = self.root / "teacher"
        teacher = CustomCommandTeacher(self.cmd, name="custom")
        voice = teacher.make_voice([], self.root / "voices" / "sunhi", voice_id="sunhi")
        manifest = speak(jobs, {"sunhi": voice}, folder, teacher, log=lambda _: None)
        rows = read_jsonl(manifest)
        self.assertEqual([row["id"] for row in rows], [job["id"] for job in jobs])
        self.assertEqual([row["text_id"] for row in rows], [absolute, "../../escape"])
        self.assertEqual(len(list((folder / "wav24").glob("*.wav"))), 2)
        self.assertEqual(len(list((folder / "raw").glob("*.raw.wav"))), 2)
        for row in rows:
            audio = Path(row["audio"])
            self.assertFalse(audio.is_absolute())
            self.assertNotIn("..", audio.parts)
            resolved = (folder / audio).resolve()
            self.assertTrue(resolved.is_file())
            self.assertEqual(resolved.parent, (folder / "wav24").resolve())
            self.assertTrue(resolved.is_relative_to(folder.resolve()))
        self.assertFalse((self.root / "outside").exists())
        self.assertFalse((self.root / "escape_sunhi.wav").exists())

    def test_custom_command_never_uses_a_shell_and_substitutes_placeholders_once(self):
        script = self.root / "argv_tts.py"
        argv_path = self.root / "argv.json"
        marker = self.root / "pwned.txt"
        script.write_text(textwrap.dedent(f'''\
            import json, sys
            from pathlib import Path
            import numpy as np, soundfile as sf
            argv = sys.argv[1:]
            Path({str(argv_path)!r}).write_text(json.dumps(argv, ensure_ascii=False))
            output = Path(argv[argv.index("--output") + 1])
            sf.write(output, np.zeros(2400, dtype=np.float32), 48000)
        '''))
        template = f"{sys.executable} {script} --text {{text}} --seed {{seed}} --output {{output}} --reference {{reference}}"
        teacher = CustomCommandTeacher(template, name="custom")
        voice = teacher.make_voice([], self.root / "voices" / "argv", voice_id="sunhi")
        text = "$HOME $(touch " + str(marker) + ") `echo pwned` {seed} {output}"
        output = self.root / "argv-out.wav"
        teacher.speak_one(text, voice, output, seed=7, voice_id="sunhi")
        argv = json.loads(argv_path.read_text(encoding="utf-8"))
        self.assertEqual(argv, ["--text", text, "--seed", "7", "--output", str(output.resolve())])
        self.assertIn("$HOME", argv[1])
        self.assertIn("$(touch ", argv[1])
        self.assertIn("`echo pwned`", argv[1])
        self.assertIn("{seed}", argv[1])
        self.assertIn("{output}", argv[1])
        self.assertFalse(marker.exists())

        reference = self.root / "reference $HOME (voice).wav"
        referenced = teacher.make_voice([reference], self.root / "voices" / "referenced", voice_id="sunhi")
        second = self.root / "argv-ref.wav"
        teacher.speak_one("참조.", referenced, second, seed=9, voice_id="sunhi")
        argv = json.loads(argv_path.read_text(encoding="utf-8"))
        index = argv.index("--reference")
        self.assertEqual(argv[index + 1], str(reference.resolve()))
        self.assertEqual(argv[argv.index("--text") + 1], "참조.")
        self.assertEqual(argv[argv.index("--seed") + 1], "9")

    def test_preset_teachers_require_a_command_argument(self):
        with self.assertRaisesRegex(ValueError, "--teacher-cmd"):
            create_teacher("qwen3-tts")
        with self.assertRaisesRegex(ValueError, "--teacher-cmd"):
            create_teacher("cosyvoice")
        with self.assertRaisesRegex(ValueError, "--teacher-cmd"):
            create_teacher("f5-tts")
        teacher = create_teacher("custom", cmd=self.cmd)
        self.assertIsInstance(teacher, CustomCommandTeacher)

    def test_http_teacher_posts_json_and_writes_audio(self):
        buffer = io.BytesIO()
        sf.write(buffer, 0.1 * np.sin(np.arange(2400) / 10), 24000, format="WAV")
        audio = buffer.getvalue()

        class Response:
            headers = {"Content-Type": "audio/wav"}

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return audio

        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["body"] = json.loads(request.data.decode())
            return Response()

        teacher = HttpTeacher("http://127.0.0.1:9000/tts")
        voice = teacher.make_voice([self.root / "ref.wav"], self.root / "voices" / "me")
        with patch.object(teacher_module.urllib.request, "urlopen", fake_urlopen):
            out = self.root / "http.wav"
            teacher.speak_one("안녕하세요.", voice, out, seed=3, voice_id="me")
        self.assertEqual(seen["url"], "http://127.0.0.1:9000/tts")
        self.assertEqual(seen["body"]["text"], "안녕하세요.")
        self.assertEqual(seen["body"]["language"], "ko")
        self.assertEqual(out.read_bytes(), audio)

    def test_edge_teacher_maps_voice_names_without_needing_a_clone(self):
        teacher = EdgeTeacher()
        voice = teacher.make_voice([], self.root / "edge" / "sunhi", voice_id="sunhi")
        self.assertIn("ko-KR-SunHiNeural", teacher.describe(voice))
        voice = teacher.make_voice([], self.root / "edge" / "injoon", voice_id="injoon")
        self.assertIn("ko-KR-InJoonNeural", teacher.describe(voice))
        custom = EdgeTeacher(voice="ko-KR-HyunsuMultilingualNeural")
        voice = custom.make_voice([], self.root / "edge" / "custom", voice_id="anything")
        self.assertIn("Hyunsu", custom.describe(voice))


class RecordingRecognizer(BaseRecognizer):
    blank = 0
    labels = tuple(f"L{i}" for i in range(8))

    def __init__(self, mapping, onsets, frames):
        import numpy as np
        self.mapping = mapping
        self.jar = np.full((frames, len(self.labels)), np.log(0.01 / len(mapping)), dtype=np.float32)
        self.jar[:, 0] = np.log(0.99)
        for label, frame in enumerate(onsets, start=1):
            self.jar[frame] = np.log(0.01 / len(mapping))
            self.jar[frame, label] = np.log(0.99)

    def labels_for(self, symbol):
        return self.mapping[symbol]

    def log_probs(self, wave, sample_rate):
        return self.jar


class ClipCheckTests(unittest.TestCase):
    def test_check_verifies_a_clip_by_forced_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rate = 24000
            time = np.arange(rate) / rate
            wave = 0.2 * np.sin(2 * np.pi * 200 * time)
            audio = root / "wav24" / "a.wav"
            audio.parent.mkdir(parents=True)
            sf.write(audio, wave, rate)
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({"id": "a", "text": "가노.", "audio": "wav24/a.wav"}, ensure_ascii=False) + "\n")
            symbols = layer1("가노.")[0]
            phones = [s for s in symbols if s.startswith(("L_", "V_", "T_"))]
            mapping = {phone: [i + 1] for i, phone in enumerate(dict.fromkeys(phones))}
            frames = 100
            recognizer = RecordingRecognizer(mapping, [10, 18, 26, 34], frames)
            output = check(manifest, root / "check.jsonl", recognizer, log=lambda _: None)
            rows = read_jsonl(output)
            self.assertEqual(len(rows), 1)
            self.assertTrue(rows[0]["ok"])
            self.assertIn("qc", rows[0])
