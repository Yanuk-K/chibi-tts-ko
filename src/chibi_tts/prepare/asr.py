"""Korean ASR backends for dataset verification and evaluation.

``faster-whisper`` is the built-in backend. ``qwen3-asr`` and ``sensevoice`` are optional Python backends when their
packages are installed, and can also run through a local command; ``command`` always runs a shell template with
``{audio}`` / ``{output}`` placeholders. Verified studio corpora such as KSS can skip verification with
``--skip-asr-check``.
"""
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np

from ..audio import resample

ASR_BACKENDS = ("faster-whisper", "qwen3-asr", "sensevoice", "command", "none")
DEFAULT_WHISPER = "large-v3-turbo"
DEFAULT_QWEN = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_SENSE = "FunAudioLLM/SenseVoiceSmall"


def _audio16k(wave, sample_rate):
    return resample(np.asarray(wave, dtype=np.float32), int(sample_rate), 16000)


class FasterWhisperASR:
    name = "faster-whisper"

    def __init__(self, model=None, device="auto", compute_type=None):
        try:
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise RuntimeError("--asr-backend faster-whisper needs the optional faster-whisper package "
                               "(uv pip install faster-whisper) or pass --skip-asr-check") from error
        import torch
        self.model_id = model or DEFAULT_WHISPER
        if device in ("auto", "rocm"):
            device = "cpu" if (device == "rocm" or getattr(torch.version, "hip", None) is not None) else (
                "cuda" if torch.cuda.is_available() else "cpu")
        if compute_type is None:
            compute_type = "float16" if device == "cuda" else "int8"
        self.model = WhisperModel(self.model_id, device=device, compute_type=compute_type, cpu_threads=8)
        self.name = f"faster-whisper {self.model_id}"

    def transcribe(self, wave, sample_rate):
        audio = _audio16k(wave, sample_rate)
        segments, _ = self.model.transcribe(audio, language="ko", beam_size=5, condition_on_previous_text=False,
                                            temperature=0.0)
        return "".join(segment.text.strip() for segment in segments).strip()


class CommandASR:
    """Runs ``cmd`` with shell quoting; ``{audio}`` is a temporary 16 kHz WAV and ``{output}`` a text file.

    When the template has no ``{output}`` the transcript is read from stdout.
    """

    def __init__(self, cmd, name="command-asr"):
        if not cmd:
            raise ValueError("the command ASR backend needs --asr-cmd")
        self.cmd = str(cmd)
        self.name = name

    def transcribe(self, wave, sample_rate):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio, output = root / "audio.wav", root / "transcript.txt"
            sf.write(audio, _audio16k(wave, sample_rate), 16000, subtype="PCM_16")
            command = self.cmd.replace("{audio}", shlex.quote(str(audio))).replace("{output}", shlex.quote(str(output)))
            result = subprocess.run(command, shell=True, capture_output=True, text=True, check=True)
            if "{output}" in self.cmd:
                return output.read_text(encoding="utf-8").strip() if output.exists() else ""
            return result.stdout.strip()


class TransformersASR:
    """Optional HuggingFace speech-seq2seq ASR (Qwen3-ASR / SenseVoice), loaded lazily."""

    def __init__(self, model_id, name, processor_class=None, model_class=None):
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError as error:
            raise RuntimeError("this ASR backend needs transformers") from error
        self.model_id = model_id
        self.name = f"{name} {model_id}"
        processor_class = processor_class or AutoProcessor
        model_class = model_class or AutoModelForSpeechSeq2Seq
        self.processor = processor_class.from_pretrained(model_id, trust_remote_code=True)
        self.model = model_class.from_pretrained(model_id, trust_remote_code=True).eval()

    def transcribe(self, wave, sample_rate):
        import torch
        audio = _audio16k(wave, sample_rate)
        inputs = self.processor(audio=audio, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            output = self.model.generate(**inputs, language="ko", task="transcribe", max_new_tokens=256)
        decoded = self.processor.batch_decode(output, skip_special_tokens=True)
        return decoded[0].strip() if decoded else ""


def load_asr(backend="faster-whisper", model=None, cmd=None, device="auto", compute_type=None):
    """Build a Korean ASR backend, or return None for ``none``."""
    backend = "none" if backend is None else str(backend).lower()
    if backend == "none":
        return None
    if cmd and backend in ("command", "qwen3-asr", "sensevoice", "faster-whisper"):
        return CommandASR(cmd, name=f"{backend}-command")
    if backend == "faster-whisper":
        return FasterWhisperASR(model=model, device=device, compute_type=compute_type)
    if backend == "command":
        return CommandASR(cmd)
    if backend in ("qwen3-asr", "sensevoice"):
        model_id = model or (DEFAULT_QWEN if backend == "qwen3-asr" else DEFAULT_SENSE)
        if backend == "sensevoice":
            try:
                from funasr import AutoModel
            except ImportError:
                return TransformersASR(model_id, backend)
            model_obj = AutoModel(model=model_id, trust_remote_code=True)

            class SenseVoice:
                name = f"sensevoice {model_id}"

                def transcribe(self, wave, sample_rate):
                    import soundfile as sf
                    audio = _audio16k(wave, sample_rate)
                    result = model_obj.generate(input=audio, language="ko", use_itn=True)
                    return result[0]["text"].strip() if result else ""
            return SenseVoice()
        return TransformersASR(model_id, backend)
    raise ValueError(f"--asr-backend must be one of {', '.join(ASR_BACKENDS)}, not {backend!r}")
