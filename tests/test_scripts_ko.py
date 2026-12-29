"""Unit tests for the ROCm setup/training scripts and the Korean dataset downloader.

No network and no GPU are required: Hugging Face rows are synthetic dicts with decoded
arrays or WAV bytes, and local KSS fixtures are generated in ``tmp_path``.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADER_PATH = ROOT / "scripts" / "download_korean_dataset.py"
SCRIPTS = ROOT / "scripts"
REQUIRED_SCRIPTS = {"setup_rocm_gfx1151.sh", "train_kss_rocm.sh", "train_teacher_rocm.sh"}


@pytest.fixture(scope="module")
def downloader():
    spec = importlib.util.spec_from_file_location("download_korean_dataset", DOWNLOADER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_tone(path: Path, *, seconds: float = 0.2, sample_rate: int = 44100, channels: int = 2,
               frequency: float = 440.0) -> None:
    import numpy as np
    import soundfile as sf

    time = np.arange(int(seconds * sample_rate)) / sample_rate
    mono = 0.2 * np.sin(2 * np.pi * frequency * time)
    wave = np.stack((mono, 0.5 * mono), axis=1) if channels == 2 else mono
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave, sample_rate, subtype="PCM_16")


def wav_bytes(*, seconds: float = 0.1, sample_rate: int = 16000) -> bytes:
    import numpy as np
    import soundfile as sf

    time = np.arange(int(seconds * sample_rate)) / sample_rate
    mono = 0.1 * np.sin(2 * np.pi * 330.0 * time)
    buffer = io.BytesIO()
    sf.write(buffer, mono, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@pytest.fixture
def kss_dir(tmp_path: Path) -> Path:
    root = tmp_path / "KSS"
    # KSS transcript paths are 1/1_0001.wav while the audio lives under wavs/1/1_0001.wav.
    write_tone(root / "wavs" / "1" / "1_0001.wav", seconds=0.2, sample_rate=44100, channels=2)
    write_tone(root / "wavs" / "1" / "1_0002.wav", seconds=0.15, sample_rate=16000, channels=1)
    write_tone(root / "wavs" / "1" / "1_0003.wav", seconds=0.1, sample_rate=24000, channels=1)
    lines = [
        "1/1_0001.wav|원본 하나|확장 하나|분해 하나|0.2|one",
        "1/1_0002.wav|원본 둘||분해 둘|0.15|two",
        "",
        "1/1_0003.wav|원본 셋|확장 셋|분해 셋|0.1|three",
    ]
    (root / "transcript.v.1.4.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_parse_kss_transcript_uses_expanded_text_and_enforces_limit(downloader, kss_dir):
    rows = downloader.parse_kss_transcript(kss_dir / "transcript.v.1.4.txt", kss_dir)
    assert len(rows) == 3
    assert [row["text"] for row in rows] == ["확장 하나", "원본 둘", "확장 셋"]
    assert all(row["speaker"] == "kss" for row in rows)
    assert all(row["audio"].is_file() for row in rows)
    limited = downloader.parse_kss_transcript(kss_dir / "transcript.v.1.4.txt", kss_dir, limit=2)
    assert [row["text"] for row in limited] == ["확장 하나", "원본 둘"]


def test_convert_kss_writes_24k_mono_wavs_and_clean_manifest(downloader, kss_dir, tmp_path):
    import soundfile as sf

    output = tmp_path / "out"
    summary = downloader.convert_kss(kss_dir, output)
    assert summary["rows"] == 3
    manifest_path = output / "manifest.jsonl"
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    rows = [json.loads(line) for line in lines]
    for row in rows:
        assert set(row) == {"audio", "text", "speaker"}
        relative = Path(row["audio"])
        assert not relative.is_absolute()
        assert ".." not in relative.parts
        assert relative.parts[0] == "wavs"
        audio_path = output / relative
        assert audio_path.is_file()
        info = sf.info(str(audio_path))
        assert info.samplerate == 24000
        assert info.channels == 1
        assert info.subtype == "PCM_16"
        assert info.frames > 0
    assert rows[0]["text"] == "확장 하나"
    assert rows[0]["speaker"] == "kss"
    assert not list(output.rglob("*.tmp"))


def test_convert_kss_limit_and_dry_run_behavior(downloader, kss_dir, tmp_path, capsys):
    output = tmp_path / "limited"
    assert downloader.main(["--dataset", "kss", "--local-dir", str(kss_dir), "--output", str(output),
                            "--limit", "2"]) == 0
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert len(list((output / "wavs").glob("*.wav"))) == 2

    dry_output = tmp_path / "dry"
    capsys.readouterr()
    assert downloader.main(["--dataset", "kss", "--local-dir", str(kss_dir), "--output", str(dry_output),
                            "--dry-run"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["dry_run"] is True
    assert payload["rows"] == 3
    assert payload["source"] == "local"
    assert not dry_output.exists()


def test_existing_manifest_requires_force(downloader, kss_dir, tmp_path, capsys):
    output = tmp_path / "out"
    args = ["--dataset", "kss", "--local-dir", str(kss_dir), "--output", str(output)]
    assert downloader.main(args) == 0
    capsys.readouterr()
    assert downloader.main(args) == 1
    assert "already exists" in capsys.readouterr().err
    assert downloader.main(args + ["--force"]) == 0


@pytest.mark.parametrize("relative", ["../outside.wav", "wavs/../../outside.wav", "/etc/passwd"])
def test_local_kss_rejects_path_traversal_and_absolute_paths(downloader, tmp_path, relative):
    root = tmp_path / "bad"
    root.mkdir()
    write_tone(tmp_path / "outside.wav")
    (root / "transcript.v.1.4.txt").write_text(f"{relative}|원본|확장|분해|0.2|en\n", encoding="utf-8")
    output = tmp_path / "out"
    assert downloader.main(["--dataset", "kss", "--local-dir", str(root), "--output", str(output)]) == 1
    assert not output.exists()


def test_local_kss_rejects_symlink_escape(downloader, tmp_path):
    root = tmp_path / "bad"
    (root / "wavs").mkdir(parents=True)
    outside = tmp_path / "outside.wav"
    write_tone(outside)
    link = root / "wavs" / "link.wav"
    try:
        link.symlink_to(outside)
    except OSError as error:  # pragma: no cover - Linux CI supports symlinks
        pytest.skip(f"symlinks unavailable: {error}")
    (root / "transcript.v.1.4.txt").write_text("wavs/link.wav|원본|확장|분해|0.2|en\n", encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        downloader.parse_kss_transcript(root / "transcript.v.1.4.txt", root)
    output = tmp_path / "out"
    assert downloader.main(["--dataset", "kss", "--local-dir", str(root), "--output", str(output)]) == 1
    assert not output.exists()


def test_local_kss_reports_missing_audio_with_line_number(downloader, tmp_path, capsys):
    root = tmp_path / "KSS"
    root.mkdir()
    (root / "transcript.v.1.4.txt").write_text("1/missing.wav|원본|확장|분해|0.2|en\n", encoding="utf-8")
    output = tmp_path / "out"
    assert downloader.main(["--dataset", "kss", "--local-dir", str(root), "--output", str(output)]) == 1
    error = capsys.readouterr().err
    assert ":1:" in error and "not found" in error
    assert not output.exists()


def test_convert_hf_rows_kss_schema_fallback_and_limit(downloader, tmp_path):
    import numpy as np
    import soundfile as sf

    time = np.arange(int(0.1 * 44100)) / 44100
    stereo = np.stack((0.2 * np.sin(2 * np.pi * 440 * time), 0.1 * np.sin(2 * np.pi * 220 * time)))
    rows = [
        {"audio": {"array": stereo, "sampling_rate": 44100}, "original_script": "원문 하나",
         "expanded_script": "확장 하나", "duration": 0.1},
        {"audio": {"array": stereo[0], "sampling_rate": 44100}, "original_script": "원문 둘",
         "expanded_script": "", "duration": 0.1},
        {"audio": {"array": stereo[0], "sampling_rate": 44100}, "original_script": "원문 셋",
         "expanded_script": "확장 셋", "duration": 0.1},
    ]
    output = tmp_path / "hf-kss"
    summary = downloader.convert_hf_rows(rows, output, dataset_name="kss",
                                         text_columns=("expanded_script", "original_script"),
                                         speaker_override="kss")
    assert summary["rows"] == 3
    manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["text"] for row in manifest] == ["확장 하나", "원문 둘", "확장 셋"]
    assert all(row["speaker"] == "kss" for row in manifest)
    for row in manifest:
        info = sf.info(str(output / row["audio"]))
        assert (info.samplerate, info.channels, info.subtype) == (24000, 1, "PCM_16")

    limited_output = tmp_path / "hf-kss-limited"
    limited = downloader.convert_hf_rows(rows, limited_output, dataset_name="kss",
                                         text_columns=("expanded_script", "original_script"),
                                         speaker_override="kss", limit=2)
    assert limited["rows"] == 2
    assert len((limited_output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_convert_hf_rows_zeroth_schema_and_source_speaker_filter(downloader, tmp_path):
    rows = [
        {"id": "zeroth-a", "speaker_id": 61, "text": "첫 문장", "audio": {"array": [0.0] * 1600, "sampling_rate": 16000}},
        {"id": "zeroth-b", "speaker_id": 62, "text": "다른 화자", "audio": {"array": [0.0] * 1600, "sampling_rate": 16000}},
        {"id": "zeroth-c", "speaker_id": 61, "text": "두 번째 문장", "audio": {"array": [0.0] * 1600, "sampling_rate": 16000}},
    ]
    output = tmp_path / "hf-zeroth"
    summary = downloader.convert_hf_rows(rows, output, dataset_name="zeroth", speaker_column="speaker_id",
                                         speaker_prefix="zeroth-", source_speaker="61")
    assert summary["rows"] == 2
    assert summary["speakers"] == ["zeroth-61"]
    manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["text"] for row in manifest] == ["첫 문장", "두 번째 문장"]
    assert all(row["speaker"] == "zeroth-61" for row in manifest)


def test_convert_hf_rows_missing_speaker_column_fails_loudly(downloader, tmp_path):
    rows = [{"text": "안녕", "audio": {"array": [0.1] * 1600, "sampling_rate": 16000}}]
    with pytest.raises(ValueError, match="missing speaker column"):
        downloader.convert_hf_rows(rows, tmp_path / "out", dataset_name="custom", speaker_column="speaker")
    summary = downloader.convert_hf_rows(rows, tmp_path / "out-default", dataset_name="custom",
                                         speaker_column="speaker", speaker_override="default")
    assert summary["rows"] == 1
    assert summary["speakers"] == ["default"]


def test_convert_custom_hf_columns_and_audio_bytes(downloader, tmp_path):
    rows = [
        {"sentence": "안녕하세요", "wav": wav_bytes(), "voice": "spk-a"},
        {"sentence": "반갑습니다", "wav": {"bytes": wav_bytes(seconds=0.12), "path": None}, "voice": "spk-b"},
    ]
    output = tmp_path / "hf-custom"
    summary = downloader.convert_hf_rows(rows, output, dataset_name="custom",
                                         text_columns=("sentence",), audio_column="wav", speaker_column="voice")
    assert summary["rows"] == 2
    assert summary["speakers"] == ["spk-a", "spk-b"]
    manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["text"] for row in manifest] == ["안녕하세요", "반갑습니다"]
    for row in manifest:
        info = __import__("soundfile").info(str(output / row["audio"]))
        assert (info.samplerate, info.channels) == (24000, 1)


def test_select_parquet_files_handles_split_and_config(downloader):
    files = [
        "README.md",
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
        "data/test-00000-of-00001.parquet",
    ]
    assert downloader.select_parquet_files(files, "train") == [
        "data/train-00000-of-00002.parquet",
        "data/train-00001-of-00002.parquet",
    ]
    assert downloader.select_parquet_files(files, "test") == ["data/test-00000-of-00001.parquet"]
    with pytest.raises(ValueError, match="no Parquet files for split"):
        downloader.select_parquet_files(files, "validation")

    configured = ["cfg-a/train-00000.parquet", "cfg-b/train-00000.parquet"]
    assert downloader.select_parquet_files(configured, "train", "cfg-b") == ["cfg-b/train-00000.parquet"]
    with pytest.raises(ValueError, match="no Parquet files under config"):
        downloader.select_parquet_files(configured, "train", "cfg-c")

    single = ["data/train.parquet"]
    assert downloader.select_parquet_files(single, "train") == ["data/train.parquet"]


def test_output_names_are_hash_derived_and_cannot_escape(downloader, tmp_path):
    write_tone(tmp_path / "tone.wav")
    output = tmp_path / "out"
    summary = downloader.convert_items(
        [{"id": "../../evil name/with/slashes", "text": "안녕", "speaker": "s", "audio": tmp_path / "tone.wav"}],
        output)
    assert summary["rows"] == 1
    row = json.loads((output / "manifest.jsonl").read_text(encoding="utf-8"))
    assert row["audio"].startswith("wavs/")
    assert ".." not in Path(row["audio"]).parts
    assert (output / row["audio"]).resolve().is_relative_to(output.resolve())
    assert downloader.wav_relative_path("a/b").startswith("wavs/")


def test_hf_dry_run_is_offline_and_writes_nothing(downloader, tmp_path, capsys):
    from_max = tmp_path / "kss"
    capsys.readouterr()
    assert downloader.main(["--dataset", "kss", "--output", str(from_max), "--limit", "10", "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["dry_run"] is True
    assert payload["hf_id"] == "Bingsu/KSS_Dataset"
    assert payload["split"] == "train"
    assert payload["limit"] == 10
    assert not from_max.exists()

    zeroth_out = tmp_path / "zeroth"
    assert downloader.main(["--dataset", "zeroth", "--output", str(zeroth_out), "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["hf_id"] == "kresnik/zeroth_korean"
    assert not zeroth_out.exists()

    with pytest.raises(SystemExit) as error:
        downloader.main(["--dataset", "custom-hf", "--output", str(tmp_path / "custom"), "--dry-run"])
    assert error.value.code == 2


def test_invalid_limit_is_rejected(downloader):
    with pytest.raises(SystemExit) as error:
        downloader.main(["--dataset", "kss", "--output", "/tmp/unused", "--limit", "0", "--dry-run"])
    assert error.value.code == 2


def test_all_shell_scripts_pass_bash_syntax_and_are_executable():
    scripts = sorted(SCRIPTS.glob("*.sh"))
    names = {script.name for script in scripts}
    assert REQUIRED_SCRIPTS <= names
    result = subprocess.run(["bash", "-n", *[str(script) for script in scripts]], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for name in REQUIRED_SCRIPTS:
        assert os.access(SCRIPTS / name, os.X_OK), name
    assert os.access(DOWNLOADER_PATH, os.X_OK)


def test_script_help_and_required_env_contracts():
    kss_help = subprocess.run([str(SCRIPTS / "train_kss_rocm.sh"), "--help"], capture_output=True, text=True)
    assert kss_help.returncode == 0, kss_help.stderr
    assert "OUT_DIR" in kss_help.stdout and "STEPS" in kss_help.stdout and "PRECISION" in kss_help.stdout

    teacher_help = subprocess.run([str(SCRIPTS / "train_teacher_rocm.sh"), "--help"], capture_output=True, text=True)
    assert teacher_help.returncode == 0, teacher_help.stderr
    assert "MODE" in teacher_help.stdout and "REF_WAV" in teacher_help.stdout and "TEACHER" in teacher_help.stdout

    downloader_help = subprocess.run([sys.executable, str(DOWNLOADER_PATH), "--help"], capture_output=True, text=True)
    assert downloader_help.returncode == 0, downloader_help.stderr
    assert "--dataset" in downloader_help.stdout and "--dry-run" in downloader_help.stdout

    kss_script = (SCRIPTS / "train_kss_rocm.sh").read_text(encoding="utf-8")
    for token in ("prepare import-dataset", "checkpoint", "speak", "--device", "--precision", "--steps",
                  "EPOCHS", "STEPS", "BATCH_SIZE", "PRECISION", "OUT_DIR"):
        assert token in kss_script, token
    teacher_script = (SCRIPTS / "train_teacher_rocm.sh").read_text(encoding="utf-8")
    for token in ("prepare dataset", "add-voice", "TEACHER_CMD", "REF_WAV", "OUT_DIR", "EPOCHS", "STEPS",
                  "BATCH_SIZE", "PRECISION", "speak"):
        assert token in teacher_script, token
    setup_script = (SCRIPTS / "setup_rocm_gfx1151.sh").read_text(encoding="utf-8")
    for token in ("https://stable.repo.amd.com/rocm/whl-next/", "torch[device-gfx1151]==",
                  "torchvision[device-gfx1151]==", "torchaudio==", "2.15.0", "0.29.2", "2.11.1", "10.2.0",
                  "torch.cuda.is_available()", "get_device_name(0)", "torchfcpe", "map_location"):
        assert token in setup_script, token
    assert "download.pytorch.org/whl/rocm" not in setup_script
    assert "amd-torch-device-gfx1151" in setup_script


def test_docs_recommend_official_amd_rocm10_2_gfx1151_wheels():
    docs = (ROOT / "docs" / "KOREAN_TRAINING.md").read_text(encoding="utf-8")
    for token in ("https://stable.repo.amd.com/rocm/whl-next/",
                  "torch[device-gfx1151]==2.15.0+rocm10.2.0",
                  "torchvision[device-gfx1151]==0.29.2+rocm10.2.0",
                  "torchaudio==2.11.1+rocm10.2.0",
                  "amd-torch-device-gfx1151", "amd-torchvision-device-gfx1151"):
        assert token in docs, token


def test_data_extra_installs_the_huggingface_downloader_dependencies():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    data = project["project"]["optional-dependencies"]["data"]
    assert any(requirement.lower().startswith("huggingface-hub") for requirement in data)
    assert any(requirement.lower().startswith("pyarrow") for requirement in data)


def test_ci_workflow_yaml_is_valid_and_runs_required_checks():
    workflow_path = ROOT / ".github" / "workflows" / "ci.yml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    for event in ("push", "pull_request"):
        assert event in triggers
        assert "main" in triggers[event]["branches"]
    assert workflow["concurrency"]["cancel-in-progress"] is True
    jobs = workflow["jobs"]
    assert "test" in jobs and "shell-syntax" in jobs
    matrix = jobs["test"]["strategy"]["matrix"]["python-version"]
    assert matrix == ["3.11", "3.12"]
    commands = [step.get("run", "") for job in jobs.values() for step in job.get("steps", [])]
    assert any("uv sync" in command for command in commands)
    assert any("pytest -v" in command for command in commands)
    assert any("bash -n scripts/*.sh" in command for command in commands)
