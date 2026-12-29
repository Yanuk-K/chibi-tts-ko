"""ROCm / gfx1151 device, precision and compile defaults without needing a GPU."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from chibi_tts import device as device_module
from chibi_tts.device import (describe, enable_compile, probe_device, resolve_device, resolve_precision)
from chibi_tts.model import ChibiTTS
from conftest import small_config


class FakeCuda:
    def __init__(self, name="AMD Radeon 8060S", arch="gfx1151", bf16=True):
        self.name, self.arch, self.bf16 = name, arch, bf16

    def is_available(self):
        return True

    def get_device_name(self, index):
        return self.name

    def get_device_properties(self, index):
        return SimpleNamespace(gcnArchName=self.arch, total_memory=125829120000, name=self.name)

    def is_bf16_supported(self):
        return self.bf16

    def get_device_capability(self, index):
        return (9, 0)


class FakeTorch:
    def __init__(self, cuda=None, hip="7.0.51831", mps=False):
        self.cuda = cuda or FakeCuda()
        self.version = SimpleNamespace(hip=hip)
        self.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))
        self.bfloat16 = "bf16"
        self.float16 = "fp16"


def test_gfx1151_selects_bf16_safe_dataloader_defaults_and_unified_memory():
    fake = FakeTorch()
    profile = probe_device("auto", torch_module=fake)
    assert profile.device == "cuda" and profile.is_rocm and profile.is_gfx1151 and profile.unified_memory
    assert profile.hip_version == "7.0.51831" and profile.gcn_arch == "gfx1151"
    assert (profile.num_workers, profile.pin_memory) == (0, False)
    assert resolve_precision("auto", profile.device, profile, torch_module=fake) == "bf16"
    assert resolve_device("rocm", torch_module=fake) == "cuda"
    header = describe(profile, "bf16")
    assert header["device"] == "cuda" and header["is_gfx1151"] and header["precision"] == "bf16"
    assert header["compile"] is False and header["pin_memory"] is False


def test_rocm_without_bf16_falls_back_to_fp32_and_rocm_requires_hip_build():
    fake = FakeTorch(cuda=FakeCuda(bf16=False))
    profile = probe_device("auto", torch_module=fake)
    assert resolve_precision("auto", profile.device, profile, torch_module=fake) == "fp32"
    cpu_torch = FakeTorch(cuda=FakeCuda(), hip=None)
    cpu_torch.cuda.is_available = lambda: False
    with pytest.raises(RuntimeError, match="ROCm build"):
        resolve_device("rocm", torch_module=cpu_torch)
    assert resolve_device("auto", torch_module=cpu_torch) == "cpu"
    assert resolve_precision("auto", "cpu", torch_module=cpu_torch) == "fp32"
    with pytest.raises(ValueError, match="CUDA/ROCm"):
        resolve_precision("bf16", "cpu", torch_module=cpu_torch)


def test_nvidia_defaults_to_bf16_and_pinned_workers_while_explicit_choice_is_respected():
    fake = FakeTorch(cuda=FakeCuda(name="NVIDIA L40S", arch="sm_90", bf16=True), hip=None)
    profile = probe_device("auto", torch_module=fake)
    assert profile.device == "cuda" and not profile.is_rocm and not profile.unified_memory
    assert (profile.num_workers, profile.pin_memory) == (4, True)
    assert resolve_precision("auto", profile.device, profile, torch_module=fake) == "bf16"
    assert resolve_precision("fp32", profile.device, profile, torch_module=fake) == "fp32"
    assert resolve_precision("fp16", profile.device, profile, torch_module=fake) == "fp16"
    with pytest.raises(ValueError):
        resolve_device("bogus", torch_module=fake)


def test_torch_compile_is_strictly_opt_in_and_keeps_state_dict_names(monkeypatch):
    model = ChibiTTS(small_config())
    before = set(model.state_dict())
    calls = []

    def fake_compile(function, **options):
        calls.append(options)
        return function

    monkeypatch.setattr(device_module.torch, "compile", fake_compile)
    enable_compile(model, log=lambda _: None)
    assert len(calls) == 3 and all(c["dynamic"] for c in calls)
    assert set(model.state_dict()) == before


def test_training_cli_exposes_rocm_precision_and_opt_in_compile_flags():
    command = str(Path(sys.executable).parent / "chibi-tts-ko")
    result = subprocess.run([command, "train", "--help"], capture_output=True, text=True, check=True)
    for flag in ("--device", "--precision", "--compile", "--num-workers", "--pin-memory"):
        assert flag in result.stdout
