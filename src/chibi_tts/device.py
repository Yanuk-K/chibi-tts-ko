"""Device, precision and memory defaults for local training and inference.

PyTorch exposes AMD ROCm GPUs through the ``cuda`` API, so a ROCm build reports ``torch.version.hip`` while
``torch.cuda.is_available()`` is true. ``gfx1151`` (Strix Halo / Radeon 8060S) uses unified memory: pinned memory and
DataLoader workers gain nothing and can exhaust an APU's RAM, so they default off there.
"""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import os

import torch


@dataclass(frozen=True)
class DeviceProfile:
    requested: str
    device: str
    is_rocm: bool
    is_gfx1151: bool
    unified_memory: bool
    device_name: str
    hip_version: str
    gcn_arch: str
    total_memory_mb: float
    num_workers: int
    pin_memory: bool

    def to_dict(self):
        return asdict(self)


DEVICE_CHOICES = ("auto", "cuda", "rocm", "mps", "cpu")
PRECISION_CHOICES = ("auto", "bf16", "fp16", "fp32")


def _mps_available(torch_module):
    backend = getattr(getattr(torch_module, "backends", None), "mps", None)
    return bool(getattr(backend, "is_available", lambda: False)())


def resolve_device(requested="auto", torch_module=None):
    """Resolve ``auto|cuda|rocm|mps|cpu`` to the PyTorch device string. ``rocm`` requires a ROCm build."""
    torch_module = torch_module or torch
    requested = str(requested).lower()
    if requested not in DEVICE_CHOICES:
        raise ValueError(f"--device must be one of {', '.join(DEVICE_CHOICES)}, not {requested!r}")
    cuda_available = bool(torch_module.cuda.is_available())
    hip_version = getattr(torch_module.version, "hip", None)
    if requested == "cpu":
        return "cpu"
    if requested == "rocm":
        if hip_version is None:
            raise RuntimeError("--device rocm needs a ROCm build of PyTorch (torch.version.hip is None)")
        if not cuda_available:
            raise RuntimeError("--device rocm: PyTorch sees no ROCm HIP device")
        return "cuda"
    if requested == "cuda":
        if not cuda_available:
            raise RuntimeError("--device cuda: PyTorch sees no CUDA/ROCm device")
        return "cuda"
    if requested == "mps":
        if not _mps_available(torch_module):
            raise RuntimeError("--device mps: MPS is not available")
        return "mps"
    if cuda_available:
        return "cuda"
    if _mps_available(torch_module):
        return "mps"
    return "cpu"


def _unified_memory(name, gcn_arch, is_rocm):
    override = os.environ.get("CHIBI_TTS_UNIFIED_MEMORY")
    if override is not None:
        return override.strip().lower() in ("1", "true", "yes", "on")
    if not is_rocm:
        return False
    lowered = f"{name} {gcn_arch}".lower()
    return ("gfx1151" in lowered or "8060s" in lowered or "ryzen ai max" in lowered or "strix halo" in lowered)


def probe_device(requested="auto", torch_module=None):
    """Resolve the device and probe its ROCm/GCN/unified-memory properties."""
    torch_module = torch_module or torch
    device = resolve_device(requested, torch_module=torch_module)
    hip = getattr(torch_module.version, "hip", None)
    is_rocm = device == "cuda" and hip is not None
    name = gcn_arch = ""
    total_mb = 0.0
    if device == "cuda":
        name = str(torch_module.cuda.get_device_name(0))
        properties = torch_module.cuda.get_device_properties(0)
        gcn_arch = str(getattr(properties, "gcnArchName", "") or getattr(properties, "name", ""))
        total_mb = float(getattr(properties, "total_memory", 0) or 0) / (1024 * 1024)
    unified = _unified_memory(name, gcn_arch, is_rocm)
    is_gfx1151 = is_rocm and ("gfx1151" in gcn_arch.lower() or "8060s" in name.lower())
    if device == "cuda":
        num_workers, pin_memory = (0, False) if (is_rocm or unified) else (4, True)
    else:
        num_workers, pin_memory = 0, False
    return DeviceProfile(requested=str(requested).lower(), device=device, is_rocm=is_rocm, is_gfx1151=is_gfx1151,
                         unified_memory=unified, device_name=name, hip_version=str(hip or ""), gcn_arch=gcn_arch,
                         total_memory_mb=round(total_mb, 1), num_workers=num_workers, pin_memory=pin_memory)


def _bf16_supported(torch_module, device):
    if device != "cuda":
        return False
    checker = getattr(torch_module.cuda, "is_bf16_supported", None)
    if checker is not None:
        try:
            return bool(checker())
        except Exception:
            pass
    major = int(getattr(torch_module.cuda.get_device_capability(0), "__getitem__", lambda i: 8)(0))
    return major >= 8


def resolve_precision(requested="auto", device="cuda", profile=None, torch_module=None):
    """Resolve ``auto|bf16|fp16|fp32``. ``gfx1151`` defaults to bf16, then fp32 when bf16 is unsupported."""
    torch_module = torch_module or torch
    requested = str(requested).lower()
    if requested not in PRECISION_CHOICES:
        raise ValueError(f"--precision must be one of {', '.join(PRECISION_CHOICES)}, not {requested!r}")
    if requested != "auto":
        if requested != "fp32" and not str(device).startswith("cuda"):
            raise ValueError(f"--precision {requested} needs a CUDA/ROCm device; use fp32 on {device}")
        if requested == "bf16" and not _bf16_supported(torch_module, str(device)):
            raise RuntimeError("--precision bf16: this GPU does not support bfloat16")
        return requested
    if not str(device).startswith("cuda"):
        return "fp32"
    if _bf16_supported(torch_module, str(device)):
        return "bf16"
    if profile is not None and profile.is_rocm:
        return "fp32"
    return "fp16"


def precision_dtype(precision, torch_module=None):
    torch_module = torch_module or torch
    return {"fp32": None, "bf16": torch_module.bfloat16, "fp16": torch_module.float16}[precision]


def autocast_context(precision, device, torch_module=None):
    """``torch.autocast`` for bf16/fp16 on a CUDA/ROCm device, else a null context."""
    dtype = precision_dtype(precision, torch_module)
    if dtype is None:
        return nullcontext()
    device_type = "cuda" if str(device).startswith("cuda") else str(device)
    return torch_module.autocast(device_type=device_type, dtype=dtype, enabled=True)


def dataloader_defaults(requested="auto", torch_module=None):
    """``(num_workers, pin_memory, profile)`` safe for this device; unified-memory APUs use 0 and False."""
    profile = probe_device(requested, torch_module=torch_module)
    return profile.num_workers, profile.pin_memory, profile


def enable_compile(model, log=print):
    """Compile the three Transformer stacks in place (opt-in with ``--compile``). State dict names stay unchanged."""
    compiled = 0
    for stack in (model.encoder, model.prosody_stack, model.acoustic_stack):
        stack.forward = torch.compile(stack.forward, dynamic=True)
        compiled += 1
    log(f"torch.compile enabled on {compiled} Transformer stacks")
    return model


def describe(profile, precision, compiled=False, num_workers=None, pin_memory=None):
    """The training header recorded in stdout and metrics."""
    return {
        "device": profile.device, "requested_device": profile.requested, "device_name": profile.device_name,
        "is_rocm": profile.is_rocm, "is_gfx1151": profile.is_gfx1151,
        "unified_memory": profile.unified_memory, "hip_version": profile.hip_version, "gcn_arch": profile.gcn_arch,
        "total_memory_mb": profile.total_memory_mb, "precision": precision, "compile": bool(compiled),
        "num_workers": profile.num_workers if num_workers is None else int(num_workers),
        "pin_memory": profile.pin_memory if pin_memory is None else bool(pin_memory),
    }
