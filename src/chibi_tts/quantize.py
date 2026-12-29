"""Optional int4 quantization of a checkpoint's float32 weights for compact export.

Each tensor is flattened, padded to a group of 32 values, scaled by its per-group absmax / 7 and stored as signed
4-bit integers packed two per byte plus float32 scales in ``model.int4.safetensors`` beside ``int4.json``. The
training and inference checkpoint itself stays float32 under ``model.safetensors``.
"""
import json
from pathlib import Path

import torch

GROUP_SIZE = 32
BITS = 4


def quantize_tensor(tensor, group_size=GROUP_SIZE):
    """``(packed uint8, scales float32, metadata)`` for one float tensor."""
    if group_size % 2:
        raise ValueError("int4 packing needs an even group size")
    flat = tensor.detach().float().contiguous().reshape(-1)
    count = flat.numel()
    padded = -(-count // group_size) * group_size
    if padded != count:
        flat = torch.cat((flat, flat.new_zeros(padded - count)))
    if padded == 0:
        return torch.zeros(0, dtype=torch.uint8), torch.zeros(0, dtype=torch.float32), {
            "shape": list(tensor.shape), "count": 0, "group_size": group_size}
    groups = flat.reshape(-1, group_size)
    scales = groups.abs().amax(dim=1).clamp_min(1e-12) / 7.0
    values = torch.clamp(torch.round(groups / scales[:, None]), -7, 7).to(torch.int8) + 8
    unsigned = values.to(torch.uint8)
    packed = (unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)).contiguous().reshape(-1)
    meta = {"shape": list(tensor.shape), "count": count, "group_size": group_size}
    return packed, scales.contiguous(), meta


def dequantize_tensor(packed, scales, meta):
    group_size = int(meta["group_size"])
    count = int(meta["count"])
    if count == 0:
        return torch.zeros(meta["shape"], dtype=torch.float32)
    unsigned = torch.empty((packed.numel() * 2,), dtype=torch.uint8)
    unsigned[0::2] = packed & 0x0F
    unsigned[1::2] = (packed >> 4) & 0x0F
    values = (unsigned.to(torch.int16) - 8).to(torch.float32).reshape(-1, group_size)
    flat = (values * scales[:, None]).reshape(-1)[:count]
    return flat.reshape(meta["shape"])


def quantize_state_dict(state_dict, group_size=GROUP_SIZE):
    """``(tensors, metadata)``: quantized float weights plus the metadata needed to decode them."""
    tensors, meta = {}, {}
    for name, tensor in state_dict.items():
        if not torch.is_floating_point(tensor) or tensor.numel() < group_size:
            continue
        packed, scales, info = quantize_tensor(tensor, group_size)
        tensors[name + ".q"] = packed.contiguous()
        tensors[name + ".scale"] = scales.contiguous()
        meta[name] = info
    return tensors, {"group_size": group_size, "bits": BITS, "tensors": meta}


def dequantize_state_dict(tensors, metadata):
    out = {}
    for name, info in metadata["tensors"].items():
        out[name] = dequantize_tensor(tensors[name + ".q"], tensors[name + ".scale"], info)
    return out


def save_int4(folder, state_dict, group_size=GROUP_SIZE):
    """Write ``model.int4.safetensors`` and ``int4.json`` into checkpoint ``folder``; returns the file path."""
    from safetensors.torch import save_file
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensors, metadata = quantize_state_dict(state_dict, group_size)
    path = folder / "model.int4.safetensors"
    save_file(tensors, str(path))
    (folder / "int4.json").write_text(json.dumps(metadata, indent=1) + "\n", encoding="utf-8")
    return path


def load_int4(folder):
    """``(state dict of dequantized tensors, metadata)`` from ``model.int4.safetensors`` in ``folder``."""
    from safetensors.torch import load_file
    folder = Path(folder)
    metadata = json.loads((folder / "int4.json").read_text(encoding="utf-8"))
    tensors = load_file(str(folder / "model.int4.safetensors"))
    return dequantize_state_dict(tensors, metadata), metadata
