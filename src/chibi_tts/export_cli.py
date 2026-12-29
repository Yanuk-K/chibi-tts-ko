"""CLI for exporting a chibi-tts-ko checkpoint folder or training state to ONNX Runtime.

    chibi-tts-ko export-onnx --checkpoint runs/ko --output build/ko-onnx --verify
    chibi-tts-ko export-onnx --checkpoint runs/x/last.pt --output build/ko-onnx --quantize-int8 --int4
"""
from __future__ import annotations

import argparse
from pathlib import Path


def load_checkpoint(path):
    """Load a checkpoint folder (``infer.load``) or a torch training state ``.pt``."""
    import torch
    from chibi_tts import config as checkpoint_config
    from chibi_tts.config import Config
    from chibi_tts.infer import load
    from chibi_tts.model import ChibiTTS

    path = Path(path)
    if path.is_dir():
        return load(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not a checkpoint folder or .pt file")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"{path} does not contain a model state")
    card = {}
    if "config" in state and isinstance(state["config"], dict):
        config = Config.from_dict(state["config"])
        weights = state.get("system", state.get("state_dict", state))
        if not isinstance(weights, dict):
            raise ValueError(f"{path} has no model weights")
        model = ChibiTTS(config)
        model.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()
                               if isinstance(key, str) and (key.startswith("model.") or key in model.state_dict())})
        if "step" in state:
            model.step = state["step"]
        for key in ("format", "step", "input"):
            if key in state:
                card[key] = state[key]
        if isinstance(state.get("identity"), dict):
            card.update(state["identity"])
        model.card = card
        return model.eval()
    config_path = path.with_name("config.json")
    if config_path.is_file():
        config, card = checkpoint_config.read(path.parent)
        weights = state.get("state_dict", state)
        if not isinstance(weights, dict):
            raise ValueError(f"{path} has no model weights")
        model = ChibiTTS(config)
        model.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()
                               if isinstance(key, str) and (key.startswith("model.") or key in model.state_dict())})
        model.card = card
        return model.eval()
    raise ValueError(f"{path} is not a training state: expected config/system keys or a sibling config.json")


def main(argv=None):
    import json
    parser = argparse.ArgumentParser(prog="chibi-tts-ko export-onnx",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint folder or training state .pt")
    parser.add_argument("--output", type=Path, required=True, help="directory for the ONNX export and manifest")
    parser.add_argument("--quantize-int8", action="store_true", help="also write dynamic int8 quantized ONNX graphs")
    parser.add_argument("--verify", action="store_true", help="verify numerical parity against the PyTorch model")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (default 17, supported by ONNX Runtime 1.22)")
    parser.add_argument("--int4", action="store_true", help="also write symmetric per-channel int4 weights")
    args = parser.parse_args(argv)

    from chibi_tts.export import EXPORT_FORMAT, export_int4_weights, export_onnx, verify_onnx_parity

    model = load_checkpoint(args.checkpoint)
    config = model.config
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = export_onnx(model, config, args.output, opset=args.opset, quantize_int8=args.quantize_int8)
    print(f"exported {len(manifest['files'])} files to {args.output} (format {EXPORT_FORMAT}, opset {manifest['opset']})")
    for name, info in sorted(manifest["files"].items()):
        print(f"  {name}: {info['bytes']} bytes sha256={info['sha256'][:16]}...")
    print(f"  sample_rate={manifest['sample_rate']} hop_length={manifest['hop_length']} "
          f"vocab_size={manifest['vocab_size']} n_voices={manifest['n_voices']}")

    if args.int4:
        metadata = export_int4_weights(model, args.output)
        print(f"int4: {metadata['binary_bytes']} bytes ({metadata['compression_ratio']:.2f}x smaller than fp32), "
              f"roundtrip SNR {metadata['roundtrip']['snr_db']:.2f} dB")

    status = 0
    if args.verify:
        metrics = verify_onnx_parity(model, config, args.output, quantized=False)
        print(json.dumps({"parity": metrics}, indent=2, sort_keys=True))
        passed = (metrics["finite"] and metrics["durations_match"] and metrics["corr"] > 0.999
                  and metrics["max_abs_diff"] < 1e-2)
        print(f"parity {'ok' if passed else 'FAILED'}: max_abs_diff={metrics['max_abs_diff']:.3e} "
              f"corr={metrics['corr']:.9f} cpu_rtf={metrics['rtf']:.4f}")
        if not passed:
            status = 1
        if args.quantize_int8:
            int8_metrics = verify_onnx_parity(model, config, args.output, quantized=True, benchmark_runs=1)
            int8_ok = bool(int8_metrics["finite"] and int8_metrics["durations_match"])
            print(f"int8 {'ok' if int8_ok else 'FAILED'}: rtf={int8_metrics['rtf']:.4f} "
                  f"f0_max_abs_diff={int8_metrics['f0_max_abs_diff']:.3e}")
            if not int8_ok:
                status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
