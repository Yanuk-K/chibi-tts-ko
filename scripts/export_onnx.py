#!/usr/bin/env python3
"""Export a chibi-tts-ko checkpoint folder or training state (.pt) to ONNX Runtime.

    python scripts/export_onnx.py --checkpoint runs/chibi-tts-ko --output build/ko-onnx --verify
    python scripts/export_onnx.py --checkpoint runs/x/last.pt --output build/ko-onnx --quantize-int8 --verify
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from chibi_tts.export_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
