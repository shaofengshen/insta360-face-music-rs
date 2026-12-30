#!/usr/bin/env python3
"""One-time exporter from existing Ultralytics .pt weights to native ONNX.

The Rust app never imports PyTorch. Export is only needed when migrating an
existing model directory; afterwards every frame runs through ONNX Runtime.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, help="Existing Ultralytics .pt weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = args.weights.expanduser().resolve()
    if not source.is_file():
        parser.error(f"找不到权重文件：{source}")
    target = source.with_suffix(".onnx")
    if target.exists() and not args.force:
        print(target)
        return 0

    try:
        from ultralytics import YOLO
    except ImportError as error:
        parser.error(f"导出需要 Python ultralytics：{error}")

    model = YOLO(str(source), task="detect")
    kwargs: dict[str, object] = {
        "format": "onnx",
        "imgsz": args.imgsz,
        "dynamic": False,
        "simplify": False,
        "nms": False,
    }
    if args.opset is not None:
        kwargs["opset"] = args.opset
    exported = Path(model.export(**kwargs)).resolve()
    if exported != target and exported.is_file():
        exported.replace(target)
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
