# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default="weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)   # TRT 8.5 계열 안전 opset
    args = ap.parse_args()

    pt = Path(args.pt).resolve()
    if not pt.exists():
        raise FileNotFoundError(f"best.pt not found: {pt}")

    from ultralytics import YOLO
    model = YOLO(str(pt))

    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=False,
        simplify=False,   # ★ 여기 중요: 슬리밍/단순화 OFF
    )

    print(f"[OK] ONNX saved: {onnx_path}")

if __name__ == "__main__":
    main()
