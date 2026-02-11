# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", type=str, default="/mnt/workspace/yolov26_site_risk/weights/yolo26m-pose.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)       # TRT 8.5 계열 안전
    ap.add_argument("--dynamic", action="store_true")      # 필요할 때만
    ap.add_argument("--out", type=str, default="/mnt/workspace/yolov26_site_risk/weights/yolov26m-pose.onnx")
    args = ap.parse_args()

    pt = Path(args.pt).resolve()
    if not pt.exists():
        raise FileNotFoundError(f"pt not found: {pt}")

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(str(pt))

    # Ultralytics export 결과는 보통 runs/... 경로로 떨어질 수 있어서
    # 반환된 경로를 받아서 원하는 out으로 복사/이동해줌.
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=False,   # ★ 중요: 단순화 OFF
    )

    exported_path = Path(str(exported)).resolve()
    if not exported_path.exists():
        raise RuntimeError(f"exported onnx not found: {exported_path}")

    # 원하는 위치로 복사(덮어쓰기)
    out.write_bytes(exported_path.read_bytes())
    print(f"[OK] ONNX saved: {out}")
    print(f"     (from: {exported_path})")


if __name__ == "__main__":
    main()
