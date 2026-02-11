#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# COCO 17-keypoint skeleton (Ultralytics pose 기본과 호환)
COCO_SKELETON = [
    (5, 7), (7, 9),        # left arm
    (6, 8), (8, 10),       # right arm
    (5, 6),                # shoulders
    (5, 11), (6, 12),      # torso
    (11, 12),              # hips
    (11, 13), (13, 15),    # left leg
    (12, 14), (14, 16),    # right leg
    (0, 1), (0, 2),        # face
    (1, 3), (2, 4),
    (0, 5), (0, 6),
]

PERSON_COLORS = [
    (0, 255, 255),   # yellow
    (255, 0, 255),   # magenta
]


def iter_images(root: Path, recursive: bool = True):
    if recursive:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p
    else:
        for p in root.glob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p


def draw_pose(
    img_bgr: np.ndarray,
    xy: np.ndarray,              # (K,2)
    kp_conf: np.ndarray | None,  # (K,)
    bbox_xyxy: np.ndarray | None,
    det_conf: float | None,
    color: tuple[int, int, int],
    kp_thr: float = 0.2,
    line_thickness: int = 2,
    point_radius: int = 3,
):
    h, w = img_bgr.shape[:2]

    # bbox
    if bbox_xyxy is not None:
        x1, y1, x2, y2 = bbox_xyxy.astype(int).tolist()
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, line_thickness)
        label = "person"
        if det_conf is not None:
            label += f" {det_conf:.2f}"
        cv2.putText(
            img_bgr, label, (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
        )

    # skeleton lines
    for a, b in COCO_SKELETON:
        xa, ya = xy[a]
        xb, yb = xy[b]

        if kp_conf is not None:
            if kp_conf[a] < kp_thr or kp_conf[b] < kp_thr:
                continue

        # 유효 좌표 범위 확인(0,0/음수 튐 방지)
        if not (0 <= xa < w and 0 <= ya < h and 0 <= xb < w and 0 <= yb < h):
            continue

        cv2.line(
            img_bgr,
            (int(xa), int(ya)),
            (int(xb), int(yb)),
            color,
            line_thickness,
            cv2.LINE_AA,
        )

    # keypoints
    for i, (x, y) in enumerate(xy):
        if kp_conf is not None and kp_conf[i] < kp_thr:
            continue
        if not (0 <= x < w and 0 <= y < h):
            continue
        cv2.circle(img_bgr, (int(x), int(y)), point_radius, color, -1, cv2.LINE_AA)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, default="/mnt/workspace/yolov26_site_risk/total_set/images", help="이미지 폴더 경로")
    p.add_argument("--output_dir", type=str, default="vis_out", help="결과 저장 폴더")
    p.add_argument("--engine", type=str, default="/mnt/workspace/yolov26_site_risk/weights/yolo26m-pose.engine", help="TensorRT engine 파일(.engine) 경로")
    p.add_argument("--imgsz", type=int, default=640, help="추론 입력 크기(엔진이 640 고정이면 640만)")
    p.add_argument("--conf", type=float, default=0.25, help="detection conf threshold")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold(ultralytics 후처리)")
    p.add_argument("--kp_thr", type=float, default=0.2, help="keypoint conf threshold")
    p.add_argument("--device", type=str, default="0", help="0 / cpu 등 (Jetson은 보통 0)")
    p.add_argument("--max_people", type=int, default=2, help="시각화할 사람 수")
    p.add_argument("--recursive", action="store_true", help="하위 폴더까지 재귀 탐색")
    p.add_argument("--save_ext", type=str, default=".jpg", help="저장 확장자(.jpg/.png)")
    return p.parse_args()


def main():
    args = parse_args()

    in_dir = Path(args.input_dir).expanduser().resolve()
    if not in_dir.exists():
        raise FileNotFoundError(f"input_dir not found: {in_dir}")

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    engine_path = Path(args.engine).expanduser().resolve()
    if not engine_path.exists():
        raise FileNotFoundError(f"engine not found: {engine_path}")

    # ✅ TensorRT engine을 Ultralytics로 바로 로드
    # (YOLO(str(engine_path)) 형태면 backend를 자동으로 TRT로 잡음)
    model = YOLO(str(engine_path))

    img_paths = list(iter_images(in_dir, recursive=args.recursive))
    if not img_paths:
        print(f"[WARN] no images found in: {in_dir}")
        return

    print(f"[INFO] images: {len(img_paths)}")
    print(f"[INFO] engine: {engine_path}")
    print(f"[INFO] device: {args.device}")
    print(f"[INFO] output_dir: {out_dir}")
    print(f"[INFO] imgsz: {args.imgsz} (⚠️ 엔진이 640 고정이면 640만 권장)")

    for ip in img_paths:
        img = cv2.imread(str(ip))
        if img is None:
            print(f"[SKIP] cannot read: {ip}")
            continue

        # Ultralytics가 전처리/후처리까지 다 해줌(엔진 output decode 포함)
        res = model.predict(
            source=str(ip),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )[0]

        out_path = out_dir / f"{ip.stem}_pose{args.save_ext}"

        # 결과 없으면 원본 저장
        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None or len(res.keypoints) == 0:
            cv2.imwrite(str(out_path), img)
            continue

        confs = res.boxes.conf.detach().cpu().numpy()
        order = np.argsort(-confs)
        keep = order[: args.max_people]

        kxy = res.keypoints.xy.detach().cpu().numpy()  # (N,K,2)
        try:
            kconf = res.keypoints.conf.detach().cpu().numpy()  # (N,K)
        except Exception:
            kconf = None

        bxyxy = res.boxes.xyxy.detach().cpu().numpy()  # (N,4)

        vis = img.copy()
        for j, idx in enumerate(keep):
            color = PERSON_COLORS[j % len(PERSON_COLORS)]
            draw_pose(
                vis,
                xy=kxy[idx],
                kp_conf=(kconf[idx] if kconf is not None else None),
                bbox_xyxy=bxyxy[idx],
                det_conf=float(confs[idx]),
                color=color,
                kp_thr=args.kp_thr,
            )

        cv2.imwrite(str(out_path), vis)

    print("[DONE]")


if __name__ == "__main__":
    main()
