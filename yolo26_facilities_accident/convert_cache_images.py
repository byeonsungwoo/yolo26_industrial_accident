#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Iterable, Set, Tuple

import cv2


IMG_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def iter_images(root: Path, recursive: bool = True) -> Iterable[Path]:
    if recursive:
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p
    else:
        for p in root.glob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                yield p


def letterbox_ultralytics(
    im,
    new_shape=(640, 640),
    color=(114, 114, 114),
    auto=False,
    scale_fill=False,
    scale_up=True,
    stride=32,
):
    """
    Ultralytics YOLO 계열 LetterBox와 동일한 대표 구현.
    - auto=False: 정확히 new_shape(예: 640x640)에 맞춤
    - padding color: (114,114,114)
    """
    shape = im.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scale_up:
        r = min(r, 1.0)

    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    if auto:
        dw %= stride
        dh %= stride
    elif scale_fill:
        dw, dh = 0, 0
        new_unpad = (new_shape[1], new_shape[0])
        r = (new_shape[1] / shape[1], new_shape[0] / shape[0])

    dw /= 2
    dh /= 2

    if (shape[1], shape[0]) != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    # rounding 이슈로 1px 차이 나는 경우 보정
    if im.shape[0] != new_shape[0] or im.shape[1] != new_shape[1]:
        im = cv2.resize(im, (new_shape[1], new_shape[0]), interpolation=cv2.INTER_LINEAR)

    return im


def atomic_imwrite_jpg(dst: Path, img_bgr, jpeg_quality: int) -> bool:
    """
    tmp 파일도 마지막 확장자가 .jpg가 되게 만들어서 OpenCV writer가 잡히도록 함.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)

    # ❌ dst.jpg.tmp  (마지막 확장자 .tmp → writer 없음)
    # ✅ dst.tmp.jpg  (마지막 확장자 .jpg → writer 있음)
    tmp = dst.parent / f"{dst.stem}.tmp{dst.suffix}"  # e.g. abc.tmp.jpg

    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    ok = cv2.imwrite(str(tmp), img_bgr, params)
    if not ok:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return False

    os.replace(str(tmp), str(dst))
    return True

def process_one(
    src: Path,
    in_dir: Path,
    out_dir: Path,
    imgsz: int,
    jpeg_quality: int,
    overwrite: bool,
) -> Tuple[bool, str]:
    rel = src.relative_to(in_dir)
    dst = (out_dir / rel).with_suffix(".jpg")  # 캐시는 jpg로 통일(읽기/디코딩 성능 목적)

    if dst.exists() and not overwrite:
        return True, "skip"

    im = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if im is None:
        return False, "imread_fail"

    im_resized = letterbox_ultralytics(
        im,
        new_shape=(imgsz, imgsz),
        color=(114, 114, 114),
        auto=False,       # 요청: 정확히 imgsz x imgsz
        scale_fill=False,
        scale_up=True,
        stride=32,
    )

    ok = atomic_imwrite_jpg(dst, im_resized, jpeg_quality=jpeg_quality)
    if not ok:
        return False, "imwrite_fail"

    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input_dir",
        type=str,
        default="/mnt/workspace/yolov26_site_risk/total_set/images",
        help="원본 이미지 폴더",
    )
    ap.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/workspace/yolov26_site_risk/total_set/cache_images",
        help="캐시 저장 폴더",
    )
    ap.add_argument("--imgsz", type=int, default=640, help="출력 정사각 사이즈")
    ap.add_argument("--jpeg_quality", type=int, default=90, help="jpg 저장 품질(1~100)")
    ap.add_argument("--overwrite", action="store_true", help="기존 캐시 덮어쓰기")
    ap.add_argument("--no_recursive", action="store_true", help="하위 폴더 탐색 안함")
    ap.add_argument("--log_every", type=int, default=500, help="진행 로그 주기")
    args = ap.parse_args()

    in_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.output_dir).resolve()

    if not in_dir.exists():
        raise FileNotFoundError(f"input_dir not found: {in_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    recursive = not args.no_recursive
    img_paths = list(iter_images(in_dir, recursive=recursive))
    if not img_paths:
        print(f"[WARN] no images found in: {in_dir}")
        return

    print(f"[INFO] input_dir : {in_dir}")
    print(f"[INFO] output_dir: {out_dir}")
    print(f"[INFO] images    : {len(img_paths)}")
    print(f"[INFO] imgsz     : {args.imgsz}")
    print(f"[INFO] recursive : {recursive}")
    print(f"[INFO] overwrite : {args.overwrite}")

    t0 = time.perf_counter()
    ok_cnt = 0
    skip_cnt = 0
    fail_cnt = 0

    for i, src in enumerate(img_paths, 1):
        ok, status = process_one(
            src=src,
            in_dir=in_dir,
            out_dir=out_dir,
            imgsz=args.imgsz,
            jpeg_quality=args.jpeg_quality,
            overwrite=args.overwrite,
        )

        if ok and status == "ok":
            ok_cnt += 1
        elif ok and status == "skip":
            skip_cnt += 1
        else:
            fail_cnt += 1
            print(f"[FAIL] {status}: {src}")

        if args.log_every > 0 and (i % args.log_every == 0):
            elapsed = time.perf_counter() - t0
            print(f"[PROGRESS] {i}/{len(img_paths)} ok={ok_cnt} skip={skip_cnt} fail={fail_cnt} ({elapsed:.1f}s)")

    t1 = time.perf_counter()
    print(f"[DONE] total={len(img_paths)} ok={ok_cnt} skip={skip_cnt} fail={fail_cnt} time={t1 - t0:.2f}s")


if __name__ == "__main__":
    main()
