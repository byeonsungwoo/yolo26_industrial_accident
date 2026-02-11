from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import cv2
from tqdm import tqdm
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(source: str, limit: Optional[int] = None) -> List[Path]:
    s = Path(source)
    paths: List[Path] = []

    if s.exists() and s.is_file():
        if s.suffix.lower() in IMG_EXTS:
            paths = [s]
    elif s.exists() and s.is_dir():
        paths = [p for p in s.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    else:
        parent = Path(source).parent
        pattern = Path(source).name
        if parent.exists():
            paths = [p for p in parent.glob(pattern) if p.is_file() and p.suffix.lower() in IMG_EXTS]

    paths = sorted(paths)
    if limit is not None:
        paths = paths[:limit]
    return paths


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def save_annotated(
    model: YOLO,
    img_paths: List[Path],
    out_dir: Path,
    imgsz: int,
    conf: float,
    iou: float,
    hide_labels: bool,
    hide_conf: bool,
) -> None:
    ensure_dir(out_dir)

    for p in tqdm(img_paths, desc=f"Saving -> {out_dir}", unit="img"):
        # 예측
        results = model.predict(
            source=str(p),
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            batch=1,          # 엔진 max batch=1이면 고정
            verbose=False,
        )
        r = results[0]

        # 시각화된 이미지 (numpy array)
        # labels/conf 표시 여부는 Ultralytics 버전에 따라 인자가 다를 수 있어 try로 안전 처리
        try:
            vis = r.plot(labels=not hide_labels, conf=not hide_conf)
        except TypeError:
            vis = r.plot()

        # 저장 경로: 원본 파일명 유지
        out_path = out_dir / p.name

        # plot() 결과는 보통 BGR ndarray라 cv2.imwrite로 바로 저장 가능
        ok = cv2.imwrite(str(out_path), vis)
        if not ok:
            raise RuntimeError(f"[ERR] Failed to write: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", type=str, required=True, help="TensorRT engine path (*.engine)")
    ap.add_argument("--train", type=str, required=True, help="train images dir/file/glob")
    ap.add_argument("--val", type=str, required=True, help="val images dir/file/glob")
    ap.add_argument("--out_dir", type=str, default="./vis_out", help="output root dir")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=0, help="0이면 전체, 아니면 최대 N장만")
    ap.add_argument("--hide_labels", action="store_true", help="클래스 라벨 표시 안함")
    ap.add_argument("--hide_conf", action="store_true", help="conf 표시 안함")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    train_out = out_root / "train_pred"
    val_out = out_root / "val_pred"

    limit = None if args.limit == 0 else args.limit

    train_paths = collect_images(args.train, limit=limit)
    val_paths = collect_images(args.val, limit=limit)

    if len(train_paths) == 0:
        raise SystemExit(f"[ERR] No train images found: {args.train}")
    if len(val_paths) == 0:
        raise SystemExit(f"[ERR] No val images found: {args.val}")

    print(f"[INFO] train_images={len(train_paths)}  val_images={len(val_paths)}")
    print(f"[INFO] out_train={train_out}")
    print(f"[INFO] out_val  ={val_out}")

    model = YOLO(args.engine, task="detect")

    save_annotated(
        model=model,
        img_paths=train_paths,
        out_dir=train_out,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        hide_labels=args.hide_labels,
        hide_conf=args.hide_conf,
    )

    save_annotated(
        model=model,
        img_paths=val_paths,
        out_dir=val_out,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        hide_labels=args.hide_labels,
        hide_conf=args.hide_conf,
    )

    print("[DONE] Visualization saved.")


if __name__ == "__main__":
    main()
