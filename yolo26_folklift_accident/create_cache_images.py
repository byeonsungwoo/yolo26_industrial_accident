#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional

import cv2
import yaml


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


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
    Ultralytics YOLO 계열의 LetterBox와 동일한 로직(대표 구현).
    - new_shape: (h, w)
    - auto=False: 640x640 "정확히" 맞추기 (요청사항에 맞음)
    - padding color: (114,114,114)
    """
    shape = im.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scale_up:
        r = min(r, 1.0)

    # compute unpadded new size
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)
    dw = new_shape[1] - new_unpad[0]  # width padding
    dh = new_shape[0] - new_unpad[1]  # height padding

    if auto:
        # make pad a multiple of stride (not needed if you want exact 640x640)
        dw %= stride
        dh %= stride
    elif scale_fill:
        # stretch
        dw, dh = 0, 0
        new_unpad = (new_shape[1], new_shape[0])
        r = (new_shape[1] / shape[1], new_shape[0] / shape[0])

    dw /= 2
    dh /= 2

    # resize
    if (shape[1], shape[0]) != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    # padding
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    # 보장: 정확히 new_shape
    if im.shape[0] != new_shape[0] or im.shape[1] != new_shape[1]:
        # rounding 이슈로 1px 차이 나는 경우 강제 리사이즈
        im = cv2.resize(im, (new_shape[1], new_shape[0]), interpolation=cv2.INTER_LINEAR)

    return im


def resolve_base(data_yaml: Path, y: Dict) -> Path:
    """
    Ultralytics data.yaml의 'path:' 규칙 반영.
    - path가 없으면 data.yaml이 있는 디렉토리를 base로 사용
    """
    base = data_yaml.parent
    p = y.get("path", None)
    if p is None:
        return base
    p = Path(p)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def collect_images_from_spec(base: Path, spec: Union[str, List[str]]) -> List[Path]:
    """
    train/val spec 지원:
    - directory
    - glob(와일드카드 포함)
    - txt file list (각 줄에 이미지 경로)
    - list of above
    """
    if isinstance(spec, list):
        out: List[Path] = []
        for s in spec:
            out.extend(collect_images_from_spec(base, s))
        # 중복 제거(순서 유지)
        seen = set()
        uniq = []
        for p in out:
            sp = str(p)
            if sp not in seen:
                seen.add(sp)
                uniq.append(p)
        return uniq

    s = spec.strip()
    p = Path(s)
    if not p.is_absolute():
        p = (base / p).resolve()

    # glob pattern
    if any(ch in s for ch in ["*", "?", "["]):
        hits = [Path(x) for x in p.parent.glob(p.name)]
        hits = [h.resolve() for h in hits]
        out = []
        for h in hits:
            if h.is_dir():
                out.extend([x for x in h.rglob("*") if x.suffix.lower() in IMG_EXTS])
            elif h.is_file() and h.suffix.lower() in IMG_EXTS:
                out.append(h)
        return sorted(out)

    # directory
    if p.is_dir():
        return sorted([x for x in p.rglob("*") if x.suffix.lower() in IMG_EXTS])

    # txt list
    if p.is_file() and p.suffix.lower() == ".txt":
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            q = Path(line)
            if not q.is_absolute():
                q = (base / q).resolve()
            if q.is_file() and q.suffix.lower() in IMG_EXTS:
                out.append(q)
        return out

    # single file
    if p.is_file() and p.suffix.lower() in IMG_EXTS:
        return [p]

    raise FileNotFoundError(f"train/val 경로를 해석할 수 없습니다: {spec} -> {p}")


def common_root(paths: List[Path]) -> Path:
    """
    파일들이 모여있는 상위 공통 루트(상대경로 복원에 사용).
    """
    if not paths:
        return Path("/")
    parts = paths[0].parts
    for p in paths[1:]:
        nparts = p.parts
        k = 0
        for a, b in zip(parts, nparts):
            if a != b:
                break
            k += 1
        parts = parts[:k]
        if k == 0:
            return Path("/")
    return Path(*parts)


def build_cache(
    split_name: str,
    img_paths: List[Path],
    dst_split_dir: Path,
    imgsz: int,
    jpeg_quality: int,
    overwrite: bool,
) -> Tuple[int, int]:
    """
    img_paths를 letterbox(640) 적용해서 dst_split_dir에 동일 구조로 저장
    """
    dst_split_dir.mkdir(parents=True, exist_ok=True)

    root = common_root(img_paths)
    ok, fail = 0, 0

    for i, src in enumerate(img_paths, 1):
        rel = src.relative_to(root)
        dst = (dst_split_dir / rel).with_suffix(".jpg")  # 디코딩 성능 위해 jpg로 통일(권장)
        dst.parent.mkdir(parents=True, exist_ok=True)

        if dst.exists() and not overwrite:
            ok += 1
            continue

        im = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if im is None:
            print(f"[WARN] imread 실패: {src}")
            fail += 1
            continue

        im640 = letterbox_ultralytics(
            im,
            new_shape=(imgsz, imgsz),
            color=(114, 114, 114),
            auto=False,       # 정확히 640x640
            scale_fill=False,
            scale_up=True,
            stride=32,
        )

        # 저장 (jpg 고정)
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        if not cv2.imwrite(str(dst), im640, params):
            print(f"[WARN] imwrite 실패: {dst}")
            fail += 1
            continue

        ok += 1
        if i % 500 == 0:
            print(f"[{split_name}] {i}/{len(img_paths)} processed...")

    return ok, fail


def bench_imread(paths: List[Path], repeat: int = 2) -> Dict[str, float]:
    """
    전체 이미지 로딩 총 시간/평균(ms) 측정.
    repeat=2면 1pass(상대적으로 cold-ish) + 2pass(warm-ish) 둘 다 출력.
    """
    assert repeat >= 1
    n = len(paths)
    if n == 0:
        return {"count": 0, "total_s_pass1": 0.0, "avg_ms_pass1": 0.0}

    results = {"count": float(n)}

    for r in range(1, repeat + 1):
        t0 = time.perf_counter()
        bad = 0
        for p in paths:
            im = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if im is None:
                bad += 1
        t1 = time.perf_counter()
        total_s = t1 - t0
        avg_ms = (total_s * 1000.0) / n
        results[f"total_s_pass{r}"] = total_s
        results[f"avg_ms_pass{r}"] = avg_ms
        results[f"bad_pass{r}"] = float(bad)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="/workspace/forklift_dataset/data.yaml", help="data.yaml 경로")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO 입력 사이즈(정사각)")
    ap.add_argument("--jpeg_quality", type=int, default=90, help="캐시 jpg 저장 품질")
    ap.add_argument("--overwrite", action="store_true", help="이미 존재하는 캐시 파일 덮어쓰기")
    ap.add_argument("--bench_repeat", type=int, default=2, help="imread 벤치 반복 횟수(1=1pass, 2=pass1+pass2)")
    args = ap.parse_args()

    data_yaml = Path(args.data).resolve()
    assert data_yaml.exists(), f"data.yaml not found: {data_yaml}"

    y = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base = resolve_base(data_yaml, y)

    train_spec = y.get("train", None)
    val_spec = y.get("val", None)
    assert train_spec is not None and val_spec is not None, "data.yaml에 train/val 항목이 필요합니다."

    train_imgs = collect_images_from_spec(base, train_spec)
    val_imgs = collect_images_from_spec(base, val_spec)

    # 목적지: images/cache_images/train|val (요청사항)
    dataset_root_guess = data_yaml.parent  # /.../forklift_dataset
    images_dir = dataset_root_guess / "images"
    cache_root = images_dir / "cache_images"
    cache_train = cache_root / "train"
    cache_val = cache_root / "val"

    print(f"[INFO] data.yaml : {data_yaml}")
    print(f"[INFO] base     : {base}")
    print(f"[INFO] train images: {len(train_imgs)}")
    print(f"[INFO] val images  : {len(val_imgs)}")
    print(f"[INFO] cache root  : {cache_root}")

    # 1) 캐시 생성
    ok, fail = build_cache("train", train_imgs, cache_train, args.imgsz, args.jpeg_quality, args.overwrite)
    print(f"[CACHE][train] ok={ok} fail={fail} -> {cache_train}")
    ok, fail = build_cache("val", val_imgs, cache_val, args.imgsz, args.jpeg_quality, args.overwrite)
    print(f"[CACHE][val]   ok={ok} fail={fail} -> {cache_val}")

    # 2) 벤치(원본 vs 캐시)
    # 원본 경로 리스트
    orig_all = train_imgs + val_imgs

    # 캐시 경로 리스트(실제 생성된 jpg들 기준)
    cached_all = sorted([p for p in cache_root.rglob("*.jpg") if p.is_file()])

    print("\n[ BENCH ] cv2.imread total + avg(ms) (pass1/cold-ish, pass2/warm-ish)")
    b1 = bench_imread(orig_all, repeat=args.bench_repeat)
    print(f"[ORIG] count={int(b1['count'])} "
          + " ".join([f"pass{i}: total={b1[f'total_s_pass{i}']:.3f}s avg={b1[f'avg_ms_pass{i}']:.3f}ms bad={int(b1[f'bad_pass{i}'])}"
                     for i in range(1, args.bench_repeat + 1)]))

    b2 = bench_imread(cached_all, repeat=args.bench_repeat)
    print(f"[CACH] count={int(b2['count'])} "
          + " ".join([f"pass{i}: total={b2[f'total_s_pass{i}']:.3f}s avg={b2[f'avg_ms_pass{i}']:.3f}ms bad={int(b2[f'bad_pass{i}'])}"
                     for i in range(1, args.bench_repeat + 1)]))

    print("\n[DONE]")


if __name__ == "__main__":
    main()
