#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional

import yaml

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--data_yaml", type=str, default="/workspace/forklift_dataset/data.yaml", help="YOLO data.yaml")
    p.add_argument("--action_index", type=str, default="/workspace/util_label/action_index.txt", help="label index file")

    # view filtering
    p.add_argument("--skip_view_prefix", type=str, default="view", help="filename startswith(view) => skip")
    p.add_argument("--include_view_as_bg", action="store_true", help="label==1(view)를 bg로 포함(권장X, 기본 drop)")

    # label scheme
    # auto: 자동 감지(추천)
    # 0123: 0=bg,1=view,2=r2,3=r3
    # 012 : 0=bg,1=r2,2=r3  (view 없음)
    p.add_argument("--scheme", type=str, default="auto", choices=["auto", "0123", "012"], help="raw label scheme")

    # optional: 이전에 만들어진 index.txt(학습용 y) 비교
    p.add_argument("--index_train", type=str, default="", help="(optional) features/train/index.txt")
    p.add_argument("--index_val", type=str, default="", help="(optional) features/val/index.txt")

    # print samples
    p.add_argument("--show_per_label", type=int, default=5, help="각 라벨별 샘플 파일명 출력 개수")

    return p.parse_args()


def _resolve_path(base_dir: Path, path_like: str) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (base_dir / p).resolve()


def _glob_images_in_dir(d: Path) -> List[Path]:
    if not d.exists():
        return []
    out: List[Path] = []
    for ext in IMG_EXTS:
        out.extend(sorted(d.rglob(f"*{ext}")))
    return out


def _load_images_from_source(base_dir: Path, src: Any) -> List[Path]:
    if src is None:
        return []
    if isinstance(src, list):
        imgs: List[Path] = []
        for s in src:
            imgs.extend(_load_images_from_source(base_dir, s))
        return imgs

    s = str(src).strip()
    if not s:
        return []

    p = _resolve_path(base_dir, s)

    # txt list
    if p.suffix.lower() == ".txt" and p.exists():
        imgs: List[Path] = []
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if ln:
                imgs.append(_resolve_path(base_dir, ln))
        return [x for x in imgs if x.exists()]

    # dir
    if p.exists() and p.is_dir():
        return _glob_images_in_dir(p)

    # single file
    if p.exists() and p.is_file() and p.suffix.lower() in IMG_EXTS:
        return [p]

    return []


def load_data_yaml(data_path: Path) -> Tuple[Dict[str, Any], Path]:
    data_path = data_path.expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")

    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    base_dir = data_path.parent
    if isinstance(data, dict) and data.get("path"):
        base_dir = _resolve_path(base_dir, str(data["path"]))
    return data, base_dir


def basename_key(x: str) -> str:
    return Path(str(x)).name


def parse_action_index_flexible(path: Path) -> Dict[str, int]:
    """
    다양한 포맷 지원:
    1) risk_2 <path>
    2) <path> 2
    3) <filename>\t2
    4) 2 <path>
    """
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"action_index not found: {path}")

    m: Dict[str, int] = {}
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 2:
            continue

        # find label int among tokens
        label: Optional[int] = None
        file_token: Optional[str] = None

        # case: risk_2
        for tok in parts:
            if tok.lower().startswith("risk"):
                # risk_2 or risk2
                digits = "".join([c for c in tok if c.isdigit()])
                if digits:
                    label = int(digits)
                    break

        # if no risk token, try integer token
        if label is None:
            for tok in parts:
                if tok.isdigit():
                    label = int(tok)
                    break

        # find file-like token
        for tok in parts:
            if any(tok.lower().endswith(ext) for ext in IMG_EXTS):
                file_token = tok
                break

        # fallback: maybe second token is filename
        if file_token is None:
            # choose token that contains "." as filename-ish
            for tok in parts[::-1]:
                if "." in tok:
                    file_token = tok
                    break

        if label is None or file_token is None:
            continue

        m[basename_key(file_token)] = int(label)

    return m


def detect_scheme_auto(label_set: set, view_prefix: str, label_map: Dict[str, int]) -> str:
    # 우선 3이 있으면 무조건 0123
    if 3 in label_set:
        return "0123"

    # 3이 없고 2까지만 있으면 애매함:
    # view prefix 파일이 라벨 1로 존재하면 0123 가능성이 높음(단 risk3가 빠졌을 수도)
    vp = view_prefix.lower()
    view_files = [k for k in label_map.keys() if k.lower().startswith(vp)]
    if view_files:
        # view 파일들 라벨이 대부분 1이면 0123로 판단
        labels = [label_map[k] for k in view_files if k in label_map]
        if labels and (sum(1 for x in labels if x == 1) / len(labels) >= 0.8):
            return "0123"

    # 라벨이 {0,1,2}면 보통 012로 간주
    return "012"


def map_raw_to_train_y(raw: int, scheme: str, include_view_as_bg: bool) -> Optional[int]:
    """
    학습용 y: 0=bg, 1=risk2, 2=risk3
    - scheme 0123: raw 0=bg,1=view,2=r2,3=r3
    - scheme 012 : raw 0=bg,1=r2,2=r3
    """
    if scheme == "0123":
        if raw == 0:
            return 0
        if raw == 1:
            return 0 if include_view_as_bg else None
        if raw == 2:
            return 1
        if raw == 3:
            return 2
        return None

    if scheme == "012":
        if raw == 0:
            return 0
        if raw == 1:
            return 1
        if raw == 2:
            return 2
        return None

    raise ValueError(f"unknown scheme: {scheme}")


def load_index_txt(path: Path) -> Dict[str, int]:
    """
    index.txt:  filename \t y
    """
    out: Dict[str, int] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 2:
            continue
        out[basename_key(parts[0])] = int(parts[1])
    return out


def summarize_split(
    split_name: str,
    img_paths: List[Path],
    label_map: Dict[str, int],
    scheme: str,
    include_view_as_bg: bool,
    skip_view_prefix: str,
    show_per_label: int,
) -> Dict[str, Any]:
    raw_cnt = {}
    y_cnt = {0: 0, 1: 0, 2: 0}
    dropped = 0
    no_label = 0
    skipped_viewname = 0

    samples_raw: Dict[int, List[str]] = {}
    samples_y: Dict[int, List[str]] = {0: [], 1: [], 2: []}

    vp = skip_view_prefix.lower()

    for p in img_paths:
        fn = p.name

        # view prefix filename skip(옵션)
        if fn.lower().startswith(vp):
            skipped_viewname += 1
            continue

        if fn not in label_map:
            no_label += 1
            continue

        raw = int(label_map[fn])
        raw_cnt[raw] = raw_cnt.get(raw, 0) + 1
        if len(samples_raw.get(raw, [])) < show_per_label:
            samples_raw.setdefault(raw, []).append(fn)

        y = map_raw_to_train_y(raw, scheme=scheme, include_view_as_bg=include_view_as_bg)
        if y is None:
            dropped += 1
            continue

        y_cnt[y] += 1
        if len(samples_y[y]) < show_per_label:
            samples_y[y].append(fn)

    return {
        "split": split_name,
        "num_images_total": len(img_paths),
        "skipped_viewname": skipped_viewname,
        "no_label": no_label,
        "dropped_by_label": dropped,
        "raw_counts": dict(sorted(raw_cnt.items(), key=lambda x: x[0])),
        "train_y_counts": y_cnt,
        "samples_raw": samples_raw,
        "samples_y": samples_y,
    }


def compare_with_index_txt(split_name: str, computed_y: Dict[str, int], index_y: Dict[str, int], show: int = 10) -> None:
    # index.txt에 있는데 computed에 없는 경우
    only_idx = [k for k in index_y.keys() if k not in computed_y]
    only_cmp = [k for k in computed_y.keys() if k not in index_y]
    mismatch = [k for k in index_y.keys() if k in computed_y and int(index_y[k]) != int(computed_y[k])]

    print(f"\n[COMPARE index.txt vs computed] split={split_name}")
    print(f"- only_in_index : {len(only_idx)}")
    print(f"- only_in_computed: {len(only_cmp)}")
    print(f"- mismatch      : {len(mismatch)}")

    if mismatch:
        print(f"  examples (up to {show}):")
        for k in mismatch[:show]:
            print(f"  {k}  index={index_y[k]}  computed={computed_y[k]}")
    if only_idx:
        print(f"  only_in_index examples (up to {show}): {only_idx[:show]}")
    if only_cmp:
        print(f"  only_in_computed examples (up to {show}): {only_cmp[:show]}")


def main():
    args = parse_args()

    data_yaml = Path(args.data_yaml)
    action_index = Path(args.action_index)

    data, base_dir = load_data_yaml(data_yaml)
    label_map = parse_action_index_flexible(action_index)
    if not label_map:
        raise RuntimeError("action_index에서 라벨을 한 줄도 못 읽었어. 포맷을 다시 확인해.")

    label_set = set(label_map.values())
    scheme = args.scheme
    if scheme == "auto":
        scheme = detect_scheme_auto(label_set, args.skip_view_prefix, label_map)

    print("\n[LABEL MAP SUMMARY]")
    print(f"- action_index : {action_index}")
    print(f"- num_labels   : {len(label_map)}")
    print(f"- unique_raw_labels: {sorted(list(label_set))}")
    print(f"- detected_scheme  : {scheme}")
    print(f"- include_view_as_bg: {bool(args.include_view_as_bg)}")
    print(f"- skip_view_prefix : {args.skip_view_prefix}")

    train_imgs = _load_images_from_source(base_dir, data.get("train"))
    val_imgs = _load_images_from_source(base_dir, data.get("val"))
    train_imgs = list(dict.fromkeys(train_imgs))
    val_imgs = list(dict.fromkeys(val_imgs))

    print("\n[DATA SPLITS]")
    print(f"- base_dir   : {base_dir}")
    print(f"- train_imgs : {len(train_imgs)}")
    print(f"- val_imgs   : {len(val_imgs)}")

    tr = summarize_split(
        "train", train_imgs, label_map, scheme,
        include_view_as_bg=bool(args.include_view_as_bg),
        skip_view_prefix=args.skip_view_prefix,
        show_per_label=int(args.show_per_label),
    )
    va = summarize_split(
        "val", val_imgs, label_map, scheme,
        include_view_as_bg=bool(args.include_view_as_bg),
        skip_view_prefix=args.skip_view_prefix,
        show_per_label=int(args.show_per_label),
    )

    def pretty_print(summary: Dict[str, Any]):
        print(f"\n[SPLIT SUMMARY] {summary['split']}")
        print(f"- total_images       : {summary['num_images_total']}")
        print(f"- skipped_viewname   : {summary['skipped_viewname']}")
        print(f"- no_label           : {summary['no_label']}")
        print(f"- dropped_by_label   : {summary['dropped_by_label']}")
        print(f"- raw_counts         : {summary['raw_counts']}")
        print(f"- train_y_counts(0=bg,1=r2,2=r3): {summary['train_y_counts']}")
        print(f"- samples_raw        : {summary['samples_raw']}")
        print(f"- samples_y          : {summary['samples_y']}")

        ycnt = summary["train_y_counts"]
        if ycnt[0] == 0:
            print("  [WARN] bg(0)가 이 split에 0개야. macro_f1이 의미 없게 나올 수 있음.")
        if ycnt[1] == 0 or ycnt[2] == 0:
            print("  [WARN] risk2(1) 또는 risk3(2)가 0개야. 분류 학습/평가가 붕괴함.")

    pretty_print(tr)
    pretty_print(va)

    # view prefix 파일들이 raw=1인지 확인(0123일 때 특히)
    vp = args.skip_view_prefix.lower()
    view_like = [k for k in label_map.keys() if k.lower().startswith(vp)]
    if view_like:
        cnts = {}
        for k in view_like:
            v = int(label_map[k])
            cnts[v] = cnts.get(v, 0) + 1
        print("\n[VIEW PREFIX FILES CHECK]")
        print(f"- num_view_prefix_files : {len(view_like)}")
        print(f"- raw_label_counts_in_view_prefix: {dict(sorted(cnts.items(), key=lambda x: x[0]))}")
        if scheme == "0123" and cnts and max(cnts, key=cnts.get) != 1:
            print("  [WARN] scheme=0123인데 view prefix 파일들의 raw label이 1이 아닌 게 많아. 라벨 파일 자체가 어긋났을 가능성 큼.")

    # optional compare with index.txt (이미 생성된 것)
    def build_computed_y_for_split(imgs: List[Path]) -> Dict[str, int]:
        out = {}
        vp2 = args.skip_view_prefix.lower()
        for p in imgs:
            fn = p.name
            if fn.lower().startswith(vp2):
                continue
            if fn not in label_map:
                continue
            raw = int(label_map[fn])
            y = map_raw_to_train_y(raw, scheme=scheme, include_view_as_bg=bool(args.include_view_as_bg))
            if y is None:
                continue
            out[fn] = int(y)
        return out

    if args.index_train:
        idx_tr = load_index_txt(Path(args.index_train))
        cmp_tr = build_computed_y_for_split(train_imgs)
        compare_with_index_txt("train", cmp_tr, idx_tr)

    if args.index_val:
        idx_va = load_index_txt(Path(args.index_val))
        cmp_va = build_computed_y_for_split(val_imgs)
        compare_with_index_txt("val", cmp_va, idx_va)


if __name__ == "__main__":
    main()
