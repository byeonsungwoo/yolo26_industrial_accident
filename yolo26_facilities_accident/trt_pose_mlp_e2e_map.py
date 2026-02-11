#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
import time
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn

import cv2
from ultralytics import YOLO

# optional (installed per your pip list)
try:
    from turbojpeg import TurboJPEG, TJPF_BGR  # type: ignore
except Exception:
    TurboJPEG = None
    TJPF_BGR = None

try:
    from PIL import Image
except Exception:
    Image = None


# -------------------------
# Pose keypoint indices
# -------------------------
KPT = {
    "nose": 0,
    "l_eye": 1,
    "r_eye": 2,
    "l_ear": 3,
    "r_ear": 4,
    "l_shoulder": 5,
    "r_shoulder": 6,
    "l_elbow": 7,
    "r_elbow": 8,
    "l_wrist": 9,
    "r_wrist": 10,
    "l_hip": 11,
    "r_hip": 12,
    "l_knee": 13,
    "r_knee": 14,
    "l_ankle": 15,
    "r_ankle": 16,
}

# 사용할 6개 joint 순서(고정)
JOINT_ORDER = ["l_wrist", "r_wrist", "l_elbow", "r_elbow", "l_ankle", "r_ankle"]


# -------------------------
# Data model
# -------------------------
@dataclass
class Sample:
    image_path: Path
    json_path: Path
    label_index: int
    label_name: str
    rel_image: str


# -------------------------
# MLP
# -------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(h1, h2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(h2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# -------------------------
# Metrics
# -------------------------
def confusion_and_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    eps = 1e-12
    f1s = []
    precs = []
    recs = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp + eps)
        rec = tp / (tp + fn + eps)
        f1 = 2 * prec * rec / (prec + rec + eps)
        f1s.append(float(f1))
        precs.append(float(prec))
        recs.append(float(rec))

    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return cm, acc, macro_f1, np.array(f1s), np.array(precs), np.array(recs)


def average_precision_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0:
        return float("nan")

    order = np.argsort(-y_score)
    y_true_sorted = y_true[order].astype(np.int64)

    tp = np.cumsum(y_true_sorted == 1)
    fp = np.cumsum(y_true_sorted == 0)

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(y_true.sum(), 1)

    ap = 0.0
    prev_recall = 0.0
    for p, r in zip(precision, recall):
        if r > prev_recall:
            ap += float(p) * float(r - prev_recall)
            prev_recall = float(r)
    return ap


def mean_average_precision_multiclass(y_true: np.ndarray, prob: np.ndarray, num_classes: int) -> Tuple[float, np.ndarray]:
    aps = np.full((num_classes,), np.nan, dtype=np.float32)
    for c in range(num_classes):
        yt = (y_true == c).astype(np.int64)
        ys = prob[:, c].astype(np.float32)
        aps[c] = average_precision_binary(yt, ys)

    valid = ~np.isnan(aps)
    mAP = float(np.mean(aps[valid])) if valid.any() else 0.0
    return mAP, aps


# -------------------------
# Upper blade geometry
# -------------------------
def read_upper_line(json_path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int]]]:
    """
    json에서 upper 선분 A,B를 읽고 (가능하면) 원본 이미지 W,H도 같이 뽑아냄.
    반환:
      A, B: float32 (2,)
      orig_wh: (w,h) or None
    """
    d = json.loads(json_path.read_text(encoding="utf-8"))

    upper = None
    for k in ["upper", "upper_blade", "upperblade", "upperBlade"]:
        if k in d:
            upper = d[k]
            break
    if upper is None:
        raise KeyError(f"'upper' not found in {json_path}")

    if not (isinstance(upper, list) and len(upper) == 2 and len(upper[0]) == 2 and len(upper[1]) == 2):
        raise ValueError(f"invalid upper format in {json_path}")

    A = np.array([float(upper[0][0]), float(upper[0][1])], dtype=np.float32)
    B = np.array([float(upper[1][0]), float(upper[1][1])], dtype=np.float32)

    if np.linalg.norm(B - A) < 1e-6:
        raise ValueError(f"degenerate upper line in {json_path}")

    # try to find original width/height in json (robust)
    orig_wh = None
    candidates = [
        ("image_width", "image_height"),
        ("img_w", "img_h"),
        ("width", "height"),
        ("w", "h"),
        ("imageW", "imageH"),
        ("imageWidth", "imageHeight"),
    ]
    for kw, kh in candidates:
        if kw in d and kh in d:
            try:
                ow = int(d[kw]); oh = int(d[kh])
                if ow > 0 and oh > 0:
                    orig_wh = (ow, oh)
                    break
            except Exception:
                pass

    # nested meta patterns
    if orig_wh is None:
        for mk in ["image", "meta", "metadata"]:
            if mk in d and isinstance(d[mk], dict):
                md = d[mk]
                for kw, kh in candidates:
                    if kw in md and kh in md:
                        try:
                            ow = int(md[kw]); oh = int(md[kh])
                            if ow > 0 and oh > 0:
                                orig_wh = (ow, oh)
                                break
                        except Exception:
                            pass
                if orig_wh is not None:
                    break

    # array patterns: image_size: [w,h] or [h,w]
    if orig_wh is None:
        for kk in ["image_size", "img_size", "size", "shape"]:
            if kk in d and isinstance(d[kk], (list, tuple)) and len(d[kk]) >= 2:
                a0, a1 = d[kk][0], d[kk][1]
                try:
                    v0 = int(a0); v1 = int(a1)
                    if v0 > 0 and v1 > 0:
                        # guess: if v0 > v1 maybe (w,h) else could be (h,w); we can't be sure
                        # prefer treating as (w,h) if looks plausible
                        orig_wh = (v0, v1)
                        break
                except Exception:
                    pass

    return A, B, orig_wh


def canonicalize_upper(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = (B - A).astype(np.float32)
    if abs(v[0]) >= abs(v[1]):
        if v[0] < 0:
            A, B = B, A
    else:
        if v[1] < 0:
            A, B = B, A
    return A, B


def letterbox_params_ultralytics(orig_wh: Tuple[int, int], new_shape: Tuple[int, int]) -> Tuple[float, float, float]:
    """
    cache_images 만들 때 쓴 letterbox_ultralytics(auto=False)와 동일한 pad 계산.
    반환: r, dw, dh  (dw,dh는 '좌/상' 패딩 픽셀 오프셋; 즉 point' = point*r + (dw,dh))
    """
    ow, oh = orig_wh
    nh, nw = new_shape  # (h,w)

    r = min(nh / float(oh), nw / float(ow))
    # scale_up=True 가정 (원본이 더 크든 작든 그대로 r 사용)
    new_unpad_w = int(round(ow * r))
    new_unpad_h = int(round(oh * r))

    dw = nw - new_unpad_w
    dh = nh - new_unpad_h
    dw /= 2.0
    dh /= 2.0

    left = int(round(dw - 0.1))
    top = int(round(dh - 0.1))

    return float(r), float(left), float(top)


def transform_point_letterbox(xy: np.ndarray, r: float, left: float, top: float) -> np.ndarray:
    out = xy.astype(np.float32) * float(r)
    out[0] += float(left)
    out[1] += float(top)
    return out


def closest_point_on_segment(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, float]:
    AB = (B - A).astype(np.float32)
    AP = (P - A).astype(np.float32)
    denom = float(np.dot(AB, AB)) + 1e-12
    t = float(np.dot(AP, AB) / denom)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    Q = A + t * AB
    return Q, t


def per_person_features_minvec(
    kxy: np.ndarray,                 # (17,2) in cache coord
    kconf: Optional[np.ndarray],     # (17,) or None
    A: np.ndarray,                   # upper in cache coord
    B: np.ndarray,
    kp_thr: float,
) -> Tuple[np.ndarray, float]:
    """
    1인 feature = 6 joints × [t, dx_norm, dy_norm, dist_norm, conf] = 30 dims
    정규화 스케일 S = 전완 길이 평균(있으면) / 없으면 blade 길이
    반환:
      feat30: (30,)
      proximity: blade까지 가장 가까운 관절의 dist_norm (sorting용)
    """
    def get_joint(name: str):
        idx = KPT[name]
        P = kxy[idx].astype(np.float32)
        c = float(kconf[idx]) if kconf is not None else 1.0
        return P, c

    LW, cLW = get_joint("l_wrist");  LE, cLE = get_joint("l_elbow")
    RW, cRW = get_joint("r_wrist");  RE, cRE = get_joint("r_elbow")

    fore_lengths = []
    if cLW >= kp_thr and cLE >= kp_thr:
        fore_lengths.append(float(np.linalg.norm(LW - LE)))
    if cRW >= kp_thr and cRE >= kp_thr:
        fore_lengths.append(float(np.linalg.norm(RW - RE)))

    blade_len = float(np.linalg.norm(B - A))
    if len(fore_lengths) > 0:
        S = float(np.mean(fore_lengths))
    else:
        S = max(blade_len, 1.0)
    if S < 1e-6:
        S = max(blade_len, 1.0)

    feat: List[float] = []
    dist_candidates: List[float] = []

    for name in JOINT_ORDER:
        idx = KPT[name]
        P = kxy[idx].astype(np.float32)
        c = float(kconf[idx]) if kconf is not None else 1.0

        if c < kp_thr:
            feat.extend([0.0, 0.0, 0.0, 0.0, c])
            continue

        Q, t = closest_point_on_segment(P, A, B)
        d = (P - Q).astype(np.float32)

        dx_norm = float(d[0] / (S + 1e-12))
        dy_norm = float(d[1] / (S + 1e-12))
        dist_norm = float(np.linalg.norm(d) / (S + 1e-12))

        feat.extend([t, dx_norm, dy_norm, dist_norm, c])
        dist_candidates.append(dist_norm)

    proximity = min(dist_candidates) if len(dist_candidates) else 1e9
    return np.array(feat, dtype=np.float32), float(proximity)


# -------------------------
# Speed helpers
# -------------------------
def now_ms() -> float:
    return time.perf_counter() * 1000.0


def stats_ms(xs: List[float]) -> Tuple[float, float, float]:
    if not xs:
        return 0.0, 0.0, 0.0
    arr = np.array(xs, dtype=np.float32)
    mean = float(arr.mean())
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    return mean, p50, p95


def init_turbojpeg() -> Optional[object]:
    if TurboJPEG is None:
        return None
    try:
        return TurboJPEG()
    except Exception:
        return None


def fast_imread_bgr(path: Path, tj: Optional[object]) -> Optional[np.ndarray]:
    """
    - jpg/jpeg: TurboJPEG (BGR)
    - else: cv2.imread
    """
    suf = path.suffix.lower()
    if tj is not None and suf in [".jpg", ".jpeg"]:
        try:
            buf = path.read_bytes()
            im = tj.decode(buf, pixel_format=TJPF_BGR)
            if im is None:
                return None
            if im.ndim == 3 and im.shape[2] == 3:
                return im
            return None
        except Exception:
            return None
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return im


def try_get_orig_wh_from_original_image(root: Path, rel_cache_image: str, orig_images_subdir: str) -> Optional[Tuple[int, int]]:
    """
    json에 orig W/H가 없을 때:
    - cache_images/... -> images/... 로 바꿔서 원본 이미지 존재하면 헤더만 읽어 W/H 획득
    """
    rel = Path(rel_cache_image)
    parts = rel.parts
    if len(parts) >= 2 and parts[0] == "cache_images":
        rel_orig = Path(orig_images_subdir) / Path(*parts[1:])
    else:
        # 혹시 cache_images가 아니면 그대로 시도
        rel_orig = Path(orig_images_subdir) / rel

    p = (root / rel_orig).resolve()
    if not p.exists():
        return None

    # header-only read with PIL if possible
    if Image is not None:
        try:
            with Image.open(str(p)) as im:
                w, h = im.size
                if w > 0 and h > 0:
                    return (int(w), int(h))
        except Exception:
            pass

    # fallback to cv2 (decode)
    try:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            return None
        h, w = im.shape[:2]
        return (int(w), int(h))
    except Exception:
        return None


# -------------------------
# numpy 2.x ckpt compatibility patch
# -------------------------
def patch_numpy_pickle_compat():
    """
    torch.load가 numpy 2.x에서 저장된 객체를 로드할 때
    numpy 1.23 환경에서 'numpy._core' 모듈을 찾지 못해 터지는 케이스 우회.
    """
    import numpy as _np  # noqa
    if "numpy._core" in sys.modules:
        return
    try:
        import numpy.core as core
        sys.modules["numpy._core"] = core

        # submodules mapping
        subs = [
            "multiarray",
            "numeric",
            "_multiarray_umath",
            "umath",
            "fromnumeric",
            "_dtype",
            "overrides",
            "shape_base",
        ]
        for sub in subs:
            try:
                m = importlib.import_module(f"numpy.core.{sub}")
                sys.modules[f"numpy._core.{sub}"] = m
            except Exception:
                pass
    except Exception:
        # 못해도 그냥 진행 (다른 원인이면 어차피 load가 실패)
        pass


def load_mlp(ckpt_path: Path, device: torch.device) -> Tuple[MLP, Dict[int, int], int]:
    """
    ckpt에서 (state_dict, in_dim, hidden1, hidden2, num_classes, orig_to_new) 로드.
    """
    patch_numpy_pickle_compat()
    ck = torch.load(str(ckpt_path), map_location="cpu")

    if "state_dict" not in ck:
        raise KeyError("ckpt must contain 'state_dict'")

    in_dim = int(ck.get("in_dim", 0))
    h1 = int(ck.get("hidden1", 128))
    h2 = int(ck.get("hidden2", 64))
    num_classes = int(ck.get("num_classes", 0))

    if in_dim <= 0 or num_classes <= 0:
        raise ValueError(f"invalid ckpt meta: in_dim={in_dim}, num_classes={num_classes}")

    orig_to_new = ck.get("orig_to_new", None)
    if orig_to_new is None or not isinstance(orig_to_new, dict):
        raise ValueError("ckpt must contain 'orig_to_new' dict (label remap)")

    # keys/values must be int
    o2n = {}
    for k, v in orig_to_new.items():
        o2n[int(k)] = int(v)

    mlp = MLP(in_dim=in_dim, h1=h1, h2=h2, num_classes=num_classes).to(device)
    mlp.load_state_dict(ck["state_dict"], strict=True)
    mlp.eval()
    return mlp, o2n, num_classes


# -------------------------
# index.json loader (ONLY)
# -------------------------
def load_index(index_path: Path) -> Tuple[Path, List[Sample]]:
    d = json.loads(index_path.read_text(encoding="utf-8"))
    root = Path(d["root"]).expanduser().resolve()

    samples: List[Sample] = []
    for s in d["samples"]:
        img_rel = str(s["image"])
        js_rel = str(s["json"])

        img_path = (root / img_rel).resolve()
        js_path = (root / js_rel).resolve()

        samples.append(
            Sample(
                image_path=img_path,
                json_path=js_path,
                label_index=int(s["label_index"]),
                label_name=str(s.get("label_name", "")),
                rel_image=img_rel,
            )
        )
    return root, samples


# -------------------------
# Args
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--index_json", type=str, default="/mnt/workspace/yolov26_site_risk/total_set/index.json", help="index.json 경로 (root + samples)")
    p.add_argument("--engine", type=str, default="/mnt/workspace/yolov26_site_risk/weights/yolo26m-pose.engine", help="TensorRT engine (.engine) path")
    p.add_argument("--device", type=str, default="0", help="CUDA device id, e.g. 0")
    p.add_argument("--imgsz", type=int, default=640, help="engine가 static이면 반드시 동일")
    p.add_argument("--conf", type=float, default=0.25, help="pose det conf")
    p.add_argument("--kp_thr", type=float, default=0.2, help="kpt conf threshold for features")
    p.add_argument("--max_people", type=int, default=2, help="top-K people by blade proximity")

    # canonicalize_upper: default True, allow turning off with flag
    p.add_argument("--no_canonicalize_upper", action="store_true", help="upper canonicalize 끄기")
    p.add_argument("--orig_images_subdir", type=str, default="images",
                   help="json에 orig W/H가 없을 때, 원본 이미지 W/H 추정용 서브디렉토리 (default: images)")

    p.add_argument("--mlp_ckpt", type=str, default="/mnt/workspace/yolov26_site_risk/mlp_best.pt", help="MLP ckpt (mlp_best.pt)")
    p.add_argument("--mlp_device", type=str, default="cpu", help="cpu or cuda:0 등")
    p.add_argument("--warmup", type=int, default=0, help="timing 제외할 warmup 샘플 수")
    p.add_argument("--limit", type=int, default=0, help="0이면 전체, 아니면 앞에서 N개만 평가")

    p.add_argument("--skip_missing", action="store_true", help="missing image/json sample 스킵")
    p.add_argument("--skip_no_upper", action="store_true", help="upper 없는 sample 스킵")
    p.add_argument("--skip_no_pose", action="store_true", help="pose 0명 sample 스킵")

    return p.parse_args()


# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()

    index_path = Path(args.index_json).resolve()
    if not index_path.exists():
        raise FileNotFoundError(f"index_json not found: {index_path}")

    engine_path = Path(args.engine).resolve()
    if not engine_path.exists():
        raise FileNotFoundError(f"engine not found: {engine_path}")

    root, samples = load_index(index_path)
    if args.limit and args.limit > 0:
        samples = samples[: int(args.limit)]

    print(f"[INFO] total samples: {len(samples)}")
    print(f"[INFO] root: {root}")
    print(f"[INFO] engine: {engine_path}")
    print(f"[INFO] device: {args.device}")
    print(f"[INFO] imgsz: {args.imgsz} (engine static이면 반드시 동일)")
    print(f"[INFO] max_people: {args.max_people}  kp_thr: {args.kp_thr}  canonicalize_upper: {not args.no_canonicalize_upper}")
    print(f"[INFO] turbojpeg: {'ON' if TurboJPEG is not None else 'OFF'}")
    print(f"[INFO] mlp_device: {args.mlp_device}")

    # turbojpeg init
    tj = init_turbojpeg()
    if tj is None and TurboJPEG is not None:
        # installed but init fail
        print("[WARN] TurboJPEG import ok but init failed. fallback to cv2.imread")

    # load pose TRT engine through ultralytics
    pose = YOLO(str(engine_path))

    # load MLP
    mlp_device = torch.device(args.mlp_device)
    mlp, orig_to_new, num_classes = load_mlp(Path(args.mlp_ckpt).resolve(), mlp_device)
    in_dim = int(next(mlp.parameters()).shape[1]) if hasattr(next(mlp.parameters()), "shape") else None

    # counts
    total = len(samples)
    ok = 0
    skip = 0
    missing = 0
    no_upper = 0
    no_pose = 0
    unknown_label = 0

    # timing lists (exclude warmup)
    t_read: List[float] = []
    t_pose: List[float] = []
    t_feat: List[float] = []
    t_mlp: List[float] = []
    t_total: List[float] = []
    timed = 0

    # metrics buffers
    y_true_list: List[int] = []
    prob_list: List[np.ndarray] = []
    pred_list: List[int] = []

    per_person_dim = len(JOINT_ORDER) * 5  # 30
    feat_dim = args.max_people * per_person_dim

    if feat_dim != int(mlp.net[0].in_features):
        raise AssertionError(f"MLP in_dim mismatch: expected={mlp.net[0].in_features}, feat_dim={feat_dim}")

    warmup_n = max(int(args.warmup), 0)

    for i, s in enumerate(samples):
        is_warmup = i < warmup_n
        t0 = now_ms()

        # missing checks
        if args.skip_missing and (not s.image_path.exists() or not s.json_path.exists()):
            missing += 1
            skip += 1
            continue

        if not s.image_path.exists() or not s.json_path.exists():
            missing += 1
            skip += 1
            continue

        # 1) read image (cache image)
        im = fast_imread_bgr(s.image_path, tj)
        t1 = now_ms()
        if im is None:
            missing += 1
            skip += 1
            continue

        # 2) read upper + orig_wh
        try:
            A, B, orig_wh = read_upper_line(s.json_path)
        except Exception:
            no_upper += 1
            if args.skip_no_upper:
                skip += 1
                continue
            # upper 없으면 zero feature
            A = None
            B = None
            orig_wh = None

        # 2-1) upper transform to cache coord (if A/B exist)
        if A is not None and B is not None:
            if not args.no_canonicalize_upper:
                A, B = canonicalize_upper(A, B)

            # cache is args.imgsz x args.imgsz
            cache_wh = (int(args.imgsz), int(args.imgsz))  # (w,h)

            # need original wh for proper mapping
            if orig_wh is None:
                # try infer from original image header if available
                ow_h = try_get_orig_wh_from_original_image(root, s.rel_image, args.orig_images_subdir)
                if ow_h is not None:
                    orig_wh = ow_h

            if orig_wh is not None:
                r, left, top = letterbox_params_ultralytics(orig_wh, (args.imgsz, args.imgsz))
                A = transform_point_letterbox(A, r, left, top)
                B = transform_point_letterbox(B, r, left, top)
            else:
                # cannot transform -> assume already in cache coord
                pass

        # 3) pose inference (TRT)
        t2a = now_ms()
        try:
            # Ultralytics expects BGR numpy is OK (it converts internally)
            res = pose.predict(
                source=im,
                imgsz=int(args.imgsz),
                conf=float(args.conf),
                device=args.device,
                verbose=False,
            )[0]
        except Exception:
            skip += 1
            continue
        t2b = now_ms()

        # 4) features
        if res.keypoints is None or len(res.keypoints) == 0:
            no_pose += 1
            if args.skip_no_pose:
                skip += 1
                continue
            X = np.zeros((feat_dim,), dtype=np.float32)
        else:
            kxy_all = res.keypoints.xy.detach().cpu().numpy()  # (N,17,2)
            try:
                kconf_all = res.keypoints.conf.detach().cpu().numpy()  # (N,17)
            except Exception:
                kconf_all = None

            # upper missing case
            if A is None or B is None:
                X = np.zeros((feat_dim,), dtype=np.float32)
            else:
                person_feats = []
                for p_idx in range(kxy_all.shape[0]):
                    kxy = kxy_all[p_idx]
                    kconf = kconf_all[p_idx] if kconf_all is not None else None
                    feat30, prox = per_person_features_minvec(kxy, kconf, A, B, float(args.kp_thr))
                    person_feats.append((prox, feat30))

                # blade에 가장 가까운 사람부터
                person_feats.sort(key=lambda x: x[0])

                feat_all = []
                for j in range(int(args.max_people)):
                    if j < len(person_feats):
                        feat_all.append(person_feats[j][1])
                    else:
                        feat_all.append(np.zeros((per_person_dim,), dtype=np.float32))

                X = np.concatenate(feat_all, axis=0).astype(np.float32)

        t3 = now_ms()

        # 5) MLP inference
        # label remap (GT)
        orig_lbl = int(s.label_index)
        if orig_lbl not in orig_to_new:
            unknown_label += 1
            skip += 1
            continue
        y_true = int(orig_to_new[orig_lbl])

        with torch.no_grad():
            xb = torch.from_numpy(X).unsqueeze(0).to(mlp_device)
            logits = mlp(xb)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
            pred = int(np.argmax(prob))

        t4 = now_ms()

        # record metrics
        y_true_list.append(y_true)
        prob_list.append(prob.astype(np.float32))
        pred_list.append(pred)
        ok += 1

        # record timing (exclude warmup)
        if not is_warmup:
            t_read.append(t1 - t0)
            t_pose.append(t2b - t2a)
            t_feat.append(t3 - t2b)
            t_mlp.append(t4 - t3)
            t_total.append(t4 - t0)
            timed += 1

    # metrics
    if ok == 0:
        print(f"[COUNT] total={total} ok=0 skip={skip} missing={missing} no_upper={no_upper} no_pose={no_pose} unknown_label={unknown_label}")
        return

    y_true_arr = np.array(y_true_list, dtype=np.int64)
    prob_arr = np.stack(prob_list, axis=0).astype(np.float32)
    y_pred_arr = np.array(pred_list, dtype=np.int64)

    _, acc, macro_f1, f1s, precs, recs = confusion_and_f1(y_true_arr, y_pred_arr, int(num_classes))
    mAP, ap_per_class = mean_average_precision_multiclass(y_true_arr, prob_arr, int(num_classes))

    print(f"\n[COUNT] total={total} ok={ok} timed={timed} warmup={warmup_n} skip={skip} missing={missing} no_upper={no_upper} no_pose={no_pose} unknown_label={unknown_label}")
    print(f"[METRIC] acc={acc:.4f} macroF1={macro_f1:.4f} mAP={mAP:.4f}")
    for c in range(int(num_classes)):
        apc = ap_per_class[c]
        ap_str = "NaN" if np.isnan(apc) else f"{float(apc):.4f}"
        print(f"  - class new={c} : P={precs[c]:.4f} R={recs[c]:.4f} F1={f1s[c]:.4f} AP={ap_str}")

    # timing stats
    print("\n[TIME ms] (exclude warmup)")
    for name, arr in [
        ("read ", t_read),
        ("pose ", t_pose),
        ("feat ", t_feat),
        ("mlp  ", t_mlp),
        ("total", t_total),
    ]:
        mean, p50, p95 = stats_ms(arr)
        print(f"  {name}: mean={mean:.3f}  p50={p50:.3f}  p95={p95:.3f}")


if __name__ == "__main__":
    main()
