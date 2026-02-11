#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
import cv2
import torch
import torch.nn as nn
from tqdm import tqdm
from ultralytics import YOLO

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
VIEW_RE = re.compile(r"^(view)(\d+)_", re.IGNORECASE)
RISK_RE = re.compile(r"risk[_-]?(\d+)", re.IGNORECASE)

# ---- TurboJPEG (optional) ----
try:
    from turbojpeg import TurboJPEG, TJPF_BGR, TJFLAG_FASTDCT, TJFLAG_FASTUPSAMPLE
except Exception:
    TurboJPEG = None
    TJPF_BGR = None
    TJFLAG_FASTDCT = 0
    TJFLAG_FASTUPSAMPLE = 0


def parse_args():
    p = argparse.ArgumentParser()

    # models
    p.add_argument("--det_weights", type=str, default="/workspace/weights/best_fp16.engine",
                   help="YOLO TensorRT engine (*.engine)")
    p.add_argument("--mlp_ckpt", type=str, default="/workspace/mil_mlp_runs/run1/checkpoints/best_mil_mlp.pt",
                   help="best_mil_mlp.pt 경로")

    # view
    p.add_argument("--xml", type=str, default="/workspace/util_label/folklift_work_line.xml",
                   help="CVAT xml (view 템플릿)")
    p.add_argument("--risk1_thr", type=float, default=0.0, help="view best_score > thr => pred=risk1")
    p.add_argument("--foot_margin", type=float, default=0.05, help="footpoint = y2 - margin*h")
    p.add_argument("--person_cls_ids", type=str, default="0", help="comma list of person class ids (default 0)")
    p.add_argument("--min_person_conf", type=float, default=0.25)

    # data / gt
    p.add_argument("--action_index", type=str, default="/workspace/util_label/action_index.txt",
                   help="action_index.txt (risk_0~3 + img_path ...)")
    p.add_argument("--data_yaml", type=str, default="/workspace/forklift_dataset/data.yaml",
                   help="data.yaml (train/val 이미지 로딩)")
    p.add_argument("--images", type=str, default="",
                   help="(옵션) dir/file/glob; 지정 시 data_yaml 무시 (예: /workspace/images or /workspace/*.jpg)")

    # cache (기본 ON)
    p.add_argument("--use_cache", action="store_true", default=True,
                   help="(default: ON) data.yaml로 모은 원본 이미지를 images/cache_images/train|val로 매핑해서 사용")
    p.add_argument("--no_cache", dest="use_cache", action="store_false",
                   help="cache_images 매핑 비활성화")
    p.add_argument("--cache_root", type=str, default="",
                   help="(옵션) cache_images 루트 직접 지정. 비우면 YAML 또는 <dataset>/images/cache_images 사용")

    # TurboJPEG (기본 ON)
    p.add_argument("--use_turbojpeg", action="store_true", default=True,
                   help="(default: ON) JPEG(.jpg/.jpeg)만 TurboJPEG로 디코딩 (나머지 cv2.imread)")
    p.add_argument("--no_turbojpeg", dest="use_turbojpeg", action="store_false",
                   help="TurboJPEG 비활성화")
    p.add_argument("--turbojpeg_lib", type=str, default="",
                   help="libturbojpeg.so 경로 (예: /usr/lib/aarch64-linux-gnu/libturbojpeg.so)")
    p.add_argument("--turbojpeg_fast", action="store_true",
                   help="TurboJPEG FAST 플래그 사용(속도 우선)")

    # infer params
    p.add_argument("--device", type=str, default="0", help="0,1,cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--yolo_conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)

    # feature cfg (훈련 코드와 동일)
    p.add_argument("--feat_min_conf", type=float, default=0.5)
    p.add_argument("--topk_pallet", type=int, default=2)
    p.add_argument("--topk_cargo", type=int, default=2)
    p.add_argument("--topk_person", type=int, default=2)
    p.add_argument("--add_global_instance", type=int, default=1)
    p.add_argument("--allow_no_forklift", type=int, default=1)

    # cls_name mapping (훈련 코드와 동일)
    p.add_argument("--cls_forklift", type=str, default="forklift,folklift")
    p.add_argument("--cls_operator", type=str,
                   default="forklift_operate,folklift_operate,forklift_operator,folklift_operator")
    p.add_argument("--cls_pallet", type=str, default="pallet")
    p.add_argument("--cls_cargo", type=str, default="cargo")
    p.add_argument("--cls_person", type=str, default="person")

    # bg threshold (훈련 코드와 동일)
    p.add_argument("--prob_bg_thr", type=float, default=0.50, help="MLP max(prob)<thr 이면 최종 bg(0) 처리")

    # misc
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def parse_int_set(s: str) -> set:
    out = set()
    for tok in str(s).split(","):
        tok = tok.strip()
        if tok:
            out.add(int(tok))
    return out


def parse_csv_list(s: str) -> List[str]:
    return [x.strip().lower() for x in str(s).split(",") if x.strip()]


# -------------------------
# TurboJPEG helpers
# -------------------------
def init_turbojpeg(lib_path: str = ""):
    if TurboJPEG is None:
        return None

    cand = []
    if lib_path:
        cand.append(lib_path)

    # 흔한 경로들(arm64/x86_64)
    cand += [
        "/usr/lib/aarch64-linux-gnu/libturbojpeg.so",
        "/usr/lib/aarch64-linux-gnu/libturbojpeg.so.0",
        "/lib/aarch64-linux-gnu/libturbojpeg.so.0",
        "/usr/lib/x86_64-linux-gnu/libturbojpeg.so",
        "/usr/lib/x86_64-linux-gnu/libturbojpeg.so.0",
        "/lib/x86_64-linux-gnu/libturbojpeg.so.0",
    ]

    for c in cand:
        try:
            if c and Path(c).exists():
                return TurboJPEG(c)
        except Exception:
            pass

    try:
        return TurboJPEG()
    except Exception:
        return None


def imread_color(path: Path, use_turbojpeg: bool, jpeg, turbo_fast: bool):
    """
    BGR uint8 반환.
    JPEG만 TurboJPEG, 나머지는 cv2.imread.
    """
    suf = path.suffix.lower()
    if use_turbojpeg and jpeg is not None and suf in (".jpg", ".jpeg"):
        with open(path, "rb") as f:
            buf = f.read()
        flags = 0
        if turbo_fast:
            flags = TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE
        img = jpeg.decode(buf, pixel_format=TJPF_BGR, flags=flags)
        return img
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


# -------------------------
# image collecting (optional)
# -------------------------
def collect_images(source: str) -> List[Path]:
    src = Path(source)
    if src.exists() and src.is_file() and src.suffix.lower() in IMG_EXTS:
        return [src]
    if src.exists() and src.is_dir():
        return sorted([p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])

    parent = Path(source).parent
    pattern = Path(source).name
    if parent.exists():
        return sorted([p for p in parent.glob(pattern) if p.is_file() and p.suffix.lower() in IMG_EXTS])
    return []


# -------------------------
# data.yaml loader
# -------------------------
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

    if p.suffix.lower() == ".txt" and p.exists():
        imgs: List[Path] = []
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if ln:
                imgs.append(_resolve_path(base_dir, ln))
        return [x for x in imgs if x.exists()]

    if p.exists() and p.is_dir():
        return _glob_images_in_dir(p)

    if p.exists() and p.is_file() and p.suffix.lower() in IMG_EXTS:
        return [p]

    return []


def load_data_yaml(data_path: Path) -> Tuple[Dict[str, Any], Path, Dict[int, str]]:
    data_path = data_path.expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    base_dir = data_path.parent
    if isinstance(data, dict) and data.get("path"):
        base_dir = _resolve_path(base_dir, str(data["path"]))

    names_by_id: Dict[int, str] = {}
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, dict):
        for k, v in names.items():
            try:
                names_by_id[int(k)] = str(v)
            except Exception:
                pass
    elif isinstance(names, list):
        for i, v in enumerate(names):
            names_by_id[int(i)] = str(v)

    return data, base_dir, names_by_id


def get_cache_root(data_yaml_path: Path, data: Dict[str, Any], args_cache_root: str) -> Path:
    """
    cache_root 우선순위:
      1) args.cache_root
      2) data.yaml의 cache_root/cache_images/cache 키
      3) <dataset>/images/cache_images
    """
    if args_cache_root:
        return Path(args_cache_root).expanduser().resolve()

    for k in ("cache_root", "cache_images", "cache"):
        v = data.get(k) if isinstance(data, dict) else None
        if isinstance(v, str) and v.strip():
            p = Path(v.strip())
            if not p.is_absolute():
                p = (data_yaml_path.parent / p).resolve()
            return p

    return (data_yaml_path.parent / "images" / "cache_images").resolve()


def map_to_cache_path(img_path: Path, data_yaml_path: Path, cache_root: Path) -> Path:
    """
    원본이 <dataset>/images/train|val/... 이면
    cache는 <cache_root>/train|val/.../*.jpg 로 매핑.
    캐시가 없으면 원본 반환.
    """
    dataset_dir = data_yaml_path.parent
    images_root = dataset_dir / "images"

    if not cache_root.exists():
        return img_path

    p = img_path.resolve()
    for split in ("train", "val"):
        split_root = images_root / split
        try:
            rel = p.relative_to(split_root)
        except Exception:
            continue

        cand = (cache_root / split / rel).with_suffix(".jpg")
        if cand.exists():
            return cand

        cand2 = (cache_root / split / rel)
        if cand2.exists():
            return cand2

    return img_path


# -------------------------
# GT loader (action_index.txt)
# 형태: risk_2 <img_path> <label_path> ...
# -------------------------
def load_action_index(action_index_path: Path) -> Dict[str, int]:
    mp: Dict[str, int] = {}
    for ln in action_index_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 2:
            continue
        risk_tok = parts[0]
        img_path = parts[1]
        m = RISK_RE.search(risk_tok)
        if not m:
            continue
        raw = int(m.group(1))
        mp[Path(img_path).name] = raw
    return mp


# -------------------------
# CVAT XML -> view templates
# -------------------------
def _parse_points_str(points_str: str) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    s = points_str.strip()
    if not s:
        return pts
    for tok in s.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        x_str, y_str = tok.split(",")
        pts.append((float(x_str), float(y_str)))
    return pts


def _order_polygon_points_ccw(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    cx = sum(x for x, _ in pts) / len(pts)
    cy = sum(y for _, y in pts) / len(pts)

    def ang(p):
        x, y = p
        return np.arctan2(y - cy, x - cx)

    return sorted(pts, key=ang)


def extract_viewN(name: str) -> Optional[int]:
    m = VIEW_RE.match(name)
    if not m:
        return None
    return int(m.group(2))


def load_view_templates_from_cvat_xml(xml_path: Path) -> Dict[int, List[Tuple[float, float]]]:
    import xml.etree.ElementTree as ET
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    out: Dict[int, List[Tuple[float, float]]] = {}
    for img in root.findall("image"):
        name = img.attrib.get("name", "")
        vn = extract_viewN(name)
        if vn is None:
            continue

        W = int(img.attrib.get("width", "0"))
        H = int(img.attrib.get("height", "0"))
        if W <= 0 or H <= 0:
            continue

        pts_all: List[Tuple[float, float]] = []
        for node in img.findall("points"):
            if node.attrib.get("label") != "line_point":
                continue
            pts_all.extend(_parse_points_str(node.attrib.get("points", "")))

        if len(pts_all) < 3:
            continue

        pts = pts_all[:4] if len(pts_all) >= 4 else pts_all[:]
        pts = _order_polygon_points_ccw(pts)
        poly_norm = [(x / W, y / H) for (x, y) in pts]
        out[vn] = poly_norm

    return out


def scale_poly_norm(poly_norm: List[Tuple[float, float]], w: int, h: int) -> List[Tuple[float, float]]:
    return [(pnx * w, pny * h) for (pnx, pny) in poly_norm]


def point_in_poly(pt: Tuple[float, float], poly_pts: List[Tuple[float, float]]) -> bool:
    contour = np.array(poly_pts, dtype=np.float32).reshape((-1, 1, 2))
    return cv2.pointPolygonTest(contour, pt, False) >= 0


# -------------------------
# MLP model (학습 코드 구조 그대로)
# -------------------------
class MILMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], dropout: float, num_classes: int = 2):
        super().__init__()
        hs = [in_dim] + hidden
        layers: List[nn.Module] = []
        for i in range(len(hs) - 1):
            layers.append(nn.Linear(hs[i], hs[i + 1]))
            layers.append(nn.ReLU(inplace=True))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(p=dropout))
        self.inst_mlp = nn.Sequential(*layers)
        self.head = nn.Linear(hs[-1], num_classes)

    def forward(self, X: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        B, K, D = X.shape
        h = self.inst_mlp(X.view(B * K, D)).view(B, K, -1)
        mask = (M > 0).unsqueeze(-1)
        neg_inf = torch.tensor(-1e9, device=X.device, dtype=h.dtype)
        h_masked = torch.where(mask, h, neg_inf)
        pooled, _ = h_masked.max(dim=1)
        return self.head(pooled)


# -------------------------
# detection -> feature
# -------------------------
@dataclass
class Det:
    cls_id: int
    cls_name: str
    conf: float
    x: float
    y: float
    w: float
    h: float


def get_cls_name(cls_id: int, r: Any, model: YOLO, names_by_id: Dict[int, str]) -> str:
    if cls_id in names_by_id:
        return names_by_id[cls_id]
    if hasattr(r, "names") and isinstance(r.names, dict) and cls_id in r.names:
        return str(r.names[cls_id])
    if hasattr(model, "names") and isinstance(model.names, dict) and cls_id in model.names:
        return str(model.names[cls_id])
    return ""


def extract_dets(r: Any, model: YOLO, names_by_id: Dict[int, str], feat_min_conf: float) -> List[Det]:
    if getattr(r, "boxes", None) is None or len(r.boxes) == 0:
        return []

    h0, w0 = 0, 0
    if getattr(r, "orig_img", None) is not None:
        h0, w0 = r.orig_img.shape[:2]
    if w0 <= 0 or h0 <= 0:
        w0 = int(getattr(r, "imgsz", 0) or 1)
        h0 = int(getattr(r, "imgsz", 0) or 1)

    xyxy = r.boxes.xyxy.detach().cpu().numpy()
    confs = r.boxes.conf.detach().cpu().numpy()
    clss = r.boxes.cls.detach().cpu().numpy().astype(int)

    out: List[Det] = []
    for (x1, y1, x2, y2), cf, cl in zip(xyxy, confs, clss):
        cf = float(cf)
        if cf < float(feat_min_conf):
            continue
        x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
        ww = max(0.0, x2 - x1)
        hh = max(0.0, y2 - y1)
        if ww <= 0 or hh <= 0:
            continue
        cls_name = get_cls_name(int(cl), r, model, names_by_id).lower().strip()
        out.append(
            Det(
                cls_id=int(cl),
                cls_name=cls_name,
                conf=cf,
                x=x1 / w0,
                y=y1 / h0,
                w=ww / w0,
                h=hh / h0,
            )
        )
    return out


def det_type_id(det: Det, cls_sets: Dict[str, List[str]]) -> Optional[int]:
    """
    type onehot index:
      0: global
      1: forklift
      2: operator
      3: pallet
      4: cargo
      5: person
    """
    n = det.cls_name.lower().strip()
    if not n:
        return None
    if n in cls_sets["forklift"]:
        return 1
    if n in cls_sets["operator"]:
        return 2
    if n in cls_sets["pallet"]:
        return 3
    if n in cls_sets["cargo"]:
        return 4
    if n in cls_sets["person"]:
        return 5
    return None


def build_bag_feature(
    dets: List[Det],
    cls_sets: Dict[str, List[str]],
    topk_pallet: int,
    topk_cargo: int,
    topk_person: int,
    add_global_instance: int,
    allow_no_forklift: int,
) -> Tuple[np.ndarray, np.ndarray]:
    typed: Dict[int, List[Det]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for d in dets:
        tid = det_type_id(d, cls_sets)
        if tid is None:
            continue
        typed[tid].append(d)
    for k in typed:
        typed[k].sort(key=lambda z: z.conf, reverse=True)

    forklift = typed[1][:1]
    operator = typed[2][:1]
    if (not forklift) and (not allow_no_forklift):
        return np.zeros((0, 19), np.float32), np.zeros((0,), np.uint8)

    pallet = typed[3][: max(0, int(topk_pallet))]
    cargo = typed[4][: max(0, int(topk_cargo))]
    person = typed[5][: max(0, int(topk_person))]

    insts: List[np.ndarray] = []

    def make_inst(tid: int, d: Optional[Det], counts5: Optional[np.ndarray] = None) -> np.ndarray:
        onehot = np.zeros((6,), np.float32)
        onehot[tid] = 1.0

        geom = np.zeros((8,), np.float32)
        if d is not None:
            xc = float(d.x + 0.5 * d.w)
            yc = float(d.y + 0.5 * d.h)
            area = float(d.w * d.h)
            aspect = float(d.w / (d.h + 1e-6))
            geom[:] = np.array([xc, yc, float(d.w), float(d.h), float(d.conf), area, aspect, 1.0], np.float32)
        else:
            geom[:] = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], np.float32)

        cnt = np.zeros((5,), np.float32)
        if counts5 is not None:
            cnt[:] = counts5.astype(np.float32)

        return np.concatenate([onehot, geom, cnt], axis=0).astype(np.float32)

    if int(add_global_instance) > 0:
        c_f = min(len(typed[1]), 10) / 10.0
        c_o = min(len(typed[2]), 10) / 10.0
        c_p = min(len(typed[3]), 10) / 10.0
        c_c = min(len(typed[4]), 10) / 10.0
        c_pe = min(len(typed[5]), 10) / 10.0
        counts5 = np.array([c_f, c_o, c_p, c_c, c_pe], np.float32)
        insts.append(make_inst(0, None, counts5=counts5))

    for d in forklift:
        insts.append(make_inst(1, d))
    for d in operator:
        insts.append(make_inst(2, d))
    for d in pallet:
        insts.append(make_inst(3, d))
    for d in cargo:
        insts.append(make_inst(4, d))
    for d in person:
        insts.append(make_inst(5, d))

    if len(insts) == 0:
        return np.zeros((0, 19), np.float32), np.zeros((0,), np.uint8)

    X = np.stack(insts, axis=0).astype(np.float32)
    M = np.ones((X.shape[0],), np.uint8)
    return X, M


def adjust_pred_with_gt_rule(gt_raw: int, pred: int) -> int:
    # GT==1인데 pred가 1이 아니면 0 처리
    if int(gt_raw) == 1 and int(pred) != 1:
        return 0
    return int(pred)


# -------------------------
# metrics
# -------------------------
def compute_confusion_4(y_true: List[int], y_pred: List[int]) -> np.ndarray:
    cm = np.zeros((4, 4), dtype=np.int64)
    for gt, pr in zip(y_true, y_pred):
        if 0 <= gt <= 3 and 0 <= pr <= 3:
            cm[gt, pr] += 1
    return cm


def f1_from_confusion(cm: np.ndarray, cls: int) -> Tuple[float, float, float, int, int, int]:
    tp = int(cm[cls, cls])
    fp = int(cm[:, cls].sum() - tp)
    fn = int(cm[cls, :].sum() - tp)
    p = tp / (tp + fp + 1e-9)
    r = tp / (tp + fn + 1e-9)
    f1 = 2 * p * r / (p + r + 1e-9)
    return float(p), float(r), float(f1), tp, fp, fn


def average_precision_binary(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    P = int(y_true_bin.sum())
    if P == 0:
        return 0.0
    order = np.argsort(-y_score)
    y_true_sorted = y_true_bin[order].astype(np.int32)
    tp_cum = np.cumsum(y_true_sorted == 1)
    fp_cum = np.cumsum(y_true_sorted == 0)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    recall = tp_cum / P
    ap = 0.0
    prev_r = 0.0
    for p, r in zip(precision, recall):
        if r > prev_r:
            ap += float((r - prev_r) * p)
            prev_r = float(r)
    return float(ap)


def _pcts(ms: List[float]) -> Tuple[float, float, float]:
    if not ms:
        return 0.0, 0.0, 0.0
    a = np.array(ms, dtype=np.float64)
    return float(np.median(a)), float(np.percentile(a, 95)), float(np.mean(a))


# -------------------------
# main
# -------------------------
def main():
    args = parse_args()
    device = torch.device("cpu") if str(args.device).lower() == "cpu" else torch.device("cuda:0")

    # TurboJPEG init (default ON)
    jpeg = None
    if args.use_turbojpeg:
        jpeg = init_turbojpeg(args.turbojpeg_lib)
        if jpeg is None:
            print("[WARN] TurboJPEG ON이지만 초기화 실패 → cv2.imread로 fallback")
        else:
            print("[INFO] TurboJPEG enabled.")

    # ---- load images
    images: List[Path] = []
    names_by_id: Dict[int, str] = {}
    data_yaml_path = Path(args.data_yaml).expanduser().resolve()

    if str(args.images).strip():
        images = collect_images(args.images.strip())
    else:
        data, base_dir, names_by_id = load_data_yaml(data_yaml_path)
        train_imgs = _load_images_from_source(base_dir, data.get("train"))
        val_imgs = _load_images_from_source(base_dir, data.get("val"))
        images = list(dict.fromkeys(train_imgs + val_imgs))

        # cache mapping (default ON)
        if args.use_cache:
            cache_root = get_cache_root(data_yaml_path, data, args.cache_root)
            mapped = []
            miss = 0
            for p in images:
                q = map_to_cache_path(p, data_yaml_path, cache_root)
                if q == p:
                    miss += 1
                mapped.append(q)
            images = mapped
            print(f"[CACHE] use_cache=ON  cache_root={cache_root}")
            print(f"[CACHE] mapped={len(images)}  not_mapped={miss} (캐시 없으면 원본 유지)")

    if args.limit and int(args.limit) > 0:
        images = images[: int(args.limit)]
    if len(images) == 0:
        raise RuntimeError("images=0. data_yaml/images 경로 확인.")

    gt_map = load_action_index(Path(args.action_index))
    if not gt_map:
        raise RuntimeError("action_index에서 GT를 못 읽었어.")

    templates = load_view_templates_from_cvat_xml(Path(args.xml))
    if not templates:
        raise RuntimeError("XML에서 view 템플릿을 못 읽었어. label=line_point / viewN_ 파일명 확인.")

    person_ids = parse_int_set(args.person_cls_ids)

    cls_sets = {
        "forklift": parse_csv_list(args.cls_forklift),
        "operator": parse_csv_list(args.cls_operator),
        "pallet": parse_csv_list(args.cls_pallet),
        "cargo": parse_csv_list(args.cls_cargo),
        "person": parse_csv_list(args.cls_person),
    }

    # ---- load YOLO
    det_model = YOLO(str(Path(args.det_weights).expanduser().resolve()), task="detect")

    # ---- warmup (통계 제외)
    warmup_n = min(int(args.warmup), len(images))
    for i in range(warmup_n):
        p = images[i]
        if not p.exists():
            continue
        im0 = imread_color(p, args.use_turbojpeg, jpeg, args.turbojpeg_fast)
        if im0 is None:
            continue
        _ = det_model.predict(
            source=im0,
            imgsz=int(args.imgsz),
            conf=float(args.yolo_conf),
            iou=float(args.iou),
            device=str(args.device),
            batch=1,
            verbose=False,
        )

    # ---- load MLP
    ck = torch.load(str(Path(args.mlp_ckpt).expanduser().resolve()), map_location="cpu")
    in_dim = int(ck["in_dim"])
    hidden = list(map(int, ck["hidden"]))
    dropout = float(ck["dropout"])
    mlp = MILMLP(in_dim=in_dim, hidden=hidden, dropout=dropout, num_classes=2).to(device)
    mlp.load_state_dict(ck["model"], strict=True)
    mlp.eval()

    # ---- eval containers
    y_true_all: List[int] = []
    y_pred_all: List[int] = []
    score1_all: List[float] = []
    score2_all: List[float] = []
    score3_all: List[float] = []

    # ---- timing (imread 포함)
    imread_ms: List[float] = []
    det_ms: List[float] = []
    total_ms: List[float] = []

    t_view_rule_sum = 0.0
    t_feat_sum = 0.0
    t_mlp_sum = 0.0

    n_eval = 0
    skipped_no_gt = 0
    skipped_missing_img = 0
    view_used = 0
    mlp_used = 0
    view_missing_template = 0

    for p in tqdm(images, desc="EVAL(train+val)", unit="img"):
        if not p.exists():
            skipped_missing_img += 1
            continue
        if p.name not in gt_map:
            skipped_no_gt += 1
            continue

        t0 = time.perf_counter()
        im0 = imread_color(p, args.use_turbojpeg, jpeg, args.turbojpeg_fast)
        t1 = time.perf_counter()
        imread_ms.append((t1 - t0) * 1000.0)

        if im0 is None:
            skipped_missing_img += 1
            continue

        ih, iw = im0.shape[:2]
        gt_raw = int(gt_map[p.name])
        vn = extract_viewN(p.name)
        is_view = (gt_raw == 1) or (vn is not None)

        pred = 0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0

        # detection
        td0 = time.perf_counter()
        r = det_model.predict(
            source=im0,
            imgsz=int(args.imgsz),
            conf=float(args.yolo_conf),
            iou=float(args.iou),
            device=str(args.device),
            batch=1,
            verbose=False,
        )[0]
        td1 = time.perf_counter()
        det_ms.append((td1 - td0) * 1000.0)

        if is_view and (vn is not None) and (vn in templates):
            # ---------- VIEW PATH ----------
            view_used += 1
            poly = scale_poly_norm(templates[vn], iw, ih)

            tv0 = time.perf_counter()
            boxes = getattr(r, "boxes", None)
            inside_confs: List[float] = []
            if boxes is not None and boxes.xyxy is not None:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                clss = boxes.cls.detach().cpu().numpy().astype(np.int32)
                for (x1, y1, x2, y2), cf, cid in zip(xyxy, confs, clss):
                    cid_i = int(cid)
                    if cid_i not in person_ids:
                        continue
                    if float(cf) < float(args.min_person_conf):
                        continue
                    h = max(0.0, float(y2 - y1))
                    cx = (float(x1) + float(x2)) / 2.0
                    py = float(y2) - float(args.foot_margin) * h
                    if point_in_poly((cx, py), poly):
                        inside_confs.append(float(cf))

            best_score = max(inside_confs) if inside_confs else 0.0
            s1 = float(best_score)
            pred = 1 if best_score > float(args.risk1_thr) else 0
            tv1 = time.perf_counter()
            t_view_rule_sum += (tv1 - tv0)

        else:
            # ---------- MLP PATH ----------
            if is_view and ((vn is None) or (vn not in templates)):
                view_missing_template += 1
                pred = 0
            else:
                mlp_used += 1

                tf0 = time.perf_counter()
                dets = extract_dets(r, det_model, names_by_id, float(args.feat_min_conf))
                bag, mask = build_bag_feature(
                    dets=dets,
                    cls_sets=cls_sets,
                    topk_pallet=int(args.topk_pallet),
                    topk_cargo=int(args.topk_cargo),
                    topk_person=int(args.topk_person),
                    add_global_instance=int(args.add_global_instance),
                    allow_no_forklift=int(args.allow_no_forklift),
                )
                tf1 = time.perf_counter()
                t_feat_sum += (tf1 - tf0)

                if bag.shape[0] == 0:
                    pred = 0
                else:
                    tm0 = time.perf_counter()
                    X = torch.from_numpy(bag[None, ...]).to(device)
                    M = torch.from_numpy(mask[None, ...]).to(device)
                    logits = mlp(X, M)
                    prob = torch.softmax(logits, dim=-1).detach().cpu().numpy()[0]
                    p2 = float(prob[0])
                    p3 = float(prob[1])
                    mx = max(p2, p3)
                    s2, s3 = p2, p3
                    if mx < float(args.prob_bg_thr):
                        pred = 0
                    else:
                        pred = 2 if p2 >= p3 else 3
                    tm1 = time.perf_counter()
                    t_mlp_sum += (tm1 - tm0)

        pred_adj = adjust_pred_with_gt_rule(gt_raw, pred)

        y_true_all.append(gt_raw)
        y_pred_all.append(pred_adj)
        score1_all.append(s1)
        score2_all.append(s2)
        score3_all.append(s3)

        total_ms.append((time.perf_counter() - t0) * 1000.0)
        n_eval += 1

    # ---- metrics
    cm = compute_confusion_4(y_true_all, y_pred_all)
    y_true_np = np.array(y_true_all, dtype=np.int32)
    s1_np = np.array(score1_all, dtype=np.float32)
    s2_np = np.array(score2_all, dtype=np.float32)
    s3_np = np.array(score3_all, dtype=np.float32)

    ap1 = average_precision_binary((y_true_np == 1).astype(np.int32), s1_np)
    ap2 = average_precision_binary((y_true_np == 2).astype(np.int32), s2_np)
    ap3 = average_precision_binary((y_true_np == 3).astype(np.int32), s3_np)
    mAP = (ap1 + ap2 + ap3) / 3.0

    pr_np = np.array(y_pred_all, dtype=np.int32)
    gt_counts = {c: int((y_true_np == c).sum()) for c in [0, 1, 2, 3]}
    pr_counts = {c: int((pr_np == c).sum()) for c in [0, 1, 2, 3]}

    im_m, im_p95, im_mean = _pcts(imread_ms)
    d_m, d_p95, d_mean = _pcts(det_ms)
    t_m, t_p95, t_mean = _pcts(total_ms)

    avg_view_rule_ms = 1000.0 * (t_view_rule_sum / max(view_used, 1)) if view_used > 0 else 0.0
    avg_feat_ms = 1000.0 * (t_feat_sum / max(mlp_used, 1)) if mlp_used > 0 else 0.0
    avg_mlp_ms = 1000.0 * (t_mlp_sum / max(mlp_used, 1)) if mlp_used > 0 else 0.0

    print("\n==================== [FINAL EVAL(train+val)] ====================")
    print(f"evaluated={n_eval}  skipped_no_gt={skipped_no_gt}  skipped_missing_img={skipped_missing_img}")
    print(f"view_used={view_used}  mlp_used={mlp_used}  view_missing_template={view_missing_template}")
    print(f"use_cache={args.use_cache}  use_turbojpeg={args.use_turbojpeg}  turbo_fast={args.turbojpeg_fast}")

    print("\n[COUNTS] (GT vs Pred after rule)")
    print(f"GT  : {gt_counts}")
    print(f"PRED: {pr_counts}")

    print("\n[CONFUSION] rows=GT cols=Pred (0,bg / 1,r1 / 2,r2 / 3,r3)")
    print(cm)

    print("\n[F1] (class0 제외, class1~3만 출력)  **GT==1 & pred!=1 => pred=0 적용됨**")
    for cls in [1, 2, 3]:
        p_, r_, f1, tp, fp, fn = f1_from_confusion(cm, cls)
        print(f"- class {cls}: P={p_:.4f} R={r_:.4f} F1={f1:.4f} (TP={tp} FP={fp} FN={fn})")

    print("\n[mAP] (one-vs-rest classification AP; score1=view best_inside_conf, score2/3=MLP prob)")
    print(f"- AP1={ap1:.4f}  AP2={ap2:.4f}  AP3={ap3:.4f}  mAP={mAP:.4f}")

    print("\n[SPEED] ✅ imread 포함 (median / p95 / mean)")
    print(f"- imread : {im_m:.2f} / {im_p95:.2f} / {im_mean:.2f} ms/img")
    print(f"- detect : {d_m:.2f} / {d_p95:.2f} / {d_mean:.2f} ms/img")
    print(f"- total  : {t_m:.2f} / {t_p95:.2f} / {t_mean:.2f} ms/img")

    if view_used > 0:
        print(f"- viewRule(avg): {avg_view_rule_ms:.2f} ms/view_img")
    if mlp_used > 0:
        print(f"- feature(avg) : {avg_feat_ms:.2f} ms/mlp_img")
        print(f"- mlp(avg)     : {avg_mlp_ms:.2f} ms/mlp_img")


if __name__ == "__main__":
    main()
