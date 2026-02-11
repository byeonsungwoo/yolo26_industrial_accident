from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics import YOLO


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


# ----------------------------
# args
# ----------------------------
def parse_args():
    p = argparse.ArgumentParser()

    # data / label
    p.add_argument("--data_yaml", type=str, default="/workspace/forklift_dataset/data.yaml", help="YOLO data.yaml")
    p.add_argument("--action_index", type=str, default="/workspace/util_label/action_index.txt", help="action_index.txt (risk_0~3)")

    # model
    p.add_argument("--weights", type=str, default="/workspace/weights/best_fp16.engine", help="YOLO weights (.pt or .engine)")
    p.add_argument("--device", type=str, default="0", help="0,1,cpu")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--batch", type=int, default=16)

    # filtering / label
    p.add_argument("--skip_view_prefix", type=str, default="view", help="view로 시작하는 파일명 스킵 (이 스크립트에서는 'view 판별 prefix'로만 사용)")
    p.add_argument("--include_risk1", action="store_true", help="(미사용) risk1을 bg로 포함")

    # cls_name mapping (comma lists)
    p.add_argument("--cls_forklift", type=str, default="forklift,folklift", help="forklift cls_name 후보들")
    p.add_argument("--cls_operator", type=str, default="forklift_operate,folklift_operate,forklift_operator,folklift_operator", help="operator 후보들")
    p.add_argument("--cls_pallet", type=str, default="pallet", help="pallet 후보들")
    p.add_argument("--cls_cargo", type=str, default="cargo", help="cargo 후보들")
    p.add_argument("--cls_person", type=str, default="person", help="person 후보들")

    # feature cfg
    p.add_argument("--feat_min_conf", type=float, default=0.25, help="feature 생성에 사용할 det conf 컷")
    p.add_argument("--topk_pallet", type=int, default=2)
    p.add_argument("--topk_cargo", type=int, default=2)
    p.add_argument("--topk_person", type=int, default=2)
    p.add_argument("--add_global_instance", type=int, default=1)
    p.add_argument("--allow_no_forklift", type=int, default=1)

    # training
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--mlp_batch", type=int, default=64)
    p.add_argument("--hidden", type=str, default="256,128", help="예: 256,128")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)

    # misc
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out_dir", type=str, default="mil_mlp_runs", help="npz + ckpt 저장 루트")
    p.add_argument("--name", type=str, default="run1", help="실험 폴더명")

    # ---- 추가 옵션 (이번 요구사항)
    p.add_argument("--mode", type=str, default="all", choices=["all", "build", "train", "check"],
                   help="all=build+train+check, build=npz만, train=학습만, check=매핑/feature sanity만")
    p.add_argument("--prob_bg_thr", type=float, default=0.60,
                   help="MLP max(prob)<thr 이면 최종 bg(0) 처리할 threshold (학습에는 영향 없음)")
    p.add_argument("--export_val_pred_txt", action="store_true",
                   help="val에 대해 최종 label(0/1/2/3)까지 적용해 txt로 내보냄")
    return p.parse_args()


# ----------------------------
# utils
# ----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def _resolve_path(base_dir: Path, path_like: str) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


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

    src_str = str(src).strip()
    if not src_str:
        return []

    p = _resolve_path(base_dir, src_str)

    # txt list
    if p.suffix.lower() == ".txt" and p.exists():
        imgs: List[Path] = []
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            imgs.append(_resolve_path(base_dir, ln))
        return [x for x in imgs if x.exists()]

    # dir
    if p.exists() and p.is_dir():
        return _glob_images_in_dir(p)

    # single file
    if p.exists() and p.is_file() and p.suffix.lower() in IMG_EXTS:
        return [p]

    return []


def load_data_yaml(data_path: Path) -> Tuple[Dict[str, Any], Path, Dict[int, str]]:
    data_path = data_path.expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")

    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    base_dir = data_path.parent

    if isinstance(data, dict) and "path" in data and data["path"]:
        base_dir = _resolve_path(base_dir, str(data["path"]))

    # names 복원(중요): engine metadata 없어도 cls_id->name 매핑 가능하게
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


def read_action_index(path: Path) -> Dict[str, int]:
    """
    action_index.txt 한 줄 예:
      risk_1    /.../images/train/view1_0001.jpg    /.../labels/train/view1_0001.txt
      risk_3    /.../images/train/L-....jpg         /.../labels/train/L-....txt

    반환:
      { "view1_0001.jpg": 1, "L-....jpg": 3, ... }  # ★ 이미지 basename 기준
    """
    import re
    from pathlib import Path

    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"action_index not found: {path}")

    def to_raw(lbl: str) -> int:
        s = lbl.strip().lower()
        if s.isdigit():
            return int(s)
        if s in ("risk_0", "risk0", "bg", "background"):
            return 0
        if s in ("risk_1", "risk1", "view"):
            return 1
        if s in ("risk_2", "risk2"):
            return 2
        if s in ("risk_3", "risk3"):
            return 3
        raise ValueError(f"unknown label token: {lbl}")

    mp: Dict[str, int] = {}
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    for ln, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        # 탭이 있으면 탭 기준(가장 안전)
        if "\t" in line:
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            lbl_tok = parts[0].strip()
            img_path = parts[1].strip()
        else:
            # 공백 구분: 마지막 jpg/png 같은 이미지 경로를 잡아냄
            m = re.match(r"^\s*(\S+)\s+(.+\.(?:jpg|jpeg|png|bmp|webp|tif|tiff))(\s+.+\.txt)?\s*$",
                         line, re.IGNORECASE)
            if not m:
                raise ValueError(f"[action_index] bad line {ln}: {line}")
            lbl_tok = m.group(1)
            img_path = m.group(2)

        raw = to_raw(lbl_tok)
        key = Path(img_path).name  # ★ /Users/... vs /workspace/... 상관없이 basename으로 매칭

        prev = mp.get(key)
        if prev is not None and prev != raw:
            raise ValueError(f"[action_index] label conflict for {key}: {prev} vs {raw} (line {ln})")

        mp[key] = raw

    return mp


def parse_csv_list(s: str) -> List[str]:
    return [x.strip().lower() for x in str(s).split(",") if x.strip()]


def is_view_file(fname: str, raw_label: Optional[int], view_prefix: str) -> bool:
    vp = (view_prefix or "").strip().lower()
    if raw_label == 1:
        return True
    if vp and fname.lower().startswith(vp):
        return True
    return False


# ----------------------------
# detection -> feature
# ----------------------------
@dataclass
class Det:
    cls_id: int
    cls_name: str
    conf: float
    # normalized xywh (x,y are left-top)
    x: float
    y: float
    w: float
    h: float


def get_cls_name(cls_id: int, r: Any, model: YOLO, names_by_id: Dict[int, str]) -> str:
    # 1) data.yaml names 우선
    if cls_id in names_by_id:
        return names_by_id[cls_id]

    # 2) result.names
    if hasattr(r, "names") and isinstance(r.names, dict) and cls_id in r.names:
        return str(r.names[cls_id])

    # 3) model.names
    if hasattr(model, "names") and isinstance(model.names, dict) and cls_id in model.names:
        return str(model.names[cls_id])

    return ""


def yolo_predict_one(model: YOLO, img_path: Path, imgsz: int, conf: float, iou: float, device: str) -> Any:
    # .engine 고정 배치(보통 1)에서 warmup assert 방지: 항상 single-image로 호출
    res = model.predict(
        source=str(img_path),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        verbose=False,
        stream=False,
        batch=1,
    )
    # res: List[Results]
    return res[0]


def extract_dets(
    r: Any,
    model: YOLO,
    names_by_id: Dict[int, str],
    feat_min_conf: float,
) -> Tuple[List[Det], int, int]:
    # orig size
    h0, w0 = 0, 0
    if getattr(r, "orig_img", None) is not None:
        h0, w0 = r.orig_img.shape[:2]
    # boxes
    dets: List[Det] = []
    if getattr(r, "boxes", None) is None or len(r.boxes) == 0:
        return dets, w0, h0

    xyxy = r.boxes.xyxy.detach().cpu().numpy()
    confs = r.boxes.conf.detach().cpu().numpy()
    clss = r.boxes.cls.detach().cpu().numpy().astype(int)

    # size fallback (혹시 orig_img가 없으면, xyxy가 imgsz 기준일 수 있어 정규화가 애매함 → 이 경우 norm 저장 자체가 위험)
    if w0 <= 0 or h0 <= 0:
        # 그래도 최소한 imgsz를 가정해서 normalize
        w0 = int(getattr(r, "imgsz", 0) or 0) or 1
        h0 = int(getattr(r, "imgsz", 0) or 0) or 1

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
        dets.append(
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

    return dets, int(w0), int(h0)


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
    """
    반환:
      X: (K, D) float32
      mask: (K,) uint8  (1=valid,0=pad)
    Feature 설계:
      D = onehot6 + geom8 + counts5 = 6 + 8 + 5 = 19
      - onehot6: [global,forklift,operator,pallet,cargo,person]
      - geom8: [xc,yc,w,h,conf,area,aspect,1]  (마지막 1은 bias성 상수)
      - counts5: [cnt_f,cnt_o,cnt_p,cnt_c,cnt_person] (global instance에만 들어감, /10 clip)
    """
    # type별 리스트
    typed: Dict[int, List[Det]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for d in dets:
        tid = det_type_id(d, cls_sets)
        if tid is None:
            continue
        typed[tid].append(d)

    # conf 내림차순
    for k in typed:
        typed[k].sort(key=lambda z: z.conf, reverse=True)

    # forklift/operator는 top1만(없어도 진행 가능 옵션)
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
            # global 인스턴스 등
            geom[:] = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], np.float32)

        cnt = np.zeros((5,), np.float32)
        if counts5 is not None:
            cnt[:] = counts5.astype(np.float32)

        return np.concatenate([onehot, geom, cnt], axis=0).astype(np.float32)

    # global instance (선택)
    if int(add_global_instance) > 0:
        # counts: clip 0..10 then /10
        c_f = min(len(typed[1]), 10) / 10.0
        c_o = min(len(typed[2]), 10) / 10.0
        c_p = min(len(typed[3]), 10) / 10.0
        c_c = min(len(typed[4]), 10) / 10.0
        c_pe = min(len(typed[5]), 10) / 10.0
        counts5 = np.array([c_f, c_o, c_p, c_c, c_pe], np.float32)
        insts.append(make_inst(0, None, counts5=counts5))

    # object instances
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
    mask = np.ones((X.shape[0],), np.uint8)
    return X, mask


def pad_bags(bags: List[np.ndarray], masks: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    if len(bags) == 0:
        return np.zeros((0, 1, 19), np.float32), np.zeros((0, 1), np.uint8)

    max_k = max(b.shape[0] for b in bags)
    D = bags[0].shape[1]
    N = len(bags)

    X = np.zeros((N, max_k, D), np.float32)
    M = np.zeros((N, max_k), np.uint8)
    for i, (b, m) in enumerate(zip(bags, masks)):
        k = b.shape[0]
        X[i, :k, :] = b
        M[i, :k] = m
    return X, M


# ----------------------------
# build npz
# ----------------------------
def build_npz_split(
    split_name: str,
    img_paths: List[Path],
    label_map: Dict[str, int],
    view_prefix: str,
    model: YOLO,
    names_by_id: Dict[int, str],
    cls_sets: Dict[str, List[str]],
    args: argparse.Namespace,
    out_npz: Path,
    out_view_list: Path,
) -> Dict[str, Any]:
    """
    split에서:
      - raw 2/3만 feature+label 생성 (MLP 학습용)
      - raw 1(view)는 별도 리스트로만 저장 (최종 라벨 1 bypass용)
      - raw 0/기타는 무시
    라벨 인코딩(MLP 2-class):
      - raw 2 -> y2 = 0
      - raw 3 -> y2 = 1
    """
    ensure_dir(out_npz.parent)
    ensure_dir(out_view_list.parent)

    used_bags: List[np.ndarray] = []
    used_masks: List[np.ndarray] = []
    used_y: List[int] = []
    used_names: List[str] = []

    view_names: List[str] = []

    raw_counts: Dict[int, int] = {}
    used_counts: Dict[int, int] = {0: 0, 1: 0}  # y2 counts

    no_label = 0
    dropped_no_feature = 0

    for p in img_paths:
        fname = p.name
        raw = label_map.get(fname, None)
        if raw is None:
            no_label += 1
            continue

        raw_counts[raw] = raw_counts.get(raw, 0) + 1

        if is_view_file(fname, raw, view_prefix):
            # view는 MLP에 넣지 않고 따로 보관
            view_names.append(fname)
            continue

        # raw 2/3만 사용
        if raw not in (2, 3):
            continue

        # YOLO inference
        r = yolo_predict_one(model, p, args.imgsz, args.conf, args.iou, args.device)
        dets, _, _ = extract_dets(r, model, names_by_id, args.feat_min_conf)

        bag, mask = build_bag_feature(
            dets=dets,
            cls_sets=cls_sets,
            topk_pallet=args.topk_pallet,
            topk_cargo=args.topk_cargo,
            topk_person=args.topk_person,
            add_global_instance=args.add_global_instance,
            allow_no_forklift=args.allow_no_forklift,
        )
        if bag.shape[0] == 0:
            dropped_no_feature += 1
            continue

        y2 = 0 if raw == 2 else 1
        used_bags.append(bag)
        used_masks.append(mask)
        used_y.append(y2)
        used_names.append(fname)
        used_counts[y2] += 1

    X, M = pad_bags(used_bags, used_masks)
    y = np.array(used_y, np.int64)
    names_arr = np.array(used_names, dtype=object)

    np.savez_compressed(out_npz, X=X, M=M, y=y, names=names_arr)

    out_view_list.write_text("\n".join(view_names) + ("\n" if len(view_names) > 0 else ""), encoding="utf-8")

    summary = {
        "split": split_name,
        "total_images": len(img_paths),
        "no_label": no_label,
        "raw_counts": raw_counts,
        "view_count": len(view_names),
        "used_mlp_samples": int(len(used_y)),
        "used_y2_counts": used_counts,
        "dropped_no_feature": dropped_no_feature,
        "npz": str(out_npz),
        "view_list": str(out_view_list),
    }
    return summary


# ----------------------------
# MIL-MLP
# ----------------------------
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
        """
        X: (B,K,D)
        M: (B,K) {0,1}
        """
        B, K, D = X.shape
        h = self.inst_mlp(X.view(B * K, D)).view(B, K, -1)  # (B,K,H)

        # mask padding: 매우 작은 값으로
        mask = (M > 0).unsqueeze(-1)  # (B,K,1)
        neg_inf = torch.tensor(-1e9, device=X.device, dtype=h.dtype)
        h_masked = torch.where(mask, h, neg_inf)

        # max pooling
        pooled, _ = h_masked.max(dim=1)  # (B,H)
        logits = self.head(pooled)
        return logits


def load_npz(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(str(npz_path), allow_pickle=True)
    X = z["X"].astype(np.float32)
    M = z["M"].astype(np.uint8)
    y = z["y"].astype(np.int64)
    names = z["names"]
    return X, M, y, names


def iter_minibatches(N: int, batch: int, shuffle: bool = True) -> List[np.ndarray]:
    idx = np.arange(N)
    if shuffle:
        np.random.shuffle(idx)
    batches: List[np.ndarray] = []
    for i in range(0, N, batch):
        batches.append(idx[i:i + batch])
    return batches


@torch.no_grad()
def eval_model(model: MILMLP, X: np.ndarray, M: np.ndarray, y: np.ndarray, device: torch.device) -> Dict[str, Any]:
    model.eval()
    N = X.shape[0]
    all_pred: List[int] = []
    all_prob: List[float] = []
    for idx in iter_minibatches(N, batch=256, shuffle=False):
        xb = torch.from_numpy(X[idx]).to(device)
        mb = torch.from_numpy(M[idx]).to(device)
        logits = model(xb, mb)
        prob = torch.softmax(logits, dim=-1).detach().cpu().numpy()  # (B,2)
        pred = prob.argmax(axis=1).astype(int)
        all_pred.extend(pred.tolist())
        all_prob.extend(prob.max(axis=1).tolist())

    pred = np.array(all_pred, np.int64)
    # confusion 2x2
    cm = np.zeros((2, 2), np.int64)
    for gt, pr in zip(y, pred):
        cm[int(gt), int(pr)] += 1

    def f1_for(c: int) -> Tuple[float, float, float]:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        return float(prec), float(rec), float(f1)

    p0, r0, f0 = f1_for(0)
    p1, r1, f1v = f1_for(1)
    macro = (f0 + f1v) / 2.0

    return {
        "confusion_2x2": cm,
        "per_class": {
            "r2(0)": {"precision": p0, "recall": r0, "f1": f0},
            "r3(1)": {"precision": p1, "recall": r1, "f1": f1v},
        },
        "macro_f1_2class": float(macro),
        "pred_maxprob": np.array(all_prob, np.float32),
        "pred_y2": pred,
    }


def train_mil_mlp(
    train_npz: Path,
    val_npz: Path,
    out_root: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    Xtr, Mtr, ytr, ntr = load_npz(train_npz)
    Xva, Mva, yva, nva = load_npz(val_npz)

    if Xtr.shape[0] == 0 or Xva.shape[0] == 0:
        raise RuntimeError(f"npz empty: train={Xtr.shape[0]} val={Xva.shape[0]}")

    in_dim = Xtr.shape[-1]
    hidden = [int(x) for x in str(args.hidden).split(",") if str(x).strip()]
    device = torch.device("cpu") if str(args.device).lower() == "cpu" else torch.device("cuda:0")
    model = MILMLP(in_dim=in_dim, hidden=hidden, dropout=args.dropout, num_classes=2).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ckpt_dir = out_root / "checkpoints"
    ensure_dir(ckpt_dir)

    best = {"epoch": -1, "macro_f1_2class": -1.0}
    best_path = ckpt_dir / "best_mil_mlp.pt"
    last_path = ckpt_dir / "last_mil_mlp.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        batches = iter_minibatches(Xtr.shape[0], args.mlp_batch, shuffle=True)
        total_loss = 0.0
        total_n = 0

        for idx in batches:
            xb = torch.from_numpy(Xtr[idx]).to(device)
            mb = torch.from_numpy(Mtr[idx]).to(device)
            yb = torch.from_numpy(ytr[idx]).to(device)

            logits = model(xb, mb)
            loss = F.cross_entropy(logits, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            total_loss += float(loss.item()) * int(len(idx))
            total_n += int(len(idx))

        tr_loss = total_loss / max(1, total_n)

        # eval
        ev = eval_model(model, Xva, Mva, yva, device)
        va_macro = float(ev["macro_f1_2class"])

        # log
        print(f"\n[EPOCH {ep:03d}/{args.epochs}] train_loss={tr_loss:.4f} macro_f1_2class={va_macro:.4f}")
        print("[VAL CONFUSION 2x2] rows=GT cols=Pred (0=r2,1=r3)")
        print(ev["confusion_2x2"])
        print("[VAL F1 2class] per_class:", ev["per_class"])

        # save
        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "in_dim": in_dim,
                "hidden": hidden,
                "dropout": args.dropout,
                "args": vars(args),
                "best": best,
            },
            last_path,
        )

        if va_macro > best["macro_f1_2class"]:
            best = {"epoch": ep, "macro_f1_2class": va_macro}
            torch.save(
                {
                    "epoch": ep,
                    "model": model.state_dict(),
                    "in_dim": in_dim,
                    "hidden": hidden,
                    "dropout": args.dropout,
                    "args": vars(args),
                    "best": best,
                },
                best_path,
            )
            print(f"[SAVE] best -> {best_path} (macro_f1_2class={va_macro:.4f})")

    return {
        "best": best,
        "best_path": str(best_path),
        "last_path": str(last_path),
    }


# ----------------------------
# final label apply (view + thr->bg)
# ----------------------------
def apply_final_label(y2_pred: np.ndarray, maxprob: np.ndarray, names: np.ndarray, view_list: List[str], thr: float) -> Dict[str, int]:
    """
    최종 라벨:
      0 = bg (maxprob<thr)
      1 = view (view_list에 있거나 raw=1이었던 것)
      2 = r2
      3 = r3
    여기서는 NPZ에 들어간 샘플들(=raw 2/3만) 기준으로:
      - maxprob<thr -> 0
      - else y2=0 -> 2, y2=1 -> 3
    """
    view_set = set(view_list)
    out: Dict[str, int] = {}

    for nm, pr2, mp in zip(names.tolist(), y2_pred.tolist(), maxprob.tolist()):
        fname = Path(str(nm)).name
        if fname in view_set:
            out[fname] = 1
            continue
        if float(mp) < float(thr):
            out[fname] = 0
        else:
            out[fname] = 2 if int(pr2) == 0 else 3
    return out


def read_list(path: Path) -> List[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return [x.strip() for x in lines if x.strip()]


# ----------------------------
# sanity check helpers
# ----------------------------
def sanity_check_feature_nonzero(npz_path: Path, k: int = 10):
    X, M, y, names = load_npz(npz_path)
    N = X.shape[0]
    print(f"[SANITY] {npz_path} N={N} Kmax={X.shape[1]} D={X.shape[2]}")
    if N == 0:
        return
    idx = np.random.choice(N, size=min(k, N), replace=False)
    for i in idx:
        nz = int(np.count_nonzero(X[i]))
        valid = int(M[i].sum())
        print(f"  - {Path(str(names[i])).name}  y2={int(y[i])}  valid_inst={valid}  nonzero={nz}")


# ----------------------------
# main
# ----------------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    data_yaml = Path(args.data_yaml)
    data, base_dir, names_by_id = load_data_yaml(data_yaml)

    # splits
    train_imgs = _load_images_from_source(base_dir, data.get("train"))
    val_imgs = _load_images_from_source(base_dir, data.get("val"))

    if len(train_imgs) == 0 or len(val_imgs) == 0:
        raise RuntimeError(f"empty split: train={len(train_imgs)} val={len(val_imgs)} base_dir={base_dir}")

    # labels
    label_map = read_action_index(Path(args.action_index))

    # cls sets
    cls_sets = {
        "forklift": parse_csv_list(args.cls_forklift),
        "operator": parse_csv_list(args.cls_operator),
        "pallet": parse_csv_list(args.cls_pallet),
        "cargo": parse_csv_list(args.cls_cargo),
        "person": parse_csv_list(args.cls_person),
    }
    print("\n[CLS_NAME SETS]")
    for k, v in cls_sets.items():
        print(f"- {k:8s}: {v}")

    # out paths
    out_root = Path(args.out_dir) / args.name
    feat_dir = out_root / "features"
    ensure_dir(feat_dir)

    train_npz = feat_dir / "train" / "features_mlp_r23.npz"
    val_npz = feat_dir / "val" / "features_mlp_r23.npz"
    train_view = feat_dir / "train" / "view_list.txt"
    val_view = feat_dir / "val" / "view_list.txt"

    # model
    model = YOLO(args.weights)

    # 1) build
    if args.mode in ("all", "build", "check"):
        print("\n[BUILD NPZ] train (r2/r3 only; view bypass)")
        tr_sum = build_npz_split(
            split_name="train",
            img_paths=train_imgs,
            label_map=label_map,
            view_prefix=args.skip_view_prefix,
            model=model,
            names_by_id=names_by_id,
            cls_sets=cls_sets,
            args=args,
            out_npz=train_npz,
            out_view_list=train_view,
        )
        print(json.dumps(tr_sum, indent=2, ensure_ascii=False))

        print("\n[BUILD NPZ] val (r2/r3 only; view bypass)")
        va_sum = build_npz_split(
            split_name="val",
            img_paths=val_imgs,
            label_map=label_map,
            view_prefix=args.skip_view_prefix,
            model=model,
            names_by_id=names_by_id,
            cls_sets=cls_sets,
            args=args,
            out_npz=val_npz,
            out_view_list=val_view,
        )
        print(json.dumps(va_sum, indent=2, ensure_ascii=False))

        # 핵심 경고: feature가 전부 0이면 100% names 매핑 문제
        sanity_check_feature_nonzero(train_npz, k=8)
        sanity_check_feature_nonzero(val_npz, k=8)

        if args.mode == "build":
            print("\n[DONE] build only")
            return

    # 2) train
    train_result: Optional[Dict[str, Any]] = None
    if args.mode in ("all", "train"):
        print("\n[TRAIN] MIL-MLP (2-class: r2 vs r3)")
        train_result = train_mil_mlp(train_npz, val_npz, out_root, args)
        print("\n[TRAIN DONE]")
        print(train_result)

        if args.mode == "train":
            return

    # 3) check / export final labels on val
    if args.mode in ("all", "check"):
        # load best ckpt
        best_ckpt = out_root / "checkpoints" / "best_mil_mlp.pt"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"best ckpt not found: {best_ckpt}")

        ck = torch.load(best_ckpt, map_location="cpu")
        in_dim = int(ck["in_dim"])
        hidden = list(map(int, ck["hidden"]))
        dropout = float(ck["dropout"])
        device = torch.device("cpu") if str(args.device).lower() == "cpu" else torch.device("cuda:0")

        model_mlp = MILMLP(in_dim=in_dim, hidden=hidden, dropout=dropout, num_classes=2).to(device)
        model_mlp.load_state_dict(ck["model"], strict=True)

        Xva, Mva, yva, nva = load_npz(val_npz)
        ev = eval_model(model_mlp, Xva, Mva, yva, device)

        print("\n[VAL EVAL 2-class ONLY]")
        print("[CONFUSION 2x2] rows=GT cols=Pred (0=r2,1=r3)")
        print(ev["confusion_2x2"])
        print("[F1] per_class:", ev["per_class"])
        print(f"[macro_f1_2class]={ev['macro_f1_2class']:.4f}")

        # threshold bg 적용해보면 val에서 몇 개가 bg로 떨어지는지(참고용)
        maxprob = ev["pred_maxprob"]
        cover = float((maxprob >= float(args.prob_bg_thr)).mean() * 100.0)
        print(f"[THR CHECK] prob_bg_thr={args.prob_bg_thr:.3f}  coverage(kept as r2/r3)={cover:.1f}%  dropped_as_bg={(100.0-cover):.1f}%")

        if args.export_val_pred_txt:
            view_list = read_list(val_view)
            final_map = apply_final_label(
                y2_pred=ev["pred_y2"],
                maxprob=ev["pred_maxprob"],
                names=nva,
                view_list=view_list,
                thr=float(args.prob_bg_thr),
            )
            out_txt = out_root / f"val_final_pred_thr{args.prob_bg_thr:.2f}.txt"
            lines = [f"{k}\t{v}" for k, v in sorted(final_map.items())]
            out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"[EXPORT] val final labels -> {out_txt}")

    print("\n[DONE]")
    print(f"- out_root  : {out_root}")
    print(f"- train_npz : {train_npz}")
    print(f"- val_npz   : {val_npz}")
    print(f"- best_ckpt : {out_root / 'checkpoints' / 'best_mil_mlp.pt'}")


if __name__ == "__main__":
    main()
