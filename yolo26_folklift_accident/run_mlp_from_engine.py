#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from ultralytics import YOLO

from mlp_features import FeatureConfig, build_instances_from_detections

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
RISK_RE = re.compile(r"risk[_-]?(\d+)", re.IGNORECASE)


# -------------------------
# data.yaml loader (same idea)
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


def load_data_yaml(data_path: Path) -> Tuple[Dict[str, Any], Path]:
    data_path = data_path.expanduser().resolve()
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    base_dir = data_path.parent
    if isinstance(data, dict) and data.get("path"):
        base_dir = _resolve_path(base_dir, str(data["path"]))
    return data, base_dir


# -------------------------
# action_index.txt GT
# -------------------------
def load_action_index_txt(path: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 2:
            continue
        risk_tok, img_path = parts[0], parts[1]
        m = RISK_RE.search(risk_tok)
        if not m:
            continue
        label_raw = int(m.group(1))  # 1..3
        out[Path(img_path).name] = label_raw
    return out


# -------------------------
# MLP
# -------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: List[int], out_dim: int, dropout: float):
        super().__init__()
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(inplace=True), nn.Dropout(p=dropout)]
            d = h
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _is_state_dict(d: Any) -> bool:
    # state_dict면 보통 str->Tensor 파라미터들이 대부분임
    if not isinstance(d, dict) or not d:
        return False
    tensor_cnt = 0
    for k, v in d.items():
        if isinstance(k, str) and torch.is_tensor(v):
            tensor_cnt += 1
    return tensor_cnt >= max(2, int(len(d) * 0.5))


def _recursive_find_state_dict(obj: Any, path: str = "") -> List[Tuple[str, Dict[str, torch.Tensor]]]:
    found: List[Tuple[str, Dict[str, torch.Tensor]]] = []

    if isinstance(obj, nn.Module):
        sd = obj.state_dict()
        if _is_state_dict(sd):
            found.append((path or "<module>", sd))
        return found

    if isinstance(obj, dict):
        # 현재 dict 자체가 state_dict인지
        if _is_state_dict(obj):
            found.append((path or "<root>", obj))  # type: ignore
            return found

        # 하위 탐색
        for k, v in obj.items():
            k_str = str(k)
            sub_path = f"{path}.{k_str}" if path else k_str
            found.extend(_recursive_find_state_dict(v, sub_path))
        return found

    # list/tuple 같은 경우도 탐색
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            sub_path = f"{path}[{i}]"
            found.extend(_recursive_find_state_dict(v, sub_path))
    return found


def _extract_by_keypath(ckpt: Any, keypath: str) -> Any:
    """
    keypath 예: "mil.model_state_dict" / "state_dict" / "model"
    """
    cur = ckpt
    for part in keypath.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(f"mlp_key path not found: {keypath} (stuck at '{part}')")
    return cur


def load_mlp(
    ckpt_path: Path,
    in_dim: int,
    hidden: List[int],
    out_dim: int,
    dropout: float,
    device: str,
    mlp_key: str = "",
) -> nn.Module:
    model = MLP(in_dim=in_dim, hidden=hidden, out_dim=out_dim, dropout=dropout).to(device)

    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    # 1) mlp_key가 지정되면 그 경로에서 먼저 꺼냄
    if mlp_key:
        target = _extract_by_keypath(ckpt, mlp_key)
        if isinstance(target, nn.Module):
            state = target.state_dict()
        elif isinstance(target, dict) and _is_state_dict(target):
            state = target
        else:
            # target이 dict인데 그 안에 state_dict 있을 수도 있으니 재귀 탐색
            cands = _recursive_find_state_dict(target, mlp_key)
            if not cands:
                raise RuntimeError(f"mlp_key='{mlp_key}' resolved but no state_dict inside.")
            # 가장 큰 state_dict 선택
            cands.sort(key=lambda x: len(x[1]), reverse=True)
            state = cands[0][1]
    else:
        # 2) 흔한 키 우선
        state: Optional[Dict[str, torch.Tensor]] = None
        if isinstance(ckpt, nn.Module):
            state = ckpt.state_dict()
        elif isinstance(ckpt, dict):
            common = [
                "state_dict",
                "model_state_dict",
                "net_state_dict",
                "mlp_state_dict",
                "classifier_state_dict",
                "model",
                "net",
                "mlp",
                "classifier",
            ]
            for k in common:
                if k in ckpt:
                    v = ckpt[k]
                    if isinstance(v, nn.Module):
                        state = v.state_dict()
                        break
                    if isinstance(v, dict) and _is_state_dict(v):
                        state = v
                        break

            # 3) 그래도 없으면 재귀 탐색(가장 큰 state_dict 선택)
            if state is None:
                cands = _recursive_find_state_dict(ckpt)
                if cands:
                    cands.sort(key=lambda x: len(x[1]), reverse=True)
                    best_path, best_sd = cands[0]
                    print(f"[CKPT] auto-picked state_dict at: {best_path} (keys={len(best_sd)})")
                    state = best_sd

        if state is None:
            # 디버깅 정보 같이 던져줌
            if isinstance(ckpt, dict):
                print(f"[CKPT] top-level keys: {list(ckpt.keys())[:50]}")
            raise RuntimeError(f"Cannot find state_dict in ckpt: {ckpt_path}")

    # prefix 제거 + 로드
    fixed = {}
    for k, v in state.items():
        nk = k
        for pref in ["module.", "net.", "model."]:
            if nk.startswith(pref):
                nk = nk[len(pref):]
        fixed[nk] = v

    missing, unexpected = model.load_state_dict(fixed, strict=False)
    if missing:
        print(f"[WARN] missing keys: {missing[:20]}{'...' if len(missing) > 20 else ''}")
    if unexpected:
        print(f"[WARN] unexpected keys: {unexpected[:20]}{'...' if len(unexpected) > 20 else ''}")

    model.eval()
    return model


# -------------------------
# metrics
# -------------------------
def confusion_matrix(num_classes: int, gts: List[int], preds: List[int]) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for y, p in zip(gts, preds):
        if 0 <= y < num_classes and 0 <= p < num_classes:
            cm[y, p] += 1
    return cm


def prf_from_cm(cm: np.ndarray, cls: int) -> Tuple[float, float, float]:
    tp = float(cm[cls, cls])
    fp = float(cm[:, cls].sum() - tp)
    fn = float(cm[cls, :].sum() - tp)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


# -------------------------
# YOLO(.engine) -> dets
# -------------------------
def yolo_predict_to_dets(model: YOLO, img_path: Path, conf: float, device: str) -> Tuple[List[Dict[str, Any]], Tuple[int, int]]:
    im = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if im is None:
        return [], (0, 0)
    h, w = im.shape[:2]

    # ultralytics predict
    res = model.predict(
        source=im,
        conf=conf,
        device=device,
        verbose=False,
    )[0]

    dets: List[Dict[str, Any]] = []
    if res.boxes is None:
        return dets, (w, h)

    xyxy = res.boxes.xyxy.detach().cpu().numpy() if hasattr(res.boxes.xyxy, "detach") else res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.detach().cpu().numpy()
    clss = res.boxes.cls.detach().cpu().numpy()

    for box, cf, ci in zip(xyxy, confs, clss):
        x1, y1, x2, y2 = map(float, box.tolist())
        dets.append({"cls_id": int(ci), "conf": float(cf), "xyxy": [x1, y1, x2, y2]})

    return dets, (w, h)


def aggregate_instance_probs(
    probs: np.ndarray,  # (K, C)
    agg: str = "max"
) -> np.ndarray:  # (C,)
    if probs.size == 0:
        return np.zeros((probs.shape[1],), dtype=np.float32)
    if agg == "max":
        return probs.max(axis=0)
    if agg == "mean":
        return probs.mean(axis=0)
    if agg == "logsumexp":
        x = probs
        m = x.max(axis=0, keepdims=True)
        return (m + np.log(np.exp(x - m).sum(axis=0, keepdims=True))).squeeze(0)
    raise ValueError(f"unknown agg: {agg}")


# -------------------------
# main
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--engine", type=str, default="/workspace/weights/best_fp16.engine", help="YOLO TensorRT engine path (.engine)")
    p.add_argument("--data_yaml", type=str, default="/workspace/forklift_dataset/data.yaml", help="YOLO data.yaml")
    p.add_argument("--split", type=str, default="all", choices=["train", "val", "test", "all"])

    p.add_argument("--mlp_ckpt", type=str, default="/workspace/mlp_mil_runs/best_mil_mlp.pt", help="MLP checkpoint (.pt)")
    p.add_argument("--mlp_in_dim", type=int, default=150)
    p.add_argument("--mlp_hidden", type=str, default="256,128")
    p.add_argument("--mlp_dropout", type=float, default=0.1)
    p.add_argument("--mlp_out_dim", type=int, default=4, help="(0:bg,1:r1,2:r2,3:r3)")

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--yolo_conf", type=float, default=0.25)

    # feature cfg
    p.add_argument("--feat_min_conf", type=float, default=0.25)
    p.add_argument("--topk_pallet", type=int, default=2)
    p.add_argument("--topk_cargo", type=int, default=2)
    p.add_argument("--topk_person", type=int, default=2)
    p.add_argument("--add_global_instance", type=int, default=1)
    p.add_argument("--allow_no_forklift", type=int, default=1)

    # eval (optional)
    p.add_argument("--action_index", type=str, default="/workspace/action_index.txt", help="action_index.txt (optional)")
    p.add_argument("--zero_index_gt", type=int, default=0, help="1이면 GT risk1~3을 1~3 그대로, 0:bg 추가 안함. (여기선 1~3 유지)")

    # aggregation
    p.add_argument("--agg", type=str, default="max", choices=["max", "mean", "logsumexp"])

    # debug
    p.add_argument("--max_images", type=int, default=0, help="0이면 전체, >0이면 상위 N개만")

    return p.parse_args()


def main():
    args = parse_args()

    # load image list
    data, base_dir = load_data_yaml(Path(args.data_yaml))
    if args.split == "all":
        splits = [s for s in ["train", "val", "test"] if s in data]
    else:
        splits = [args.split]

    images: List[Path] = []
    for sp in splits:
        images.extend(_load_images_from_source(base_dir, data.get(sp)))

    if args.max_images > 0:
        images = images[: args.max_images]

    print("[LOAD]")
    print(f"- engine   : {args.engine}")
    print(f"- data_yaml : {args.data_yaml}")
    print(f"- splits   : {splits}")
    print(f"- images_total : {len(images)}")

    # load YOLO engine
    yolo = YOLO(args.engine)

    # feature config
    fcfg = FeatureConfig(
        min_conf=float(args.feat_min_conf),
        topk_pallet=int(args.topk_pallet),
        topk_cargo=int(args.topk_cargo),
        topk_person=int(args.topk_person),
        add_global_instance=int(args.add_global_instance),
        allow_no_forklift=int(args.allow_no_forklift),
    )

    # load MLP
    hidden = [int(x) for x in str(args.mlp_hidden).split(",") if x.strip()]
    mlp = load_mlp(Path(args.mlp_ckpt), in_dim=args.mlp_in_dim, hidden=hidden, out_dim=args.mlp_out_dim, dropout=float(args.mlp_dropout), device=args.device)

    # GT (optional)
    gt_map: Dict[str, int] = {}
    if args.action_index:
        gt_map = load_action_index_txt(Path(args.action_index).expanduser().resolve())
        print(f"- action_index : {args.action_index} (labels={len(gt_map)})")

    gts: List[int] = []
    preds: List[int] = []

    # debug counts of detected cls_id
    det_cls_hist = np.zeros((16,), dtype=np.int64)

    used = 0
    skipped_no_gt = 0
    skipped_imread = 0
    skipped_no_instance = 0

    for img_path in images:
        dets, (w, h) = yolo_predict_to_dets(yolo, img_path, conf=float(args.yolo_conf), device=args.device)
        if w == 0 or h == 0:
            skipped_imread += 1
            continue

        for d in dets:
            ci = int(d["cls_id"])
            if 0 <= ci < len(det_cls_hist):
                det_cls_hist[ci] += 1

        instances, frame_dbg = build_instances_from_detections(dets, w=w, h=h, cfg=fcfg)
        if not instances:
            skipped_no_instance += 1
            continue

        # instance features -> mlp -> probs
        X = np.asarray([inst["feature"] for inst in instances], dtype=np.float32)  # (K,150)
        with torch.no_grad():
            xt = torch.from_numpy(X).to(args.device)
            logits = mlp(xt).float().detach().cpu().numpy()  # (K,C)

        # softmax
        ex = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = ex / (ex.sum(axis=1, keepdims=True) + 1e-9)

        frame_prob = aggregate_instance_probs(probs, agg=args.agg)  # (C,)
        pred = int(frame_prob.argmax())

        # if no GT, just print lightweight debug
        if gt_map:
            name = img_path.name
            if name not in gt_map:
                skipped_no_gt += 1
                continue
            gt_raw = int(gt_map[name])  # 1..3
            gt = gt_raw  # keep 1..3 (0:bg 없음인 데이터면 그냥 1..3로 평가)
            gts.append(gt)
            preds.append(pred)
        else:
            # no GT: just count usage
            pass

        used += 1

    print("\n[DETECTION CLS HIST] (counts over all boxes kept by yolo_conf)")
    for i, c in enumerate(det_cls_hist.tolist()):
        if c > 0:
            print(f"- cls_id={i}: {c}")

    print("\n[RESULT]")
    print(f"- used               : {used}")
    print(f"- skipped_imread     : {skipped_imread}")
    print(f"- skipped_no_instance: {skipped_no_instance}")
    print(f"- skipped_no_gt      : {skipped_no_gt}")

    if gt_map and gts:
        # NOTE: 여기선 cm을 (0:bg,1:r1,2:r2,3:r3)로 가정하지만
        # GT가 1..3만 있으면 row0은 0일 것.
        cm = confusion_matrix(num_classes=4, gts=gts, preds=preds)

        print("\n==================== [CONFUSION] rows=GT cols=Pred (0:bg,1:r1,2:r2,3:r3) ====================")
        print(cm)

        print("\n==================== [F1 (top1) per class] ====================")
        for cls, name in [(1, "risk1"), (2, "risk2"), (3, "risk3")]:
            p, r, f1 = prf_from_cm(cm, cls)
            sup = int(cm[cls, :].sum())
            print(f"{name}: P={p:.4f} R={r:.4f} F1={f1:.4f} (support={sup})")


if __name__ == "__main__":
    main()
