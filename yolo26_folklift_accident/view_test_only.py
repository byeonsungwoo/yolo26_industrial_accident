#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIEW_RE = re.compile(r"^(view)(\d+)_", re.IGNORECASE)
RISK_RE = re.compile(r"risk[_-]?(\d+)", re.IGNORECASE)


# -------------------------
# data.yaml loader (same style as your code)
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
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    base_dir = data_path.parent
    if isinstance(data, dict) and data.get("path"):
        base_dir = _resolve_path(base_dir, str(data["path"]))
    return data, base_dir


def collect_images(source: str) -> List[Path]:
    s = Path(source)
    if s.exists() and s.is_file() and s.suffix.lower() in IMG_EXTS:
        return [s]
    if s.exists() and s.is_dir():
        return sorted([p for p in s.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])

    # glob pattern
    parent = Path(source).parent
    pattern = Path(source).name
    if parent.exists():
        return sorted([p for p in parent.glob(pattern) if p.is_file() and p.suffix.lower() in IMG_EXTS])
    return []


# -------------------------
# GT loader (action_index.txt)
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
    """
    return: viewN -> poly_norm [(x/W,y/H) ...] (>=3 points, usually 4)
    XML에는 view1~6 각 1장만 있어도 템플릿으로 쓰면 됨.
    """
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

        # 보통 4점. 혹시 더 많아도 앞의 4점만 사용(원하면 수정 가능)
        if len(pts_all) >= 4:
            pts = pts_all[:4]
        else:
            pts = pts_all[:]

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
# draw
# -------------------------
def draw_poly(im: np.ndarray, poly: List[Tuple[float, float]]) -> None:
    pts = np.array(poly, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(im, [pts], isClosed=True, color=(0, 255, 255), thickness=3)


def draw_person_box(im: np.ndarray, xyxy: Tuple[float, float, float, float], inside: bool) -> None:
    x1, y1, x2, y2 = map(int, xyxy)
    color = (0, 255, 0) if inside else (0, 0, 255)
    cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)


def draw_point(im: np.ndarray, pt: Tuple[float, float], inside: bool) -> None:
    x, y = int(pt[0]), int(pt[1])
    color = (0, 255, 0) if inside else (0, 0, 255)
    cv2.circle(im, (x, y), 4, color, -1)


# -------------------------
# metrics
# -------------------------
def safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0


def f1_pr(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = safe_div(tp, tp + fp)
    r = safe_div(tp, tp + fn)
    f1 = safe_div(2 * p * r, p + r) if (p + r) > 0 else 0.0
    return p, r, f1


# -------------------------
# main
# -------------------------
def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--engine", type=str, required=True, help="TensorRT engine (*.engine)")
    p.add_argument("--xml", type=str, required=True, help="CVAT xml (view 템플릿)")
    p.add_argument("--action_index", type=str, required=True, help="action_index.txt (GT risk_0~3)")
    p.add_argument("--data_yaml", type=str, default="", help="data.yaml (images 로딩용)")
    p.add_argument("--split", type=str, default="all", choices=["train", "val", "test", "all"])

    # data_yaml 대신 직접 이미지 넣고 싶으면 사용 (data_yaml 무시)
    p.add_argument("--images", type=str, default="", help="dir/file/glob (예: /workspace/images or /workspace/*.jpg)")

    # YOLO infer params
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--yolo_conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)

    # view rule params
    p.add_argument("--person_cls_ids", type=str, default="0", help="comma list (기본: 0=person)")
    p.add_argument("--min_person_conf", type=float, default=0.25)
    p.add_argument("--foot_margin", type=float, default=0.05)
    p.add_argument("--risk1_thr", type=float, default=0.0, help="score > thr => risk1")

    # misc
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--limit", type=int, default=0, help="0이면 전체, 아니면 최대 N장")
    p.add_argument("--save_vis", type=int, default=0, help="1이면 폴리곤+박스 시각화 저장")
    p.add_argument("--out_dir", type=str, default="./view_eval_out")
    p.add_argument("--debug_n", type=int, default=10, help="처음 N장 상세 로그 출력")
    return p.parse_args()


def parse_int_set(s: str) -> set:
    out = set()
    for tok in str(s).split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.add(int(tok))
    return out


def main():
    args = parse_args()

    engine = Path(args.engine).expanduser().resolve()
    xml_path = Path(args.xml).expanduser().resolve()
    action_index = Path(args.action_index).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not engine.exists():
        raise FileNotFoundError(f"engine not found: {engine}")
    if not xml_path.exists():
        raise FileNotFoundError(f"xml not found: {xml_path}")
    if not action_index.exists():
        raise FileNotFoundError(f"action_index not found: {action_index}")

    person_ids = parse_int_set(args.person_cls_ids)

    # 1) load templates
    templates = load_view_templates_from_cvat_xml(xml_path)
    if not templates:
        raise RuntimeError("XML에서 view 템플릿을 못 읽었어. label=line_point / viewN_ 파일명 확인.")
    print("\n[LOAD]")
    print(f"- xml              : {xml_path}")
    print(f"- templates_loaded : {sorted(list(templates.keys()))}")

    # 2) load GT
    gt_map = load_action_index(action_index)
    if not gt_map:
        raise RuntimeError("action_index에서 GT를 못 읽었어.")
    print(f"- action_index     : {action_index} (labels={len(gt_map)})")

    # 3) load images
    images: List[Path] = []
    if args.images.strip():
        images = collect_images(args.images.strip())
    else:
        if not args.data_yaml.strip():
            raise RuntimeError("data_yaml 또는 images 둘 중 하나는 지정해야 함.")
        data_yaml = Path(args.data_yaml).expanduser().resolve()
        data, base_dir = load_data_yaml(data_yaml)

        splits = ["train", "val", "test"] if args.split == "all" else [args.split]
        for sp in splits:
            imgs = _load_images_from_source(base_dir, data.get(sp))
            images.extend(imgs)

        # unique
        images = list(dict.fromkeys(images))

    if args.limit and args.limit > 0:
        images = images[: int(args.limit)]

    # 4) filter view images & template existence
    view_images: List[Tuple[Path, int]] = []
    skipped_no_view_prefix = 0
    skipped_no_template = 0
    skipped_no_gt = 0

    for p in images:
        vn = extract_viewN(p.name)
        if vn is None:
            skipped_no_view_prefix += 1
            continue
        if vn not in templates:
            skipped_no_template += 1
            continue
        if p.name not in gt_map:
            skipped_no_gt += 1
            continue
        view_images.append((p, vn))

    print(f"- images_total     : {len(images)}")
    print(f"- view_images      : {len(view_images)}")
    print(f"- skipped_no_viewN_: {skipped_no_view_prefix} (파일명이 viewN_로 시작 안함)")
    print(f"- skipped_no_tpl   : {skipped_no_template} (XML에 해당 view 템플릿 없음)")
    print(f"- skipped_no_gt    : {skipped_no_gt} (action_index에 없음)")

    if len(view_images) == 0:
        raise RuntimeError("view 이미지가 0장이야. data_yaml/images 경로 or 파일명(viewN_) 확인.")

    # 5) load model
    print("\nLoading TensorRT engine for inference...")
    model = YOLO(str(engine), task="detect")

    # warmup
    warmup_n = min(int(args.warmup), len(view_images))
    for i in range(warmup_n):
        _ = model.predict(
            source=str(view_images[i][0]),
            imgsz=int(args.imgsz),
            conf=float(args.yolo_conf),
            iou=float(args.iou),
            batch=1,
            verbose=False,
        )

    # 6) eval loop
    # binary: risk1(1) vs not-risk1(0)
    tp = fp = tn = fn = 0

    # timing
    t_infer_sum = 0.0
    t_rule_sum = 0.0
    t_total_sum = 0.0
    n_eval = 0

    # per view count
    per_view_used: Dict[int, int] = {}
    det_cls_hist: Dict[int, int] = {}

    if int(args.save_vis) == 1:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (img_path, vn) in enumerate(tqdm(view_images, desc="VIEW Eval", unit="img")):
        if not img_path.exists():
            continue

        # gt: action_index raw -> risk1 only positive
        gt_raw = int(gt_map[img_path.name])
        y_true = 1 if gt_raw == 1 else 0

        # template polygon -> pixel poly
        im0 = cv2.imread(str(img_path))
        if im0 is None:
            continue
        ih, iw = im0.shape[:2]
        poly = scale_poly_norm(templates[vn], iw, ih)

        t0 = time.perf_counter()

        # inference
        t1 = time.perf_counter()
        results = model.predict(
            source=str(img_path),
            imgsz=int(args.imgsz),
            conf=float(args.yolo_conf),
            iou=float(args.iou),
            batch=1,
            verbose=False,
        )
        t2 = time.perf_counter()

        r = results[0]
        boxes = getattr(r, "boxes", None)

        persons: List[Tuple[Tuple[float, float, float, float], float, int]] = []  # (xyxy, conf, cls)
        inside_confs: List[float] = []
        inside_count = 0
        person_count = 0

        # rule
        t3 = time.perf_counter()
        if boxes is not None and boxes.xyxy is not None:
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            clss = boxes.cls.detach().cpu().numpy().astype(np.int32)

            for (x1, y1, x2, y2), cf, cid in zip(xyxy, confs, clss):
                cid_i = int(cid)
                det_cls_hist[cid_i] = det_cls_hist.get(cid_i, 0) + 1

                if cid_i not in person_ids:
                    continue
                if float(cf) < float(args.min_person_conf):
                    continue

                person_count += 1
                h = max(0.0, float(y2 - y1))
                cx = (float(x1) + float(x2)) / 2.0
                py = float(y2) - float(args.foot_margin) * h
                inside = point_in_poly((cx, py), poly)

                persons.append(((float(x1), float(y1), float(x2), float(y2)), float(cf), cid_i))
                if inside:
                    inside_count += 1
                    inside_confs.append(float(cf))

        best_score = max(inside_confs) if inside_confs else 0.0
        y_pred = 1 if best_score > float(args.risk1_thr) else 0
        t4 = time.perf_counter()

        # metrics update
        if y_true == 1 and y_pred == 1:
            tp += 1
        elif y_true == 1 and y_pred == 0:
            fn += 1
        elif y_true == 0 and y_pred == 1:
            fp += 1
        else:
            tn += 1

        # timing update
        t_total = (t4 - t0)
        t_infer = (t2 - t1)
        t_rule = (t4 - t3)
        t_total_sum += t_total
        t_infer_sum += t_infer
        t_rule_sum += t_rule
        n_eval += 1

        per_view_used[vn] = per_view_used.get(vn, 0) + 1

        # debug print
        if idx < int(args.debug_n):
            print(
                f"\n[VIEW DEBUG #{idx}] {img_path.name} view{vn}"
                f"\n- gt_raw={gt_raw} (y_true={y_true})"
                f"\n- persons_kept={person_count} inside={inside_count}"
                f"\n- best_score={best_score:.4f} thr={float(args.risk1_thr):.4f} => y_pred={y_pred}"
                f"\n- poly(px)={[(round(x,1), round(y,1)) for (x,y) in poly]}"
            )
            if person_count > 0:
                # show first few
                for j, (bb, cf, cid) in enumerate(persons[:5]):
                    x1, y1, x2, y2 = bb
                    h = max(0.0, y2 - y1)
                    cx = (x1 + x2) / 2.0
                    py = y2 - float(args.foot_margin) * h
                    ins = point_in_poly((cx, py), poly)
                    print(f"  - person[{j}] cls={cid} conf={cf:.3f} foot=({cx:.1f},{py:.1f}) inside={ins}")

        # save vis
        if int(args.save_vis) == 1:
            vis = im0.copy()
            draw_poly(vis, poly)
            # draw persons
            for (x1, y1, x2, y2), cf, cid in persons:
                h = max(0.0, y2 - y1)
                cx = (x1 + x2) / 2.0
                py = y2 - float(args.foot_margin) * h
                ins = point_in_poly((cx, py), poly)
                draw_person_box(vis, (x1, y1, x2, y2), ins)
                draw_point(vis, (cx, py), ins)

            cv2.putText(
                vis,
                f"view{vn} gt={y_true} pred={y_pred} best={best_score:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            out_v = out_dir / f"view{vn}"
            out_v.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_v / img_path.name), vis)

    # report
    p, r, f1 = f1_pr(tp, fp, fn)

    avg_total_ms = 1000.0 * (t_total_sum / max(n_eval, 1))
    avg_infer_ms = 1000.0 * (t_infer_sum / max(n_eval, 1))
    avg_rule_ms = 1000.0 * (t_rule_sum / max(n_eval, 1))
    fps = safe_div(n_eval, t_total_sum)

    print("\n==================== [VIEW RISK1 EVAL] ====================")
    print(f"evaluated : {n_eval}")
    print(f"per_view_used : {dict(sorted(per_view_used.items(), key=lambda x: x[0]))}")

    print("\n[CONFUSION] (risk1 vs not-risk1) rows=GT cols=Pred")
    print("          Pred0  Pred1")
    print(f"GT0 (neg)  {tn:5d}  {fp:5d}")
    print(f"GT1 (pos)  {fn:5d}  {tp:5d}")

    print("\n[F1]")
    print(f"P={p:.4f} R={r:.4f} F1={f1:.4f}  (TP={tp}, FP={fp}, FN={fn}, TN={tn})")

    print("\n[SPEED]")
    print(f"avg_total_ms = {avg_total_ms:.2f} ms/img  (fps={fps:.2f})")
    print(f"avg_infer_ms = {avg_infer_ms:.2f} ms/img")
    print(f"avg_rule_ms  = {avg_rule_ms:.2f} ms/img")

    print("\n[DET CLS HIST] (all detections over yolo_conf)")
    for k in sorted(det_cls_hist.keys()):
        print(f"cls_id={k}: {det_cls_hist[k]}")

    if int(args.save_vis) == 1:
        print(f"\n[SAVE] vis_out -> {out_dir}")


if __name__ == "__main__":
    main()
