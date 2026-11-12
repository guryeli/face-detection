"""
Precision–Recall curves, AP@0.5, and a confidence-threshold sweep
on a WIDER Face validation subsample.

Core gaps in the previous version:
- P/R/F1 was reported at only a single confidence threshold (each detector
  with its own internal threshold). That is not fair in a thesis.
- No AP / PR curve → comparison with the literature (WIDER Face evaluation) is weak.

This script uses the same image subsample for three detectors to:
  1. Collect every detection as (image_id, confidence, bbox)
  2. Mark each detection as TP/FP with greedy IoU matching per image
  3. Produce PR points by processing all detections in confidence order
  4. Compute AP@0.5 with the trapezoidal integral
  5. Save PR curves + Confidence-vs-F1 + an AP table as PNG/CSV

Outputs:
  benchmark_results/figures/pr_curves.png
  benchmark_results/figures/conf_vs_f1.png
  benchmark_results/figures/score_dist.png
  benchmark_results/pr_metrics.json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.face_metrics import calculate_iou  # noqa: E402


def _import_mtcnn():
    from MTCNN import MTCNNDetector
    return MTCNNDetector


def _import_retinaface():
    from RetinaFace import RetinaFaceDetector
    return RetinaFaceDetector


def _import_yolo():
    _yolo_path = PROJECT_ROOT / "YOLOv8-Face.py"
    spec = importlib.util.spec_from_file_location("YOLOv8_Face", str(_yolo_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.YOLOv8FaceDetector


# ----------------------------------------------------------------------
# WIDER GT loader (same rule as Karsilastir.py)
# ----------------------------------------------------------------------

def load_wider_gt(gt_file: Path) -> Dict[str, List[List[int]]]:
    """{image_path: [[x,y,w,h], ...]} (valid faces only)."""
    gt: Dict[str, List[List[int]]] = {}
    lines = gt_file.read_text().splitlines()
    i = 0
    while i < len(lines):
        img_path = lines[i].strip(); i += 1
        if not img_path:
            continue
        try:
            n = int(lines[i].strip()); i += 1
        except ValueError:
            continue
        faces: List[List[int]] = []
        for _ in range(max(n, 1)):
            if i >= len(lines):
                break
            parts = lines[i].strip().split(); i += 1
            if len(parts) < 4:
                continue
            x, y, w, h = (int(p) for p in parts[:4])
            invalid = int(parts[7]) if len(parts) > 7 else 0
            if invalid == 0 and w > 0 and h > 0:
                faces.append([x, y, w, h])
        gt[img_path] = faces
    return gt


# ----------------------------------------------------------------------
# Test-set selection (same rule as Karsilastir.py — for replication)
# ----------------------------------------------------------------------

def categorize_by_difficulty(gt: Dict[str, List[List[int]]]
                             ) -> Tuple[List[str], List[str], List[str]]:
    easy: List[str] = []
    medium: List[str] = []
    hard: List[str] = []
    for img, faces in gt.items():
        if not faces:
            continue
        avg_size = float(np.mean([max(f[2], f[3]) for f in faces]))
        # Same rule as inside Karsilastir.py (40px boundary)
        if avg_size > 80:
            easy.append(img)
        elif avg_size < 40:
            hard.append(img)
        else:
            medium.append(img)
    return easy, medium, hard


def select_test_set(gt: Dict[str, List[List[int]]],
                    n_per_category: int = 30,
                    seed: int = 42) -> List[str]:
    easy, medium, hard = categorize_by_difficulty(gt)
    random.seed(seed)
    return (random.sample(easy, min(n_per_category, len(easy)))
            + random.sample(medium, min(n_per_category, len(medium)))
            + random.sample(hard, min(n_per_category, len(hard))))


# ----------------------------------------------------------------------
# Per-detector: collect all detections and mark them TP/FP
# ----------------------------------------------------------------------

def collect_detections_and_match(
    detector,
    images_dir: Path,
    test_images: Sequence[str],
    gt: Dict[str, List[List[int]]],
    iou_thr: float,
) -> Tuple[List[Tuple[float, int]], int, List[float]]:
    """Run the detector on every test image and return a
    (confidence, is_tp) list for each detection.

    Returns:
        det_records: [(conf, is_tp), ...] (sorted by high conf first)
        total_gt:    total number of GT faces
        timings_ms:  per-image timing list
    """
    det_records: List[Tuple[float, int]] = []
    total_gt = 0
    timings: List[float] = []

    for idx, rel_path in enumerate(test_images, 1):
        full_path = images_dir / rel_path
        if not full_path.exists():
            continue
        gt_boxes = gt.get(rel_path, [])
        total_gt += len(gt_boxes)

        detections, dt_ms = detector.detect_faces(str(full_path))
        timings.append(dt_ms)

        # Greedy matching; TP above the threshold, otherwise FP
        gt_matched = [False] * len(gt_boxes)
        # Sort detections by high conf first (greedy approach)
        dets_sorted = sorted(detections, key=lambda d: d[4], reverse=True)
        for d in dets_sorted:
            best_iou = 0.0
            best_j = -1
            for j, gtb in enumerate(gt_boxes):
                if gt_matched[j]:
                    continue
                iou = calculate_iou(d[:4], gtb)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            is_tp = 1 if (best_j >= 0 and best_iou >= iou_thr) else 0
            if is_tp:
                gt_matched[best_j] = True
            det_records.append((float(d[4]), is_tp))

        if idx % 20 == 0 or idx == len(test_images):
            print(f"  [{detector.model_name}] {idx}/{len(test_images)} images "
                  f"processed", flush=True)

    # Sort by decreasing conf (cumulative for PR)
    det_records.sort(key=lambda r: r[0], reverse=True)
    return det_records, total_gt, timings


# ----------------------------------------------------------------------
# PR curve + AP@0.5
# ----------------------------------------------------------------------

def compute_pr_curve(det_records: List[Tuple[float, int]],
                     total_gt: int) -> Dict[str, np.ndarray]:
    """Descending-conf scan; cumulative precision/recall for each detection,
    without 11-point interpolation, in the PASCAL VOC style.
    AP = numpy.trapezoid(precision_interp, recall) — monotone interpolation.
    """
    if total_gt == 0 or not det_records:
        return {"precision": np.array([1.0, 0.0]),
                "recall": np.array([0.0, 0.0]),
                "thresholds": np.array([1.0, 0.0]),
                "AP": 0.0,
                "best_f1": 0.0, "best_thr": 0.0,
                "best_p": 0.0, "best_r": 0.0}

    confs = np.array([r[0] for r in det_records])
    tps = np.array([r[1] for r in det_records])
    fps = 1 - tps

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recall = cum_tp / total_gt
    precision = cum_tp / (cum_tp + cum_fp + 1e-12)

    # Monotone (right-side) interpolated precision (VOC 2010+)
    interp = np.maximum.accumulate(precision[::-1])[::-1]
    # Precision integral at the recall points
    AP = float(np.trapezoid(interp, recall))

    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best_idx = int(np.argmax(f1))

    return {
        "precision": precision, "recall": recall,
        "thresholds": confs, "AP": AP,
        "best_f1": float(f1[best_idx]),
        "best_thr": float(confs[best_idx]),
        "best_p": float(precision[best_idx]),
        "best_r": float(recall[best_idx]),
    }


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------

def plot_pr_curves(per_model: Dict[str, Dict], outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for model, res in per_model.items():
        r = res["recall"]; p = res["precision"]
        ax.plot(r, p, lw=1.6, label=f"{model}  AP@0.5 = {res['AP']:.3f}")
        ax.scatter([res["best_r"]], [res["best_p"]],
                   s=70, edgecolors="black", linewidths=1.2, zorder=5)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_title("WIDER Face Val (subsample) — PR Curve (IoU=0.5)\n"
                 "Black-edged point: F1-optimal threshold")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(outpath, dpi=150); plt.close(fig)


def plot_conf_vs_f1(per_model: Dict[str, Dict], outpath: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for model, res in per_model.items():
        thr = res["thresholds"]; p = res["precision"]; r = res["recall"]
        f1 = 2 * p * r / (p + r + 1e-12)
        ax.plot(thr, f1, lw=1.5, label=model)
    ax.set_xlabel("Confidence threshold (cumulative)")
    ax.set_ylabel("F1")
    ax.set_xlim(1.0, 0.0)  # high conf on the left
    ax.set_title("Confidence – F1 Relationship (cumulative)")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(outpath, dpi=150); plt.close(fig)


def plot_score_distribution(records_by_model: Dict[str, List[Tuple[float, int]]],
                            outpath: Path) -> None:
    fig, axes = plt.subplots(1, len(records_by_model),
                             figsize=(5 * len(records_by_model), 4),
                             sharey=True)
    if len(records_by_model) == 1:
        axes = [axes]
    for ax, (model, recs) in zip(axes, records_by_model.items()):
        confs = np.array([r[0] for r in recs])
        tps = np.array([r[1] for r in recs]).astype(bool)
        if confs.size == 0:
            ax.text(0.5, 0.5, "no detections", ha="center", va="center")
            continue
        ax.hist(confs[tps], bins=20, alpha=0.65, label="TP", color="#2A9D8F")
        ax.hist(confs[~tps], bins=20, alpha=0.65, label="FP", color="#E76F51")
        ax.set_title(model); ax.set_xlabel("confidence")
        ax.legend()
    axes[0].set_ylabel("# detections")
    fig.suptitle("Detection Score Distribution — TP vs FP")
    fig.tight_layout(); fig.savefig(outpath, dpi=150); plt.close(fig)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-category", type=int, default=20,
                    help="Number of images to select from each of Easy/Medium/Hard")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retina-thr", type=float, default=0.05,
                    help="LOW conf threshold for RetinaFace (for the sweep)")
    ap.add_argument("--yolo-conf", type=float, default=0.05,
                    help="LOW conf threshold for YOLOv8-Face (for the sweep)")
    ap.add_argument("--out", default="benchmark_results")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="Detector names to skip (e.g. MTCNN)")
    args = ap.parse_args()

    images_dir = PROJECT_ROOT / "WIDER_val" / "images"
    gt_file = PROJECT_ROOT / "wider_face_split" / "wider_face_val_bbx_gt.txt"
    out_dir = PROJECT_ROOT / args.out
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[GT] {gt_file}")
    gt = load_wider_gt(gt_file)
    print(f"[GT] annotations loaded for {len(gt)} images")

    test_images = select_test_set(gt, args.n_per_category, args.seed)
    print(f"[TEST] {len(test_images)} images selected "
          f"({args.n_per_category}/category, seed={args.seed})")

    # ORDER MATTERS: When several TF/Keras-based models are run
    # sequentially in the same process, a state conflict was observed
    # on some versions (e.g. RetinaFace returned 0 detections). The
    # recommended protocol is therefore to run each detector in its own
    # subprocess (--single-detector parameter). Running them all at once
    # is kept for a quick sanity check.
    detectors = []
    if "RetinaFace" not in args.skip:
        try:
            detectors.append(_import_retinaface()(threshold=args.retina_thr))
        except ImportError as e:
            print(f"[SKIP] RetinaFace: {e}")
    if "MTCNN" not in args.skip:
        try:
            detectors.append(_import_mtcnn()())
        except ImportError as e:
            print(f"[SKIP] MTCNN: {e}")
    if "YOLOv8-Face" not in args.skip:
        try:
            detectors.append(_import_yolo()(conf=args.yolo_conf))
        except ImportError as e:
            print(f"[SKIP] YOLOv8-Face: {e}")

    per_model: Dict[str, Dict] = {}
    records_by_model: Dict[str, List[Tuple[float, int]]] = {}
    timings_summary: Dict[str, Dict[str, float]] = {}

    # Load records from the previous run (results of skipped models are preserved)
    cache_npz = out_dir / "pr_records_cache.npz"
    prev_total_gt = None
    if cache_npz.exists():
        try:
            data = np.load(cache_npz, allow_pickle=True)
            prev_total_gt = int(data["total_gt"])
            cached_records = data["records"].item()  # dict
            cached_timings = data["timings"].item()  # dict
            for model_name, recs_arr in cached_records.items():
                records_by_model[model_name] = [tuple(r) for r in recs_arr]
                timings_summary[model_name] = cached_timings.get(model_name, {})
            print(f"[CACHE] Previous records loaded: {list(cached_records.keys())} "
                  f"(total_gt={prev_total_gt})")
        except Exception as e:
            print(f"[CACHE] Read error ({e}); skipping cache.")

    total_gt = prev_total_gt or 0
    for det in detectors:
        print(f"\n=== {det.model_name} ===")
        recs, total_gt, timings = collect_detections_and_match(
            det, images_dir, test_images, gt, args.iou)
        records_by_model[det.model_name] = recs
        timings_summary[det.model_name] = {
            "median_ms": float(np.median(timings)) if timings else 0.0,
            "mean_ms": float(np.mean(timings)) if timings else 0.0,
            "p95_ms": float(np.percentile(timings, 95)) if timings else 0.0,
        }

    # Compute the PR curve for all models (new + cached)
    if total_gt == 0 and prev_total_gt:
        total_gt = prev_total_gt
    for model_name, recs in records_by_model.items():
        pr = compute_pr_curve(recs, total_gt)
        per_model[model_name] = pr
        print(f"  [{model_name}] AP@{args.iou} = {pr['AP']:.4f}  "
              f"best_F1 = {pr['best_f1']:.4f} @ thr={pr['best_thr']:.3f}  "
              f"(P={pr['best_p']:.3f}, R={pr['best_r']:.3f}, "
              f"n_det={len(recs)}, n_gt={total_gt})")

    # Update the records cache (for subsequent runs)
    try:
        np.savez_compressed(
            cache_npz,
            total_gt=np.int64(total_gt),
            records=np.array(
                {m: np.array(r, dtype=np.float64) for m, r in records_by_model.items()},
                dtype=object,
            ),
            timings=np.array(timings_summary, dtype=object),
        )
        print(f"[CACHE] Written: {cache_npz}")
    except Exception as e:
        print(f"[CACHE] Could not write: {e}")

    # Figures
    plot_pr_curves(per_model, figures_dir / "pr_curves.png")
    plot_conf_vs_f1(per_model, figures_dir / "conf_vs_f1.png")
    plot_score_distribution(records_by_model,
                            figures_dir / "score_dist.png")

    # JSON summary
    summary = {
        "schema_version": 2,
        "n_per_category": args.n_per_category,
        "iou_threshold": args.iou,
        "seed": args.seed,
        "models": {
            m: {
                "AP@0.5": res["AP"],
                "best_F1": res["best_f1"],
                "best_threshold": res["best_thr"],
                "precision_at_best_F1": res["best_p"],
                "recall_at_best_F1": res["best_r"],
                "timings_ms": timings_summary.get(m, {}),
            }
            for m, res in per_model.items()
        },
        "figures": [str(p.relative_to(PROJECT_ROOT))
                    for p in figures_dir.glob("*.png")],
    }
    out_json = out_dir / "pr_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[OK] PR/AP summary: {out_json}")

    # CSV (for an easy table in the thesis)
    csv_path = out_dir / "pr_metrics.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "AP@0.5", "best_F1", "best_thr",
                    "P_at_best_F1", "R_at_best_F1",
                    "median_ms", "p95_ms"])
        for m, res in per_model.items():
            t = timings_summary.get(m, {})
            w.writerow([m, f"{res['AP']:.4f}", f"{res['best_f1']:.4f}",
                        f"{res['best_thr']:.3f}",
                        f"{res['best_p']:.4f}", f"{res['best_r']:.4f}",
                        f"{t.get('median_ms', 0):.1f}",
                        f"{t.get('p95_ms', 0):.1f}"])
    print(f"[OK] CSV: {csv_path}")


if __name__ == "__main__":
    main()
