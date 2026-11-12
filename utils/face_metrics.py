"""
Shared evaluation helpers for face detection.

In the previous version, the IoU, evaluate_detections, get_face_size_category,
and save_detected_faces functions were copied **identically** into
MTCNN.py / RetinaFace.py / YOLOv8-Face.py. This module removes that
duplication; all three detectors import from here.

Size-class thresholds are close to the WIDER Face standard:
    small:  max(w, h) < 40 px
    medium: 40 <= max(w, h) < 128 px
    large:  max(w, h) >= 128 px

The previous version's label text was `<32px`; the code used 40 while the
chart said 32 — this **inconsistency should not appear in the thesis**, and
it was aligned to 40 here and in the reporting layer.
"""
from __future__ import annotations

import os
from typing import List, Sequence, Tuple

import cv2


SIZE_THRESHOLDS = {"small_max_excl": 40, "medium_max_excl": 128}
SIZE_LABELS = {
    "small": f"Small (<{SIZE_THRESHOLDS['small_max_excl']}px)",
    "medium": f"Medium ({SIZE_THRESHOLDS['small_max_excl']}-"
              f"{SIZE_THRESHOLDS['medium_max_excl']}px)",
    "large": f"Large (>={SIZE_THRESHOLDS['medium_max_excl']}px)",
}


def calculate_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    """IoU for two boxes in xywh format."""
    x1_1, y1_1, w1, h1 = box1[:4]
    x2_1, y2_1, w2, h2 = box2[:4]

    x1_2 = x1_1 + w1
    y1_2 = y1_1 + h1
    x2_2 = x2_1 + w2
    y2_2 = y2_1 + h2

    x_left = max(x1_1, x2_1)
    y_top = max(y1_1, y2_1)
    x_right = min(x1_2, x2_2)
    y_bottom = min(y1_2, y2_2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    inter = (x_right - x_left) * (y_bottom - y_top)
    area1 = w1 * h1
    area2 = w2 * h2
    union = area1 + area2 - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_detections(
    detections: List[Sequence[float]],
    ground_truth: List[Sequence[float]],
    iou_threshold: float = 0.5,
) -> Tuple[int, int, int, List[float], List[float]]:
    """Greedy IoU matching for a single image.

    Detection format: [x, y, w, h, confidence, ...]
    GT format:        [x, y, w, h, ...]

    Returns:
        tp, fp, fn, matched_ious, matched_confidences
    """
    gt_matched = [False] * len(ground_truth)
    det_matched = [False] * len(detections)

    matched_ious: List[float] = []
    matched_confs: List[float] = []

    for i, det in enumerate(detections):
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(ground_truth):
            if gt_matched[j]:
                continue
            iou = calculate_iou(det[:4], gt[:4])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            gt_matched[best_j] = True
            det_matched[i] = True
            matched_ious.append(best_iou)
            matched_confs.append(float(det[4]) if len(det) > 4 else 1.0)

    tp = int(sum(det_matched))
    fp = len(detections) - tp
    fn = len(ground_truth) - int(sum(gt_matched))
    return tp, fp, fn, matched_ious, matched_confs


def get_face_size_category(bbox: Sequence[float]) -> str:
    """Face size category from an xywh box (close to WIDER)."""
    w, h = bbox[2], bbox[3]
    max_dim = max(w, h)
    if max_dim < SIZE_THRESHOLDS["small_max_excl"]:
        return "small"
    if max_dim < SIZE_THRESHOLDS["medium_max_excl"]:
        return "medium"
    return "large"


def save_detected_faces(
    image_path: str,
    detections: List[Sequence[float]],
    output_dir: str,
    image_name: str,
) -> int:
    """Saves each detected face to a separate file; returns the count written."""
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        return 0

    saved = 0
    H, W = img.shape[:2]
    for idx, det in enumerate(detections, 1):
        x, y, w, h = (int(round(v)) for v in det[:4])
        x = max(0, x); y = max(0, y)
        w = min(w, W - x); h = min(h, H - y)
        if w <= 0 or h <= 0:
            continue
        face = img[y:y + h, x:x + w]
        out_path = os.path.join(output_dir, f"{image_name}_Yuz{idx}.jpg")
        cv2.imwrite(out_path, face)
        saved += 1
    return saved
