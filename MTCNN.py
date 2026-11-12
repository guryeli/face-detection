"""MTCNN-based face detector.

Public API (expected by Karsilastir.py):
    MTCNNDetector.model_name : str
    MTCNNDetector.detect_faces(image_path) -> (detections, time_ms)
    MTCNNDetector.calculate_iou, evaluate_detections,
                  get_face_size_category, save_detected_faces

Shared helpers live in `utils/face_metrics.py` — IoU/eval/size
logic comes from a **single source** across the three detectors.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
from mtcnn import MTCNN

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.face_metrics import (  # noqa: E402
    calculate_iou as _calculate_iou,
    evaluate_detections as _evaluate_detections,
    get_face_size_category as _get_face_size_category,
    save_detected_faces as _save_detected_faces,
)


class MTCNNDetector:
    """MTCNN wrapper.

    For PR/AP evaluation, detect_faces is called with LOW thresholds
    at every stage of the detection cascade; this way:
      1. Smaller faces are also produced as candidates (recall increases)
      2. The score distribution spreads over the 0.4–1.0 range (the PR curve is complete)

    For production/live use, call `MTCNNDetector(production=True)`
    to use MTCNN's standard thresholds from the literature.
    """

    # For the PR sweep (LOW threshold) — recall-oriented; precision is
    # scanned separately via the confidence threshold on the PR curve.
    SWEEP_KWARGS = {
        "min_face_size": 10,         # default 20 → small faces (WIDER hard)
        "scale_factor": 0.6,          # default 0.709 → more aggressive pyramid
        "threshold_pnet": 0.4,        # default 0.6 → wider PNet candidate set
        "threshold_rnet": 0.5,        # default 0.7
        "threshold_onet": 0.6,        # default 0.8
    }

    # MTCNN literature defaults for production
    PRODUCTION_KWARGS = {
        "min_face_size": 20,
        "scale_factor": 0.709,
        "threshold_pnet": 0.6,
        "threshold_rnet": 0.7,
        "threshold_onet": 0.8,
    }

    def __init__(self, production: bool = False) -> None:
        self.model_name = "MTCNN"
        self.detector = MTCNN()
        self._kwargs = (self.PRODUCTION_KWARGS if production
                        else self.SWEEP_KWARGS)

    def detect_faces(self, image_path: str) -> Tuple[List[List[float]], float]:
        """Face detection on a single image.
        Returns:
            ([x, y, w, h, conf], detection_ms)
        """
        t0 = time.perf_counter()
        try:
            img = cv2.imread(image_path)
            if img is None:
                return [], 0.0

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = self.detector.detect_faces(img_rgb, **self._kwargs)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            detections: List[List[float]] = []
            for face in faces:
                x, y, w, h = face["box"]
                conf = float(face.get("confidence", 1.0))
                x, y = max(0, x), max(0, y)
                w, h = max(0, w), max(0, h)
                detections.append([x, y, w, h, conf])
            return detections, dt_ms
        except Exception as e:
            print(f"[MTCNN][ERROR] detect_faces: {e}", file=sys.stderr)
            return [], (time.perf_counter() - t0) * 1000.0

    # ------- Shared helpers (instance methods for backward compatibility) -----
    def calculate_iou(self, box1, box2):  # noqa: D401
        return _calculate_iou(box1, box2)

    def evaluate_detections(self, detections, ground_truth, iou_threshold=0.5):
        return _evaluate_detections(detections, ground_truth, iou_threshold)

    def get_face_size_category(self, bbox: Sequence[float]) -> str:
        return _get_face_size_category(bbox)

    def save_detected_faces(self, image_path, detections, output_dir, image_name):
        return _save_detected_faces(image_path, detections, output_dir, image_name)


if __name__ == "__main__":
    test_image = (PROJECT_ROOT / "WIDER_val" / "images" / "0--Parade"
                  / "0_Parade_marchingband_1_465.jpg")
    if not test_image.exists():
        print(f"Test image not found: {test_image}")
        sys.exit(0)
    det = MTCNNDetector()
    dets, dt = det.detect_faces(str(test_image))
    print(f"Detected {len(dets)} faces in {dt:.2f} ms")
    for i, d in enumerate(dets, 1):
        print(f"  Face {i}: bbox={d[:4]}, conf={d[4]:.3f}")
