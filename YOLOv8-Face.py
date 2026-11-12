"""YOLOv8-based face detector (Ultralytics).

Public API and shared helpers match `MTCNN.py` / `RetinaFace.py`.

NOTE: This project uses the `yolov8l-face.pt` weight (~88 MB). The
`yolov8n.pt` in the repo (a general COCO model) is not loaded by this
pipeline — even though it belongs to the same library family, the face
task expects the special `*-face.pt` weights.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.face_metrics import (  # noqa: E402
    calculate_iou as _calculate_iou,
    evaluate_detections as _evaluate_detections,
    get_face_size_category as _get_face_size_category,
    save_detected_faces as _save_detected_faces,
)


class YOLOv8FaceDetector:
    """Ultralytics YOLOv8 face detection wrapper."""

    DEFAULT_MODEL_CANDIDATES = (
        "yolov8n-face.pt",
        "yolov8s-face.pt",
        "yolov8m-face.pt",
        "yolov8l-face.pt",
    )

    def __init__(self, model_path: Optional[str] = None,
                 conf: float = 0.25, iou: float = 0.45,
                 imgsz: int = 640, device: Optional[str] = None) -> None:
        self.model_name = "YOLOv8-Face"
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device  # None -> Ultralytics auto select
        self.model = self._load_model(model_path)

    def _load_model(self, model_path: Optional[str]) -> Optional[YOLO]:
        try:
            if model_path and os.path.exists(model_path):
                print(f"[INFO] Loaded custom YOLOv8-Face model: {model_path}")
                return YOLO(model_path)

            # Search the repo root for one of the special face weights
            for cand in self.DEFAULT_MODEL_CANDIDATES:
                p = PROJECT_ROOT / cand
                if p.exists():
                    print(f"[INFO] Loaded YOLOv8-Face model: {p.name}")
                    return YOLO(str(p))

            print("[ERROR] YOLOv8-Face weight not found. "
                  "Expected files (in the project root): "
                  f"{', '.join(self.DEFAULT_MODEL_CANDIDATES)}",
                  file=sys.stderr)
            return None
        except Exception as e:
            print(f"[ERROR] YOLO model could not be loaded: {e}", file=sys.stderr)
            return None

    def detect_faces(self, image_path: str) -> Tuple[List[List[float]], float]:
        if self.model is None:
            return [], 0.0

        t0 = time.perf_counter()
        try:
            results = self.model(
                image_path,
                conf=self.conf, iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if not results:
                return [], dt_ms
            r = results[0]
            if not (hasattr(r, "boxes") and r.boxes is not None):
                return [], dt_ms

            detections: List[List[float]] = []
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                detections.append([float(x1), float(y1),
                                   float(x2 - x1), float(y2 - y1), conf])
            return detections, dt_ms
        except Exception as e:
            print(f"[YOLOv8-Face][ERROR] detect_faces: {e}", file=sys.stderr)
            return [], (time.perf_counter() - t0) * 1000.0

    def calculate_iou(self, box1, box2):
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
    det = YOLOv8FaceDetector()
    dets, dt = det.detect_faces(str(test_image))
    print(f"Detected {len(dets)} faces in {dt:.2f} ms")
    for i, d in enumerate(dets, 1):
        print(f"  Face {i}: bbox={d[:4]}, conf={d[4]:.3f}")
