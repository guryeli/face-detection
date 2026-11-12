"""RetinaFace-based face detector.

Public API and shared helpers follow the same contract as `MTCNN.py`.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Sequence, Tuple

from retinaface import RetinaFace

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.face_metrics import (  # noqa: E402
    calculate_iou as _calculate_iou,
    evaluate_detections as _evaluate_detections,
    get_face_size_category as _get_face_size_category,
    save_detected_faces as _save_detected_faces,
)


class RetinaFaceDetector:
    """RetinaFace (insightface interpretation) wrapper."""

    def __init__(self, threshold: float = 0.5,
                 allow_upscaling: bool = True) -> None:
        self.model_name = "RetinaFace"
        self.threshold = threshold
        self.allow_upscaling = allow_upscaling
        # NOTE: the retinaface package lazy-loads the model on the first call;
        # some versions can have trouble with internal state on repeated calls,
        # so we build it once in __init__ (no dummy warmup; we only keep the
        # model object ready via build_model).
        try:
            self._model = RetinaFace.build_model()
        except Exception as e:
            print(f"[RetinaFace][WARN] build_model skipped: {e}",
                  file=sys.stderr)
            self._model = None

    def detect_faces(self, image_path: str) -> Tuple[List[List[float]], float]:
        t0 = time.perf_counter()
        try:
            kwargs = dict(threshold=self.threshold,
                          allow_upscaling=self.allow_upscaling)
            if self._model is not None:
                kwargs["model"] = self._model
            faces = RetinaFace.detect_faces(image_path, **kwargs)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not isinstance(faces, dict):
                return [], dt_ms

            detections: List[List[float]] = []
            for _, face in faces.items():
                x1, y1, x2, y2 = face["facial_area"]
                w = x2 - x1
                h = y2 - y1
                conf = float(face.get("score", 1.0))
                detections.append([x1, y1, w, h, conf])
            return detections, dt_ms
        except Exception as e:
            import traceback
            print(f"[RetinaFace][ERROR] detect_faces({image_path}): {e}",
                  file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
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
    det = RetinaFaceDetector()
    dets, dt = det.detect_faces(str(test_image))
    print(f"Detected {len(dets)} faces in {dt:.2f} ms")
    for i, d in enumerate(dets, 1):
        print(f"  Face {i}: bbox={d[:4]}, conf={d[4]:.3f}")
