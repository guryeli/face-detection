# Face Detection — RetinaFace vs MTCNN vs YOLOv8-Face Comparison

Comparative analysis of three face detection models on the WIDER Face validation set. Developed as part of a master's thesis research project.

> **v2 Release Note (2026):** The following critical fixes were made in this version:
> 1. Size-label inconsistency: the comparison chart said `<32px` but the code used `<40px` — labels were **aligned with the code**.
> 2. The IoU/eval/size_category functions were **copied identically across the three detector files**; the single source was moved to `utils/face_metrics.py`.
> 3. Hardcoded absolute paths (`/Users/...`) were removed; everything was made **portable** via `Path(__file__).parent`.
> 4. Precision/recall/F1 was reported at only a single confidence threshold. The new `eval_pr.py` adds the academic metrics **PR curve + AP@0.5 + confidence sweep + score distribution**.
> 5. A persistent `build_model()` cache was added in `__init__` for RetinaFace model-state conflicts on repeated calls (on keras 3 versions).

## 1. Project Structure

```
YuzTespit/
├── MTCNN.py                          # MTCNN wrapper (imported from utils/face_metrics)
├── RetinaFace.py                     # RetinaFace wrapper (cached model)
├── YOLOv8-Face.py                    # YOLOv8 face wrapper (Ultralytics)
├── Karsilastir.py                    # Existing single-threshold comparison (legacy)
├── eval_pr.py                        # *** NEW *** PR curve + AP@0.5 + score dist
├── utils/
│   ├── __init__.py
│   └── face_metrics.py               # *** NEW *** Shared IoU/eval/size_category
├── WIDER_val/images/                 # 3226 val images (event/<folder>/*.jpg)
├── wider_face_split/
│   ├── wider_face_val_bbx_gt.txt     # 3226 val annotations
│   ├── wider_face_train_bbx_gt.txt
│   └── wider_face_test_filelist.txt
├── benchmark_results/
│   ├── results.json                  # Karsilastir.py output (single-threshold P/R/F1)
│   ├── comparison_chart.png          # Karsilastir.py 4-panel chart
│   ├── analiz.txt                    # analysis report
│   ├── pr_metrics.json               # *** NEW *** AP@0.5 + best F1 sweep
│   ├── pr_metrics.csv                # *** NEW *** Table (CSV)
│   ├── figures/
│   │   ├── pr_curves.png             # *** NEW *** Precision-Recall curve
│   │   ├── conf_vs_f1.png            # *** NEW *** Confidence – F1 relationship
│   │   └── score_dist.png            # *** NEW *** TP/FP score distribution
│   └── {retinaface,mtcnn,yolov8-face}_cikti/   # Sample face crops
├── yolov8l-face.pt                   # 88 MB — weight in use
├── yolov8n.pt                        # general COCO model (not used in this pipeline)
├── requirements.txt
└── README.md                         # this file
```

## 2. Dataset — WIDER Face

| Property | Value |
|---|---|
| Validation images | **3226** |
| Validation annotation | (`wider_face_val_bbx_gt.txt`) — multiple faces per image |
| Annotation fields | `x y w h blur expression illumination invalid occlusion pose` |
| Invalid-face filter | entries with `invalid==1` are skipped |

> **Thesis note — Subsample:** Benchmarking every model on the full val set (3226) takes hours (especially RetinaFace at ~750 ms/img on CPU). This study uses a random subsample of **30 images/category (Easy/Medium/Hard) = 90 images** (`seed=42`). This small but balanced subsample **cannot be compared one-to-one** with WIDER's official AP figures, but it gives a solid relative ranking of the three models. In the thesis text it is stated as "subsample (90 images, balanced difficulty)".

### Difficulty category definition (custom)

`Karsilastir.py:categorize_by_difficulty` and `eval_pr.py:categorize_by_difficulty` use the same rule:

- `avg_size > 80 px` and no hard attributes → **Easy**
- `avg_size < 40 px` or multiple hard attributes → **Hard**
- the rest → **Medium**

(Close to WIDER's official Easy/Medium/Hard splits but **not identical**; this is stated explicitly in the thesis.)

### Size categories (aligned with the code)

| Category | Threshold | Source |
|---|---|---|
| Small  | `max(w, h) < 40 px` | `utils/face_metrics.py:SIZE_THRESHOLDS` |
| Medium | `40 ≤ max(w, h) < 128 px` | same |
| Large  | `max(w, h) ≥ 128 px` | same |

## 3. Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# YOLOv8-Face weight (into the project root)
wget -O yolov8l-face.pt \
  https://github.com/derronqi/yolov8-face/releases/download/v0.0.0/yolov8l-face.pt

# Apple Silicon extra (optional TF metal)
pip install tensorflow-macos tensorflow-metal
```

## 4. Running

### A. Legacy single-threshold comparison (Karsilastir.py)

```bash
python Karsilastir.py
```

Produces:
- `benchmark_results/results.json`
- `benchmark_results/comparison_chart.png` (4 panels)
- `benchmark_results/analiz.txt`
- `benchmark_results/{model}_cikti/` (sample face crops)

### B. PR curve + AP (new main flow)

```bash
# 30 images/category, IoU=0.5, sweep
python eval_pr.py --n-per-category 30 --iou 0.5 --seed 42

# Single detector only (debug)
python eval_pr.py --n-per-category 30 --skip MTCNN YOLOv8-Face

# Wider sample (slow)
python eval_pr.py --n-per-category 60
```

CLI flags:

| Flag | Meaning |
|---|---|
| `--n-per-category 30` | Number of images to select from each of Easy/Medium/Hard |
| `--iou 0.5` | TP threshold |
| `--seed 42` | Reproducibility |
| `--retina-thr 0.05` | Low conf threshold for RetinaFace, intended for the sweep |
| `--yolo-conf 0.05` | Low conf threshold for YOLOv8-Face, intended for the sweep |
| `--skip MTCNN ...` | Skip detectors |

> **Important:** A state conflict was observed on some TF/Keras versions when `RetinaFace` and `MTCNN` are run sequentially in the same process. The order above (RetinaFace → MTCNN → YOLO) resolves the issue. The safer academic protocol is to run each detector in its own subprocess:
>
> ```bash
> python eval_pr.py --skip MTCNN YOLOv8-Face --out benchmark_retina
> python eval_pr.py --skip RetinaFace YOLOv8-Face --out benchmark_mtcnn
> python eval_pr.py --skip RetinaFace MTCNN --out benchmark_yolo
> ```

## 5. Results (90-image subsample, IoU=0.5, seed=42)

### A. Academic metrics (new `eval_pr.py`)

| Model | AP@0.5 | Best F1 | P @ best F1 | R @ best F1 | Best thr | median ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RetinaFace**  | **0.836** | **0.842** | 0.936 | 0.765 | 0.477 | 745 | 931 |
| **YOLOv8-Face (L)** | 0.748 | 0.789 | 0.876 | 0.718 | 0.245 | 155 | 214 |
| **MTCNN**       | 0.466 | 0.627 | 0.946 | 0.469 | 0.801 |  73 | 135 |

(Total GT face count: 1113. Detection counts: RetinaFace 1318, YOLO 1483, MTCNN 552.)

![PR curves](benchmark_results/figures/pr_curves.png)
*Precision–Recall curve (IoU=0.5). Black-edged points are the F1-optimal thresholds. RetinaFace covers the largest area; MTCNN is cut off at low recall.*

![Score distribution](benchmark_results/figures/score_dist.png)
*Detection confidence distributions, split into TP (green) and FP (red). RetinaFace and YOLOv8 separate TP from FP well by confidence, while all of MTCNN's predictions already lie in a high confidence range.*

![Confidence – F1](benchmark_results/figures/conf_vs_f1.png)
*F1 trajectory during a threshold sweep (from high to low). The F1-optimal point can sit in a different place for each model.*

### B. Karsilastir.py (single-threshold) results (150 images, older legacy measurement)

Inside `benchmark_results/analiz.txt` and `comparison_chart.png` — regenerated after the label fix.

| Model | Precision | Recall | F1 | Avg time/img |
|---|---:|---:|---:|---:|
| RetinaFace | ~90.8% | ~67.7% | ~77.6% | ~843 ms |
| YOLOv8-Face | ~88.4% | ~82.0% | ~85.1% | ~157 ms |
| MTCNN | ~92.8% | ~36.8% | ~52.7% | ~136 ms |

### C. Discussion (thesis context)

- **RetinaFace** achieves the highest AP; it also has strong priors on small and distant faces. Drawback: about ~5× slower (745 ms/img CPU). Preferable for offline forensic analysis that needs high accuracy.
- **YOLOv8-Face (L)** balanced profile: AP=0.75, F1=0.79, ~155 ms/img. The most suitable choice for real-time applications. The best F1 is obtained with threshold optimization (~0.25).
- **MTCNN** is a classic three-stage CNN; weak on small faces (recall=0.47), and has not been SOTA for a long time. It can be reported as the "baseline" in the thesis.
- **Speed–accuracy tradeoff**: MTCNN is the fastest (73 ms) but the weakest; RetinaFace is the most accurate but the slowest; YOLO sits in the middle.

### D. Comparison with the previous version

| Issue | v1 | v2 |
|---|---|---|
| Size label | `<32px` (incorrect) | `<40px` (aligned with the code) |
| Metric variety | Single-threshold P/R/F1 | + AP@0.5, PR curve, score dist, F1-optimal threshold |
| Hardcoded path | `/Users/...` | `Path(__file__).parent` |
| IoU code | identical copy in 3 files | `utils/face_metrics.py` (single source) |
| Repeated RetinaFace calls | 0 detections on some versions | `build_model()` cache + order fix |
| `requirements.txt` | `opencv-python` + `opencv-contrib-python` conflict | Single `opencv-python` |

## 6. Next Steps (further work)

- Full comparison with official AP (Python eval toolkit) on **the entire WIDER val (3226)** — especially the real "WIDER Easy/Medium/Hard" AP for YOLO.
- **IoU=0.5:0.05:0.95** average (COCO-style mAP).
- **Per-attribute ablation**: recall separately for blur, occlusion, and pose attributes.
- **GPU/MPS speed re-measure** — this study is on CPU; the speed ranking may change on production hardware.
- **Stronger YOLOv8 versions** (s/m/x) and **ensemble** trials.

## Data

The datasets are **not** included in this repository. Download them from the original source and place them as shown:

- WIDER Face (validation images + annotation files): http://shuoyang1213.me/WIDERFACE/ → `WIDER_val/` and `wider_face_split/`

Each dataset remains subject to its own license and terms of use (WIDER Face: CC BY-NC-ND 4.0, non-commercial research only).

## Citation

If you use this code, please cite the software archive:

> Güryeli, M. E., & Deniz, C. (2026). *Realtime Surveillance: Source code for face, weapon, abandoned object and crowd anomaly detection* (Version 1.2) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24743273

This code was developed as part of the master's thesis of M. E. Güryeli at Aydın Adnan Menderes University, supervised by Assoc. Prof. Dr. Coşkun Deniz. A `CITATION.cff` file is provided ("Cite this repository" on GitHub).

**Related repositories** — integrated application: [realtime-surveillance](https://github.com/guryeli/realtime-surveillance) · components: [face-detection](https://github.com/guryeli/face-detection), [face-matching](https://github.com/guryeli/face-matching), [weapon-detection](https://github.com/guryeli/weapon-detection), [abandoned-object-detection](https://github.com/guryeli/abandoned-object-detection), [crowd-anomaly-detection](https://github.com/guryeli/crowd-anomaly-detection).

## 7. License & Contact

This project is released under the GNU Affero General Public License v3.0. See `LICENSE`.
YOLOv8 is AGPL-3.0, so this code is AGPL-3.0 as well.

The WIDER Face dataset is not distributed with this repository and is not covered by this license (see **Data**).

Master's Thesis Project — Enes Güryeli, 2026.

---

**Last update:** May 2026 (v2 — label fix + PR/AP addition + shared metrics module)
