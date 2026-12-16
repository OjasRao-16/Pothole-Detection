---
title: RoadGuard AI
emoji: 🛣️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# RoadGuard AI — Real-Time Pothole & Crack Segmentation

End-to-end computer vision & geospatial road-inspection system powered by **YOLOv8s-seg**, **FastAPI**, **WebSockets**, **ONNX**, and **Leaflet**.

Designed to run live from a mobile phone camera while walking on a road: detects **potholes** and **cracks** with pixel-level segmentation masks, scores severity (`minor`, `moderate`, `severe`) from mask coverage, suppresses duplicate reports via spatial-temporal GPS clustering, blurs faces/license plates for privacy, queues offline snapshots when signal drops, and streams pins to a live map dashboard with a Road Health Index overlay.

---

## System Architecture

```mermaid
flowchart LR
    Phone["Mobile Camera + GPS (PWA)"] -->|"WS /ws/detect (JPEG frames)"| API["FastAPI Inference Engine"]
    Phone -->|"Offline Queue -> POST /api/reports/sync"| API
    API -->|"YOLOv8s-seg (.onnx / .pt)"| Mask["Mask Polygons + Area % Severity"]
    Mask -->|"Haversine + Time Window"| Dedup["Spatial-Temporal Deduplicator"]
    Dedup -->|"Unique Defect + Privacy Blur"| DB[("SQLite + Masked Captures")]
    DB -->|"WS /ws/dashboard"| Map["Real-Time Leaflet Map & Road Health Zones"]
```

## Key Features
- **Instance Segmentation (not just bounding boxes):** Fine-tuned `YOLOv8s-seg` predicting polygon masks for `pothole` and `crack`.
- **Live Mobile Camera Scanner (≥ 5 FPS):** Streams compact compressed frames over `/ws/detect` and renders synchronized `<canvas>` segmentation overlays + live FPS/latency/GPS HUD.
- **Mask-Area Severity Scoring:** Class-aware severity (`minor`, `moderate`, `severe`) and 0–100 severity score derived from segmented mask pixel coverage.
- **Spatial-Temporal Deduplication:** Prevents repeat pins for the same defect across consecutive video frames using Haversine GPS distance (`10 m` radius) + time cooldown (`20 s`, extended to `60 s` for stationary GPS jitter).
- **Real-Time Map Dashboard:** Zero-refresh WebSocket updates, severity color-coded pins, interactive photo inspection modal, verification/resolution workflow, and **Road Health Index (0–100)** zone overlays.
- **Privacy & Field Resilience:** Automatic face/license-plate blurring in upper frame regions + **Offline Mode** local snapshot queue with auto-sync (`POST /api/reports/sync`).
- **GIS & Analytics Export:** One-click **GeoJSON** and **CSV** exports plus OpenAPI docs at `/docs`.

---

## Datasets & Leakage-Free Preparation

| Dataset | Source | License | Raw Size | Mapped Class |
|---|---|---|---:|---|
| `potholes-detection-segmentation` (v1) | Roboflow (`project-uyrxf`) | CC BY 4.0 | 780 images | `0: pothole` |
| `crack-segmentation-t1oqy` (v9) | Roboflow (`segmentation-4wezy`) | CC BY 4.0 | 800 images | `1: crack` |

**Why & How Combined (`scripts/prepare_data.py`):**
1. Both datasets provide polygon segmentation masks; combining them creates a balanced 2-class road-defect dataset (`1,580` total images).
2. Before splitting, `prepare_data.py` groups Roboflow `.rf.` augmented copies by original filename stem and links cross-dataset visual duplicates via `imagehash.phash` using Union-Find (`695` unique groups).
3. Groups are split **70% train / 20% valid / 10% test** (`1,129` / `297` / `154` images) *before* training so no augmented copy of a test/val image leaks into training.
4. Crack labels are remapped from `0` to `1` (`pothole: 0`, `crack: 1`).

---

## Setup & Local Run

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### 1. Prepare Dataset
Place extracted Roboflow datasets in `data/raw/potholes` and `data/raw/crack`, then run:
```bash
python scripts/prepare_data.py
```

### 2. Train & Evaluate (`YOLOv8s-seg`, ≥ 50 Epochs)
Run on a CUDA GPU (or use [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) on Google Colab T4 / Kaggle P100):
```bash
python scripts/train.py --epochs 65 --patience 50 --batch 16 --imgsz 640
```
Artifacts exported to `artifacts/training/`:
- `best.pt`, `best.onnx`
- `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, `test_predictions.jpg`
- `training_report.md`, `metrics.json`

### 3. Run the Live Web App & API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 7860
```
Open `http://localhost:7860` (API Swagger docs at `http://localhost:7860/docs`).

### 4. Run Automated Tests
```bash
python -m unittest discover -s tests -v
```

---

## API Overview

| Method & Path | Description |
|---|---|
| `GET /health` | Service, model readiness, and dedup configuration status |
| `POST /predict` | Upload image (`file`) + optional `latitude`, `longitude`, `save_report` -> JSON detections, confidence, severity, and base64 masked image |
| `GET /api/reports` | Filterable list of reports + KPI summary + Road Health Zones |
| `POST /api/reports/sync` | Batch sync endpoint for queued offline mobile snapshots |
| `PATCH /api/reports/{id}` | Update defect status (`open`, `verified`, `resolved`) |
| `GET /api/reports/export/geojson` | Export all geotagged defects as GeoJSON |
| `GET /api/reports/export/csv` | Export all reports as CSV |
| `WS /ws/detect` | Live camera frame stream returning polygons & triggering deduplicated reports |
| `WS /ws/dashboard` | Real-time push stream for zero-refresh map updates |

---

## Model Results (Held-Out Test Set — 154 Images)
Trained for **65 epochs** on a Google Colab **Tesla T4 GPU** (`yolov8s-seg.pt` COCO-pretrained, `imgsz=640`, batch `16`, Albumentations `MotionBlur` + `RandomBrightnessContrast` + `CLAHE` + `ImageCompression` + YOLO flip/mosaic/scale). See [artifacts/training/training_report.md](artifacts/training/training_report.md) for full details.

| Class | Mask mAP@50 | Mask mAP@50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
| `pothole` | **81.77%** | 45.81% | 78.41% | 66.93% |
| `crack` | **82.40%** | 51.78% | 90.89% | 75.00% |
| **All Classes (Mean)** | **82.08%** | **48.79%** | **84.65%** | **70.97%** |

- **Inference Speed (Measured):**
  - **Tesla T4 GPU (`best.pt`, `imgsz=640`):** 14.91 ms/image (**67.08 FPS**)
  - **CPU (`best.pt`, `imgsz=416` live stream default):** 101.2 ms/image (**9.88 FPS**)
  - **CPU (`best.pt`, `imgsz=640`):** 206.7 ms/image (**4.84 FPS**)
  - **CPU (`best.onnx`, `imgsz=640`):** 440.61 ms/image (**2.27 FPS**)

---

## Live Deployment & Real Road Test
- **Live Public URL:** *Pending deployment (Hugging Face Spaces Docker / Render)*
- **Demo Video (3–5 min):** *Pending 500m road walk recording*
- **500m Road Walk Evaluation:**
  - Distance walked: *Pending*
  - Ground-truth defects passed: *Pending*
  - Detected / Missed / False alerts: *Pending*
