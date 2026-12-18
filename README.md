# Real-Time Pothole & Crack Segmentation (`YOLOv8s-seg`)

[![Live App](https://img.shields.io/badge/Live%20Demo-Render-38bdf8?style=flat-square)](https://roadguard-ai-fynd.onrender.com)
[![Demo Video](https://img.shields.io/badge/Demo%20Video-3%20Min%20Walkthrough-f43f5e?style=flat-square)](https://drive.google.com/file/d/1OZUyrFERcgj8BPnpsy94T1RAMhx5rktl/view?usp=sharing)
[![CI](https://img.shields.io/github/actions/workflow/status/OjasRao-16/Pothole-Detection/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/OjasRao-16/Pothole-Detection/actions/workflows/ci.yml)
[![Model](https://img.shields.io/badge/Model-YOLOv8s--seg%20(82.08%25%20mAP%4050)-818cf8?style=flat-square)](artifacts/training/training_report.md)
[![Dataset License](https://img.shields.io/badge/Data-CC%20BY%204.0-f59e0b?style=flat-square)](#1-dataset-curation--leakage-free-splitting)

An end-to-end **Computer Vision & Deep Learning** project that detects and segments **potholes** and **road cracks** in real time from a mobile camera feed, estimates defect severity from mask area, and pins geotagged detections onto a live map dashboard.

- **Live Web App:** [https://roadguard-ai-fynd.onrender.com](https://roadguard-ai-fynd.onrender.com) *(Render free tier may take ~50s to wake on first load)*
- **API Docs (`/predict`):** [https://roadguard-ai-fynd.onrender.com/docs](https://roadguard-ai-fynd.onrender.com/docs)
- **Demo Video (3-Min Walkthrough):** [Watch on Google Drive](https://drive.google.com/file/d/1OZUyrFERcgj8BPnpsy94T1RAMhx5rktl/view?usp=sharing)

---

## Standout Features
- **Pixel-Level Segmentation (`YOLOv8s-seg`):** Predicts exact polygon masks (`82.08%` mean Mask `mAP@50`) instead of rough bounding boxes.
- **Leakage-Free Data Splitting:** Groups augmented copies and perceptual-hash duplicates *before* splitting `70/20/10` so test accuracy is 100% honest.
- **Motion-Aware Augmentation Pipeline:** Trained with `MotionBlur`, `CLAHE`, brightness/contrast shifts, mosaic, and JPEG compression for handheld walking video.
- **Mask-Area Severity & Road Health Zones:** Class-calibrated severity (`minor` / `moderate` / `severe`, `1–100` score) plus a `0–100` **Road Health Index** shading damaged zones on the map.
- **Smart GPS Duplicate Suppression:** Prevents the same defect seen across consecutive video frames from creating multiple map pins (`10 m` radius / `20 s` window).
- **Privacy Blurring (`OpenCV`):** Automatically blurs human faces and vehicle license plates in the upper frame before saving road photos.
- **Offline Snapshot Queue & Auto-Sync:** Saves geotagged road frames locally if mobile internet drops and automatically syncs them when online again.
- **Mobile-First Live Map & Walk Tracker:** Sticky bottom navigation, live distance-walked counter (`m`), zero-refresh map updates, **Dark / Street / Satellite** layers, `Open → Verified → Resolved` status tracking, and **GeoJSON / CSV** exports.
- **ONNX Export Ready:** Exports `best.onnx` alongside `best.pt` for portable deployment.

---

## System Architecture

```mermaid
flowchart TD
    A["Mobile Camera & GPS / Image Upload"] -->|"Live frames or POST /predict"| B["YOLOv8s-seg Segmentation Engine"]
    B --> C["Polygon Masks + Area % Severity"]
    C --> D["GPS Duplicate Check (10m / 20s) + Privacy Blur"]
    D -->|"Unique Defect"| E[("Saved Reports & Masked Captures")]
    E -->|"Real-Time Map Sync"| F["Leaflet Map Dashboard & Road Health Zones"]
```

---

## 1. Dataset Curation & Leakage-Free Splitting

Two public Roboflow instance-segmentation datasets (both **CC BY 4.0**) were merged into a unified 2-class dataset (`0: pothole`, `1: crack`):

| Dataset | Source | License | Images | Class |
|---|---|---|---:|---|
| `potholes-detection-segmentation` (v1) | Roboflow (`project-uyrxf`) | CC BY 4.0 | 780 | `0: pothole` |
| `crack-segmentation-t1oqy` (v9) | Roboflow (`segmentation-4wezy`) | CC BY 4.0 | 800 | `1: crack` |

### Why & How Data Was Prepared (`scripts/prepare_data.py`)
1. **Class Remapping:** Both raw datasets originally used class ID `0`. The preparation script remaps all crack polygon annotations to class `1` while keeping pothole polygons as class `0`.
2. **Preventing Train/Test Data Leakage:** Roboflow exports contain multiple augmented versions of the same base image (`.rf.` suffixes) and near-duplicate road photos. Splitting randomly would leak variants of test images into training and artificially inflate validation metrics.
   - Before splitting, `prepare_data.py` groups `.rf.` copies by original filename stem and links visually identical images using **perceptual hashing (`imagehash.phash`)** with **Union-Find** (`1,580` images → **`695` unique groups**).
   - Groups are then split **70% Train / 20% Validation / 10% Test**:
     - **Train:** `1,129` images (`486` groups)
     - **Validation:** `297` images (`139` groups)
     - **Test (held-out):** `154` images (`70` groups)

---

## 2. Model Choice, Training & Augmentations (`scripts/train.py`)

### Why `YOLOv8s-seg` (Fine-Tuned from COCO)
- **Segmentation Masks over Bounding Boxes:** Potholes and cracks have irregular shapes, and bounding boxes cover too much background road around thin diagonal cracks. Pixel-level masks allow accurate **mask area severity estimation**.
- **Transfer Learning:** Fine-tuned from COCO-pretrained `yolov8s-seg.pt` weights rather than training from scratch, giving stronger low-level edge and texture features on `1,129` training images.
- **Speed vs. Accuracy Balance:** `YOLOv8s-seg` achieves high mask accuracy while remaining fast enough for live mobile camera streams (`67.08 FPS` on T4 GPU, `9.88–14.91 FPS` on laptop CPU at `416px`/`320px`).

### Augmentations Used & Why
Training ran for **65 epochs** (`imgsz=640`, `batch=16`) on a **Google Colab Tesla T4 GPU** using augmentations tailored for handheld walking camera feeds:
- **Motion Blur (`Albumentations.MotionBlur`):** Simulates hand/walking camera shake.
- **Lighting & Contrast (`HSV`, `RandomBrightnessContrast`, `CLAHE`):** Handles harsh sunlight, shadows, and low-contrast hairline cracks on dark asphalt.
- **Scale, Rotation & Horizontal Flip (`scale=0.5`, `degrees=10`, `fliplr=0.5`, `flipud=0.0`):** Simulates different walking distances and camera angles while keeping road/sky orientation realistic.
- **Mosaic (`mosaic=1.0`, disabled in last 10 epochs):** Improves small-crack context early, then sharpens mask boundaries in the final epochs.
- **JPEG Compression (`ImageCompression`):** Matches live mobile frame streaming quality.

---

## 3. Evaluation Results (Held-Out Test Set — 154 Images)

Evaluated strictly on the **unseen 154-image test split** ([training_report.md](artifacts/training/training_report.md)):

| Class | Mask mAP@50 | Mask mAP@50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
| `pothole` | **81.77%** | 45.81% | 78.41% | 66.93% |
| `crack` | **82.40%** | 51.78% | 90.89% | 75.00% |
| **All Classes (Mean)** | **82.08%** | **48.79%** | **84.65%** | **70.97%** |

### Key Model Insights
- **Per-Class Performance:** Both classes exceed `81%` Mask `mAP@50`. Cracks show high precision (`90.89%`) because linear dark fissures stand out clearly on clean asphalt, whereas potholes vary more widely in shape, puddle reflections, and lighting.
- **`mAP@50` vs `mAP@50-95`:** `mAP@50-95` averages IoU thresholds from `0.50` to `0.95`. Thin cracks and rough pothole edges naturally see minor boundary shifts of a few pixels, which lowers strict `0.75+` IoU scores even when the defect is accurately localized.

### Training Curves, Confusion Matrix & Test Predictions
| Loss & mAP Curves (65 Epochs) | Validation Confusion Matrix | Test Set Mask Predictions |
|---|---|---|
| ![Training Curves](artifacts/training/results.png) | ![Confusion Matrix](artifacts/training/confusion_matrix.png) | ![Test Predictions](artifacts/training/test_predictions.jpg) |

### Measured Inference Speed
- **Tesla T4 GPU (`best.pt`, `640px`):** `14.91 ms` (**67.08 FPS**)
- **Laptop CPU (`best.pt`, `320px` / `416px` / `640px`):** `67.1 ms` (**14.91 FPS**) / `101.2 ms` (**9.88 FPS**) / `206.7 ms` (**4.84 FPS**)
- **ONNX (`best.onnx`, `640px` CPU):** `440.61 ms` (**2.27 FPS**)

---

## 4. Post-Processing, Severity & Real-World Observations

1. **Mask-Area Severity Classification (`app/severity.py`):**
   - Computes each detection's mask area as a percentage of the frame and assigns `minor`, `moderate`, or `severe` using class-specific thresholds (`pothole`: `1.5%` / `5.0%`; `crack`: `0.6%` / `2.2%`, since cracks occupy fewer pixels).
2. **Duplicate Suppression (`app/dedup.py`):**
   - Because a walking video sees the same pothole over multiple consecutive frames, detections of the same class within **`10 m`** (GPS Haversine distance) and **`20 s`** are merged into a single report.
3. **Real-World Testing & Error Analysis:**
   - **Domain Shift on Paver Blocks:** During outdoor testing, patterned interlocking concrete paver seams triggered false `pothole` alerts at `conf=0.30` because the training dataset mainly contained asphalt roads. Raising the default confidence threshold to **`0.45`** reduced false positives while keeping `75–93%` confidence on real potholes and cracks.
   - **Live & Road Photo Verification:** Verified end-to-end live mobile camera segmentation (`~4–5 FPS` HUD / `29.75 ms` inference via local relay) and real-road `/predict` segmentation (`93% severe` & `82% moderate` potholes with automatic face and license-plate privacy blurring).

---

## 5. Production Web App, API & Deployment

To take the model beyond notebooks into a real-world deployable system, the trained weights are served via a **Dockerized FastAPI + WebSocket** application (`app/`):

- **Real-Time Streaming & Live Map:** Bidirectional WebSockets (`/ws/detect` for live mobile camera masks and `/ws/dashboard` for zero-refresh Leaflet map updates).
- **Resilient Field Workflow:** Client-side offline snapshot queuing (`POST /api/reports/sync`), automated OpenCV privacy blurring, `Open → Verified → Resolved` incident lifecycle, and **GeoJSON / CSV** exports.
- **Portable Deployment:** Packaged with [Dockerfile](Dockerfile) & [render.yaml](render.yaml) on Render HTTPS, with exported `best.onnx` weights and optional `RELAY_DASHBOARD_URL` support for pairing a fast local/GPU scanner with the public cloud map.
- **Automated CI/CD:** GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs `py_compile` and all `7/7` unit tests (`tests/test_core.py`) on every push, paired with automatic Docker CD on Render.

### API Overview

| Method & Endpoint | Description |
|---|---|
| `GET /health` | Service status, loaded model path, and dedup configuration |
| `POST /predict` | Upload image + optional GPS (`latitude`, `longitude`, `save_report`) → JSON detections, severity & masked preview |
| `GET /api/reports` | Filterable defect history, KPIs, and spatial Road Health Zones |
| `POST /api/reports/sync` | Batch sync for offline-queued phone snapshots |
| `PATCH /api/reports/{id}` | Update defect status (`open`, `verified`, `resolved`) |
| `GET /api/reports/export/geojson` | Export geotagged reports as GeoJSON |
| `GET /api/reports/export/csv` | Export inspection records as CSV |
| `WS /ws/detect` & `WS /ws/dashboard` | Live mobile camera inference stream & zero-refresh dashboard push |

### Run Locally
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests
python -m unittest discover -s tests -v

# Start app
uvicorn app.main:app --host 0.0.0.0 --port 7860
```
Open **`http://localhost:7860`** (Swagger docs at **`http://localhost:7860/docs`**).

### Run with Docker
```bash
docker build -t roadguard-ai .
docker run -p 7860:7860 roadguard-ai
```

### Retrain / Evaluate
```powershell
python scripts/prepare_data.py
python scripts/train.py --epochs 65 --patience 50 --batch 16 --imgsz 640
```
Or run on a free GPU using [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb).
