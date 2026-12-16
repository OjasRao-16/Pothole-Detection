# Training Report — YOLOv8s-seg Road Damage Segmentation

## 1. Datasets & Leakage-Free Split
- **Potholes:** `project-uyrxf/potholes-detection-segmentation` (Roboflow, v1, CC BY 4.0)
- **Cracks:** `segmentation-4wezy/crack-segmentation-t1oqy` (Roboflow, v9, CC BY 4.0)
- **Combination & Split Strategy:** Merged into 2 classes (`0: pothole`, `1: crack`). Augmented copies (`.rf.` stem matching) and perceptual-hash duplicates (`imagehash.phash`) were grouped via Union-Find **before** splitting 70% train / 20% valid / 10% test so no augmented variant of a test/val image appears in training.

| Split | Images | Groups | Pothole Instances | Crack Instances |
|---|---:|---:|---:|---:|
| train | 1129 | 486 | 1399 | 904 |
| valid | 297 | 139 | 397 | 206 |
| test | 154 | 70 | 251 | 88 |

## 2. Model & Training Configuration
- **Architecture:** `yolov8s-seg.pt` (COCO pretrained weights, fine-tuned)
- **Hardware / Environment:** `GPU: Tesla T4`
- **Image Size / Batch:** `640` px, batch `16`
- **Epochs Requested / Completed:** `65` / `65`
- **Stop Reason:** Completed all 65 epochs
- **Augmentations:**
  - Horizontal flip (`fliplr=0.5`, `flipud=0.0` to preserve road/gravity orientation)
  - Mosaic (`mosaic=1.0`, disabled in last 10 epochs for crisp mask boundaries)
  - Scale & perspective (`scale=0.5`, `translate=0.1`, `degrees=10.0`)
  - Lighting (`hsv_h=0.015`, `hsv_s=0.6`, `hsv_v=0.4`, Albumentations `RandomBrightnessContrast` + `CLAHE`)
  - Camera motion (`Albumentations.MotionBlur`, `blur_limit=(3, 9)`) to simulate walking camera shake
  - Mobile compression (`Albumentations.ImageCompression`) matching live JPEG frame streaming

## 3. Held-Out Test Set Results (Mask Metrics)
| Class | Mask mAP@50 | Mask mAP@50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
| `pothole` | 81.77% | 45.81% | 78.41% | 66.93% |
| `crack` | 82.40% | 51.78% | 90.89% | 75.00% |
| **All Classes (Mean)** | **82.08%** | **48.79%** | **84.65%** | **70.97%** |

### Per-Class Analysis
- **Pothole vs Crack:** Potholes form cohesive 2D regions with strong depth/shadow contrast, whereas cracks are thin, elongated, low-pixel-area structures where slight boundary offsets sharply penalize IoU (lowering `mAP@50-95` relative to `mAP@50`).

## 4. Inference Speed (FPS)
- **PyTorch (`best.pt` on `0`):** 14.91 ms/image (**67.08 FPS**)
- **ONNX (`best.onnx`):** 440.61 ms/image (**2.27 FPS**)

## 5. Submitted Artifacts
- `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, `test_predictions.jpg`
- `best.pt` (and `best.onnx` when exported)
- `metrics.json`
