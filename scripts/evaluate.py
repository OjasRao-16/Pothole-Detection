"""Evaluate a trained YOLOv8 segmentation model on the held-out test split and export submission artifacts."""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import YAML


def resolve_data_yaml(data_yaml: Path, out_dir: Path) -> Path:
    """Resolve dataset root relative to data_yaml so evaluation works from any CWD."""
    cfg = YAML.load(data_yaml)
    dataset_root = data_yaml.resolve().parent
    if (dataset_root / "train" / "images").exists():
        cfg["path"] = dataset_root.as_posix()
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = out_dir / "resolved_data.yaml"
    YAML.save(resolved_path, cfg)
    return resolved_path


def benchmark_fps(model: YOLO, image_paths: list[Path], imgsz: int, device: str, warmup: int = 5) -> dict:
    """Measure end-to-end inference latency (ms) and FPS on sample test images."""
    if not image_paths:
        return {"images_benchmarked": 0, "avg_ms": 0.0, "fps": 0.0}

    sample = image_paths[: min(50, len(image_paths))]
    for path in sample[: min(warmup, len(sample))]:
        model.predict(source=str(path), imgsz=imgsz, device=device, verbose=False)

    t0 = time.perf_counter()
    for path in sample:
        model.predict(source=str(path), imgsz=imgsz, device=device, verbose=False)
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / len(sample)) * 1000.0
    fps = len(sample) / elapsed if elapsed > 0 else 0.0
    return {
        "images_benchmarked": len(sample),
        "avg_ms": round(avg_ms, 2),
        "fps": round(fps, 2),
    }


def save_test_predictions_grid(
    model: YOLO,
    image_paths: list[Path],
    out_path: Path,
    imgsz: int,
    device: str,
    conf: float = 0.25,
    max_images: int = 6,
) -> None:
    """Render a 2x3 visual grid of test images with predicted segmentation masks."""
    if not image_paths:
        return

    selected = image_paths[:max_images]
    tiles = []
    tile_w, tile_h = 640, 480
    for path in selected:
        res = model.predict(source=str(path), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        plotted = res.plot(boxes=True, masks=True)
        tiles.append(cv2.resize(plotted, (tile_w, tile_h)))

    while len(tiles) < max_images:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))

    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, max_images, 3)]
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def _extract_metrics_summary(metrics, class_names: dict[int, str]) -> dict:
    """Extract overall and per-class mask & box metrics from Ultralytics SegmentMetrics."""
    per_class = {}
    for cls_idx, cls_name in class_names.items():
        mp, mr, map50, map50_95 = metrics.seg.class_result(cls_idx)
        bp, br, bap50, bap50_95 = metrics.box.class_result(cls_idx)
        per_class[cls_name] = {
            "mask_precision": round(float(mp), 4),
            "mask_recall": round(float(mr), 4),
            "mask_mAP50": round(float(map50), 4),
            "mask_mAP50_95": round(float(map50_95), 4),
            "box_mAP50": round(float(bap50), 4),
            "box_mAP50_95": round(float(bap50_95), 4),
        }

    return {
        "overall": {
            "mask_precision": round(float(metrics.seg.mp), 4),
            "mask_recall": round(float(metrics.seg.mr), 4),
            "mask_mAP50": round(float(metrics.seg.map50), 4),
            "mask_mAP50_95": round(float(metrics.seg.map), 4),
            "box_mAP50": round(float(metrics.box.map50), 4),
            "box_mAP50_95": round(float(metrics.box.map), 4),
        },
        "per_class": per_class,
        "speed_ms": {k: round(float(v), 2) for k, v in metrics.speed.items()},
    }


def write_training_report(
    report_path: Path,
    summary: dict,
    train_meta: dict,
    dataset_stats: dict | None,
) -> None:
    """Generate training_report.md populated with verified test metrics and run metadata."""
    overall = summary["overall"]
    per_class = summary["per_class"]
    fps_pt = summary.get("fps_pytorch", {})
    fps_onnx = summary.get("fps_onnx", {})

    rows = []
    for cls_name, vals in per_class.items():
        rows.append(
            f"| `{cls_name}` | {vals['mask_mAP50']*100:.2f}% | {vals['mask_mAP50_95']*100:.2f}% "
            f"| {vals['mask_precision']*100:.2f}% | {vals['mask_recall']*100:.2f}% |"
        )
    rows.append(
        f"| **All Classes (Mean)** | **{overall['mask_mAP50']*100:.2f}%** | **{overall['mask_mAP50_95']*100:.2f}%** "
        f"| **{overall['mask_precision']*100:.2f}%** | **{overall['mask_recall']*100:.2f}%** |"
    )

    stats_block = ""
    if dataset_stats:
        lines = ["| Split | Images | Groups | Pothole Instances | Crack Instances |", "|---|---:|---:|---:|---:|"]
        for split in ("train", "valid", "test"):
            if split in dataset_stats:
                s = dataset_stats[split]
                inst = s.get("instances", {})
                lines.append(
                    f"| {split} | {s['images']} | {s['groups']} | {inst.get('pothole', 0)} | {inst.get('crack', 0)} |"
                )
        stats_block = "\n".join(lines)

    report = f"""# Training Report — YOLOv8s-seg Road Damage Segmentation

## 1. Datasets & Leakage-Free Split
- **Potholes:** `project-uyrxf/potholes-detection-segmentation` (Roboflow, v1, CC BY 4.0)
- **Cracks:** `segmentation-4wezy/crack-segmentation-t1oqy` (Roboflow, v9, CC BY 4.0)
- **Combination & Split Strategy:** Merged into 2 classes (`0: pothole`, `1: crack`). Augmented copies (`.rf.` stem matching) and perceptual-hash duplicates (`imagehash.phash`) were grouped via Union-Find **before** splitting 70% train / 20% valid / 10% test so no augmented variant of a test/val image appears in training.

{stats_block}

## 2. Model & Training Configuration
- **Architecture:** `{train_meta.get('model', 'yolov8s-seg.pt')}` (COCO pretrained weights, fine-tuned)
- **Hardware / Environment:** `{train_meta.get('hardware', 'unknown')}`
- **Image Size / Batch:** `{train_meta.get('imgsz', 640)}` px, batch `{train_meta.get('batch', 16)}`
- **Epochs Requested / Completed:** `{train_meta.get('epochs_requested', 'N/A')}` / `{train_meta.get('epochs_completed', 'N/A')}`
- **Stop Reason:** {train_meta.get('stop_reason', 'Completed training schedule')}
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
{chr(10).join(rows)}

### Per-Class Analysis
- **Pothole vs Crack:** Potholes form cohesive 2D regions with strong depth/shadow contrast, whereas cracks are thin, elongated, low-pixel-area structures where slight boundary offsets sharply penalize IoU (lowering `mAP@50-95` relative to `mAP@50`).

## 4. Inference Speed (FPS)
- **PyTorch (`best.pt` on `{train_meta.get('eval_device', 'cpu')}`):** {fps_pt.get('avg_ms', 0.0)} ms/image (**{fps_pt.get('fps', 0.0)} FPS**)
- **ONNX (`best.onnx`):** {fps_onnx.get('avg_ms', 'N/A')} ms/image (**{fps_onnx.get('fps', 'N/A')} FPS**)

## 5. Submitted Artifacts
- `results.png`, `confusion_matrix.png`, `val_predictions.jpg`, `test_predictions.jpg`
- `best.pt` (and `best.onnx` when exported)
- `metrics.json`
"""
    report_path.write_text(report, encoding="utf-8")


def evaluate_and_export(
    weights_path: Path,
    data_yaml: Path,
    run_dir: Path | None = None,
    artifacts_dir: Path = Path("artifacts/training"),
    imgsz: int = 640,
    device: str = "cpu",
    onnx_path: Path | None = None,
    train_meta: dict | None = None,
) -> dict:
    """Run test evaluation, generate visual predictions, and export required artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml = resolve_data_yaml(data_yaml, artifacts_dir / "_tmp")
    cfg = YAML.load(resolved_yaml)
    test_images_dir = Path(cfg["path"]) / cfg["test"]
    test_images = sorted(p for p in test_images_dir.iterdir() if p.is_file())

    model = YOLO(str(weights_path))
    test_metrics = model.val(
        data=str(resolved_yaml),
        split="test",
        imgsz=imgsz,
        device=device,
        plots=True,
        project=str(artifacts_dir.resolve()),
        name="test_eval",
        exist_ok=True,
    )
    eval_dir = Path(getattr(test_metrics, "save_dir", artifacts_dir / "test_eval"))

    summary = _extract_metrics_summary(test_metrics, model.names)
    summary["fps_pytorch"] = benchmark_fps(model, test_images, imgsz=imgsz, device=device)

    if onnx_path and onnx_path.exists():
        onnx_model = YOLO(str(onnx_path), task="segment")
        summary["fps_onnx"] = benchmark_fps(onnx_model, test_images, imgsz=imgsz, device="cpu")

    save_test_predictions_grid(
        model, test_images, artifacts_dir / "test_predictions.jpg", imgsz=imgsz, device=device
    )

    # Copy required artifacts from training run_dir (or test_eval fallback)
    shutil.copy2(weights_path, artifacts_dir / "best.pt")
    if onnx_path and onnx_path.exists():
        shutil.copy2(onnx_path, artifacts_dir / "best.onnx")

    source_dirs = [d for d in (run_dir, eval_dir) if d and d.exists()]
    for filename, target_name in [
        ("results.png", "results.png"),
        ("confusion_matrix.png", "confusion_matrix.png"),
        ("val_batch0_pred.jpg", "val_predictions.jpg"),
    ]:
        for src_dir in source_dirs:
            candidate = src_dir / filename
            if candidate.exists():
                shutil.copy2(candidate, artifacts_dir / target_name)
                break

    stats_path = data_yaml.resolve().parent / "dataset_stats.json"
    dataset_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None

    meta = dict(train_meta or {})
    meta.setdefault("eval_device", device)
    meta.setdefault("imgsz", imgsz)
    (artifacts_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_training_report(artifacts_dir / "training_report.md", summary, meta, dataset_stats)

    tmp_dir = artifacts_dir / "_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8-seg model on test set")
    parser.add_argument("--weights", type=Path, default=Path("artifacts/training/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"))
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--onnx", type=Path, default=None)
    args = parser.parse_args()

    summary = evaluate_and_export(
        weights_path=args.weights,
        data_yaml=args.data,
        run_dir=args.run_dir,
        artifacts_dir=args.artifacts_dir,
        imgsz=args.imgsz,
        device=args.device,
        onnx_path=args.onnx,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
