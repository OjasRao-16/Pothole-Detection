"""Train YOLOv8s-seg on merged pothole & crack dataset with road-walking augmentations."""

import argparse
import csv
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate_and_export, resolve_data_yaml


def build_albumentations():
    """Build road-walking augmentations (motion blur, lighting, compression) if installed."""
    try:
        import albumentations as A
    except ImportError:
        print("WARNING: albumentations is not installed; skipping MotionBlur/CLAHE custom transforms.")
        return None

    return [
        A.MotionBlur(blur_limit=(3, 9), p=0.35),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.40),
        A.CLAHE(clip_limit=2.0, p=0.20),
        A.ImageCompression(quality_range=(65, 95), p=0.20),
    ]


def hardware_label(device: str) -> str:
    if device != "cpu" and torch.cuda.is_available():
        return f"GPU: {torch.cuda.get_device_name(0)}"
    return "CPU"


def count_completed_epochs(results_csv: Path) -> int:
    if not results_csv.exists():
        return 0
    with results_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8s-seg for pothole and crack segmentation")
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"))
    parser.add_argument("--model", default="yolov8s-seg.pt")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=Path("runs/segment"))
    parser.add_argument("--name", default="road_damage_yolov8s_seg")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--no-onnx", action="store_true", help="Skip ONNX export after training")
    parser.add_argument("--allow-short", action="store_true", help="Allow <50 epochs (for smoke tests only)")
    args = parser.parse_args()

    if args.epochs < 50 and not args.allow_short:
        raise ValueError("Training requires at least 50 epochs for convergence. Pass --allow-short only for smoke tests.")

    run_dir = args.project.resolve() / args.name
    resolved_yaml = resolve_data_yaml(args.data, run_dir)
    custom_augs = build_albumentations()

    model = YOLO(args.model)
    train_kwargs = dict(
        data=str(resolved_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        # Road-walking geometric & lighting augmentations
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,
        scale=0.5,
        translate=0.1,
        degrees=10.0,
        seed=42,
        plots=True,
    )
    if custom_augs is not None:
        train_kwargs["augmentations"] = custom_augs

    model.train(**train_kwargs)
    actual_run_dir = Path(getattr(model.trainer, "save_dir", run_dir))

    best_weights = actual_run_dir / "weights" / "best.pt"
    if not best_weights.exists():
        best_weights = actual_run_dir / "weights" / "last.pt"

    onnx_path = None
    if not args.no_onnx:
        best_model = YOLO(str(best_weights))
        exported = best_model.export(format="onnx", imgsz=args.imgsz, simplify=True)
        onnx_path = Path(exported)

    epochs_done = count_completed_epochs(actual_run_dir / "results.csv")
    stop_reason = (
        f"Completed all {args.epochs} epochs"
        if epochs_done >= args.epochs
        else f"Early stopping triggered at epoch {epochs_done} (patience={args.patience})"
    )

    train_meta = {
        "model": args.model,
        "hardware": hardware_label(args.device),
        "eval_device": args.device,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "epochs_requested": args.epochs,
        "epochs_completed": epochs_done,
        "stop_reason": stop_reason,
    }

    summary = evaluate_and_export(
        weights_path=best_weights,
        data_yaml=args.data,
        run_dir=actual_run_dir,
        artifacts_dir=args.artifacts_dir,
        imgsz=args.imgsz,
        device=args.device,
        onnx_path=onnx_path,
        train_meta=train_meta,
    )
    print("\nTraining & test evaluation complete. Summary:")
    print(summary)


if __name__ == "__main__":
    main()
