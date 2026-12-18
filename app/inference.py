"""YOLOv8-seg inference wrapper (supports .pt and .onnx) with mask rendering & area-based severity."""

import base64
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from app.privacy import blur_sensitive_regions
from app.severity import classify_severity

CLASS_COLORS_BGR = {
    "pothole": (68, 68, 239),   # Coral/Red (#ef4444)
    "crack": (11, 158, 245),    # Amber (#f59e0b)
}
DEFAULT_COLOR_BGR = (234, 179, 8)


def polygon_area_pct(norm_poly: np.ndarray) -> float:
    """Compute percentage of image area enclosed by a normalized [0,1] Nx2 polygon (shoelace formula)."""
    if len(norm_poly) < 3:
        return 0.0
    x = norm_poly[:, 0]
    y = norm_poly[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return max(0.0, min(100.0, area * 100.0))


def render_detections(bgr_img: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Overlay semi-transparent segmentation masks, contours, and labels onto a BGR image."""
    annotated = bgr_img.copy()
    if not detections:
        return annotated

    ih, iw = annotated.shape[:2]
    overlay = annotated.copy()

    for det in detections:
        color = CLASS_COLORS_BGR.get(det["class_name"].lower(), DEFAULT_COLOR_BGR)
        poly_norm = det.get("polygon")
        if poly_norm:
            pts = np.round(np.array(poly_norm, dtype=np.float32) * np.array([iw, ih])).astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

    cv2.addWeighted(overlay, 0.38, annotated, 0.62, 0, annotated)

    for det in detections:
        color = CLASS_COLORS_BGR.get(det["class_name"].lower(), DEFAULT_COLOR_BGR)
        x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{det['class_name']} {det['confidence']*100:.0f}% [{det['severity'].upper()}]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        ty = max(th + 8, y1)
        cv2.rectangle(annotated, (x1, ty - th - 8), (x1 + tw + 10, ty), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 5, ty - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def encode_jpeg_base64(bgr_img: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass
class InferenceOutput:
    detections: list[dict]
    annotated_bgr: np.ndarray
    inference_ms: float
    privacy_stats: dict


class RoadDamageDetector:
    """Thread-safe YOLOv8 segmentation runner for .pt or .onnx weights."""

    def __init__(
        self,
        model_path: Path,
        imgsz: int = 640,
        default_conf: float = 0.30,
        lazy: bool = False,
    ):
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.default_conf = default_conf
        self._lock = Lock()
        self._model = None
        self.load_error: str | None = None
        if not lazy:
            self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            self.load_error = f"Model weights not found at {self.model_path}"
            return
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(self.model_path), task="segment")
            self.load_error = None
        except Exception as exc:
            self._model = None
            self.load_error = str(exc)

    def ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        with self._lock:
            if self._model is None:
                self._load()
        return self._model is not None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def reload(self, new_path: Path | None = None) -> bool:
        if new_path is not None:
            self.model_path = Path(new_path)
        with self._lock:
            self._load()
        return self.is_ready

    def predict_bgr(
        self,
        bgr_img: np.ndarray,
        conf: float | None = None,
        blur_privacy: bool = True,
        include_polygons: bool = True,
        render_overlay: bool = True,
    ) -> InferenceOutput:
        self.ensure_loaded()
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Segmentation model is not loaded")

        threshold = conf if conf is not None else self.default_conf
        work_img = bgr_img
        privacy_stats = {"faces_blurred": 0, "plates_blurred": 0}
        if blur_privacy:
            work_img, privacy_stats = blur_sensitive_regions(work_img)

        t0 = time.perf_counter()
        with self._lock:
            res = self._model.predict(
                source=work_img,
                imgsz=self.imgsz,
                conf=threshold,
                verbose=False,
            )[0]
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        ih, iw = work_img.shape[:2]
        detections: list[dict] = []
        boxes = res.boxes
        masks = res.masks

        if boxes is not None and len(boxes) > 0:
            for idx in range(len(boxes)):
                cls_id = int(boxes.cls[idx].item())
                cls_name = str(res.names.get(cls_id, cls_id)).lower()
                score = float(boxes.conf[idx].item())
                xyxy = [round(float(v), 1) for v in boxes.xyxy[idx].tolist()]

                poly_list: list[list[float]] = []
                area_pct = 0.0
                if masks is not None and idx < len(masks.xyn):
                    poly_arr = masks.xyn[idx]
                    if len(poly_arr) >= 3:
                        area_pct = polygon_area_pct(poly_arr)
                        if include_polygons:
                            # Downsample dense polygons for fast WebSocket/JSON transmission
                            step = max(1, len(poly_arr) // 60)
                            poly_list = [
                                [round(float(pt[0]), 4), round(float(pt[1]), 4)]
                                for pt in poly_arr[::step]
                            ]

                if area_pct <= 0.0:
                    bw = max(0.0, xyxy[2] - xyxy[0])
                    bh = max(0.0, xyxy[3] - xyxy[1])
                    area_pct = ((bw * bh) / max(iw * ih, 1)) * 100.0 * 0.65

                sev = classify_severity(cls_name, area_pct, score)
                detections.append(
                    {
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "confidence": round(score, 4),
                        "mask_area_pct": round(area_pct, 3),
                        "severity": sev.label,
                        "severity_score": sev.score,
                        "bbox_xyxy": xyxy,
                        "polygon": poly_list,
                    }
                )

        annotated = render_detections(work_img, detections) if render_overlay else work_img
        return InferenceOutput(
            detections=detections,
            annotated_bgr=annotated,
            inference_ms=inference_ms,
            privacy_stats=privacy_stats,
        )
