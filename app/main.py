"""FastAPI backend for RoadGuard AI — live segmentation, GPS deduplication, and map dashboard."""

import asyncio
import base64
import json
import os
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import settings
from app.dedup import ReportDeduplicator
from app.inference import RoadDamageDetector, encode_jpeg_base64, render_detections
from app.privacy import blur_sensitive_regions
from app.severity import classify_severity
from app.storage import ReportStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
CAPTURES_DIR = settings.captures_dir
SEVERITY_RANK = {"minor": 1, "moderate": 2, "severe": 3}

store = ReportStore(settings.db_path)
dedup = ReportDeduplicator(
    distance_m=settings.dedup_distance_m,
    cooldown_s=settings.dedup_cooldown_s,
)
detector = RoadDamageDetector(
    model_path=settings.model_path,
    imgsz=settings.imgsz,
    default_conf=settings.conf_threshold,
    lazy=True,
)


class DashboardHub:
    """Manages active WebSocket subscribers for zero-refresh live map updates."""

    def __init__(self):
        self._clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        msg = json.dumps(payload)
        for client in list(self._clients):
            try:
                await client.send_text(msg)
            except Exception:
                dead.append(client)
        for client in dead:
            self._clients.discard(client)


    async def close_all(self) -> None:
        for client in list(self._clients):
            try:
                await client.close()
            except Exception:
                pass
        self._clients.clear()


hub = DashboardHub()


@asynccontextmanager
async def lifespan(_: FastAPI):
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    dedup.seed(store.get_recent_for_dedup(limit=100))
    asyncio.create_task(asyncio.to_thread(detector.ensure_loaded))
    yield
    await hub.close_all()


app = FastAPI(
    title="RoadGuard AI — Real-Time Pothole & Crack Segmentation API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")
    return img


def _decode_b64_image(b64_str: str) -> np.ndarray:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return _decode_image_bytes(raw)


def _save_capture(bgr_img: np.ndarray) -> str:
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex[:16]}.jpg"
    out_path = CAPTURES_DIR / filename
    cv2.imwrite(str(out_path), bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return f"/static/captures/{filename}"


def _pick_primary_detection(detections: list[dict]) -> dict:
    return max(
        detections,
        key=lambda d: (SEVERITY_RANK.get(d["severity"], 0), d["confidence"]),
    )


async def _try_record_detection(
    primary: dict,
    annotated_bgr: np.ndarray,
    latitude: float | None,
    longitude: float | None,
    gps_accuracy: float | None,
    source: str,
    created_at: str | None = None,
) -> tuple[dict | None, dict]:
    decision = dedup.check(primary["class_name"], latitude, longitude)
    dedup_payload = {
        "is_duplicate": decision.is_duplicate,
        "reason": decision.reason,
        "distance_m": decision.distance_m,
        "age_s": decision.age_s,
        "matched_report_id": decision.matched_report_id,
    }
    if decision.is_duplicate:
        return None, dedup_payload

    image_url = _save_capture(annotated_bgr)
    report = store.create_report(
        class_name=primary["class_name"],
        confidence=primary["confidence"],
        severity=primary["severity"],
        severity_score=primary["severity_score"],
        mask_area_pct=primary["mask_area_pct"],
        latitude=latitude,
        longitude=longitude,
        gps_accuracy=gps_accuracy,
        image_url=image_url,
        source=source,
        created_at=created_at,
    )
    dedup.register(report["id"], report["class_name"], latitude, longitude)
    stats = store.get_summary_stats()
    await hub.broadcast({"type": "report_created", "report": report, "stats": stats})

    relay_url = os.getenv("RELAY_DASHBOARD_URL", "").rstrip("/")
    if relay_url:
        asyncio.create_task(
            asyncio.to_thread(_relay_report_to_cloud, relay_url, report, annotated_bgr)
        )
    return report, dedup_payload


def _relay_report_to_cloud(relay_url: str, report: dict, annotated_bgr: np.ndarray) -> None:
    """Forward a confirmed detection from a fast local/GPU runner to the public Render dashboard."""
    try:
        payload = json.dumps(
            {
                "items": [
                    {
                        "class_name": report["class_name"],
                        "confidence": report["confidence"],
                        "mask_area_pct": report["mask_area_pct"],
                        "severity": report["severity"],
                        "latitude": report["latitude"],
                        "longitude": report["longitude"],
                        "gps_accuracy": report["gps_accuracy"],
                        "image_base64": encode_jpeg_base64(annotated_bgr, quality=82),
                        "created_at": report["created_at"],
                        "blur_privacy": False,
                        "source": report.get("source", "live_camera"),
                    }
                ]
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{relay_url}/api/reports/sync",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health():
    stats = store.get_summary_stats()
    return {
        "status": "ok",
        "model_loaded": detector.is_ready,
        "model_path": str(detector.model_path),
        "load_error": detector.load_error,
        "total_reports": stats["total"],
        "dedup_distance_m": settings.dedup_distance_m,
        "dedup_cooldown_s": settings.dedup_cooldown_s,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    gps_accuracy: float | None = Form(default=None),
    conf: float | None = Form(default=None),
    save_report: bool = Form(default=False),
    blur_privacy: bool = Form(default=settings.blur_privacy),
):
    """Run YOLOv8-seg pothole & crack segmentation on an uploaded image."""
    if not detector.ensure_loaded():
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded ({detector.load_error}). Train or place best.pt/best.onnx first.",
        )

    raw = await file.read()
    bgr = _decode_image_bytes(raw)
    result = detector.predict_bgr(bgr, conf=conf, blur_privacy=blur_privacy)

    max_sev = None
    report = None
    dedup_info = None
    if result.detections:
        primary = _pick_primary_detection(result.detections)
        max_sev = primary["severity"]
        if save_report:
            report, dedup_info = await _try_record_detection(
                primary=primary,
                annotated_bgr=result.annotated_bgr,
                latitude=latitude,
                longitude=longitude,
                gps_accuracy=gps_accuracy,
                source="upload",
            )

    fps_est = round(1000.0 / result.inference_ms, 2) if result.inference_ms > 0 else 0.0
    return {
        "count": len(result.detections),
        "max_severity": max_sev,
        "detections": result.detections,
        "inference_ms": result.inference_ms,
        "fps_estimate": fps_est,
        "privacy_stats": result.privacy_stats,
        "latitude": latitude,
        "longitude": longitude,
        "annotated_image_base64": encode_jpeg_base64(result.annotated_bgr),
        "report": report,
        "dedup": dedup_info,
    }


class OfflineReportItem(BaseModel):
    class_name: Literal["pothole", "crack"] | None = None
    confidence: float | None = None
    mask_area_pct: float | None = None
    severity: Literal["minor", "moderate", "severe"] | None = None
    latitude: float | None = None
    longitude: float | None = None
    gps_accuracy: float | None = None
    image_base64: str
    created_at: str | None = None
    blur_privacy: bool = True
    source: Literal["live_camera", "upload", "offline_sync"] = "offline_sync"


class OfflineSyncRequest(BaseModel):
    items: list[OfflineReportItem]


@app.post("/api/reports/sync")
async def sync_offline_reports(payload: OfflineSyncRequest):
    """Sync reports queued offline on the phone once internet connectivity returns."""
    synced = []
    skipped = []
    for idx, item in enumerate(payload.items):
        bgr = _decode_b64_image(item.image_base64)
        if item.class_name is None:
            if not detector.is_ready:
                skipped.append({"index": idx, "reason": "Model not loaded for raw offline inference"})
                continue
            res = detector.predict_bgr(bgr, blur_privacy=item.blur_privacy)
            if not res.detections:
                skipped.append({"index": idx, "reason": "No potholes or cracks detected"})
                continue
            primary = _pick_primary_detection(res.detections)
            save_bgr = res.annotated_bgr
        else:
            save_bgr = bgr
            if item.blur_privacy:
                save_bgr, _ = blur_sensitive_regions(save_bgr)
            conf_val = item.confidence if item.confidence is not None else 0.75
            area_val = item.mask_area_pct if item.mask_area_pct is not None else 1.5
            sev = classify_severity(item.class_name, area_val, conf_val)
            primary = {
                "class_name": item.class_name,
                "confidence": conf_val,
                "mask_area_pct": area_val,
                "severity": item.severity or sev.label,
                "severity_score": sev.score,
            }

        report, dedup_info = await _try_record_detection(
            primary=primary,
            annotated_bgr=save_bgr,
            latitude=item.latitude,
            longitude=item.longitude,
            gps_accuracy=item.gps_accuracy,
            source=item.source,
            created_at=item.created_at,
        )
        if report:
            synced.append(report)
        else:
            skipped.append({"index": idx, "dedup": dedup_info})

    return {"synced_count": len(synced), "skipped_count": len(skipped), "synced": synced, "skipped": skipped}


@app.get("/api/reports")
async def get_reports(
    class_name: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=2000),
):
    reports = store.list_reports(class_name=class_name, severity=severity, status=status, limit=limit)
    stats = store.get_summary_stats()
    return {"reports": reports, "stats": stats}


class StatusUpdate(BaseModel):
    status: Literal["open", "verified", "resolved"]


@app.patch("/api/reports/{report_id}")
async def patch_report_status(report_id: int, body: StatusUpdate):
    updated = store.update_status(report_id, body.status)
    if not updated:
        raise HTTPException(status_code=404, detail="Report not found")
    stats = store.get_summary_stats()
    await hub.broadcast({"type": "report_updated", "report": updated, "stats": stats})
    return {"report": updated, "stats": stats}


@app.delete("/api/reports")
async def delete_all_reports():
    """Clear stored reports and reset deduplication memory before a fresh walk."""
    deleted = store.clear_reports()
    dedup.seed([])
    for f in CAPTURES_DIR.glob("*.jpg"):
        f.unlink(missing_ok=True)
    stats = store.get_summary_stats()
    await hub.broadcast({"type": "init", "reports": [], "stats": stats})
    return {"deleted": deleted}


@app.get("/api/reports/export/geojson")
async def export_geojson():
    return JSONResponse(
        content=store.export_geojson(),
        headers={"Content-Disposition": 'attachment; filename="road_damage_reports.geojson"'},
    )


@app.get("/api/reports/export/csv")
async def export_csv():
    return Response(
        content=store.export_csv(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="road_damage_reports.csv"'},
    )


@app.websocket("/ws/dashboard")
async def ws_dashboard(websocket: WebSocket):
    await hub.connect(websocket)
    try:
        await websocket.send_text(
            json.dumps(
                {
                    "type": "init",
                    "reports": store.list_reports(limit=500),
                    "stats": store.get_summary_stats(),
                }
            )
        )
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(websocket)
    except Exception:
        hub.disconnect(websocket)


@app.websocket("/ws/detect")
async def ws_detect(websocket: WebSocket):
    """Low-latency phone camera frame stream returning live mask polygons and auto-reporting."""
    await websocket.accept()
    try:
        while True:
            raw_msg = await websocket.receive_text()
            msg = json.loads(raw_msg)

            if not detector.ensure_loaded():
                await websocket.send_text(
                    json.dumps({"error": f"Model not loaded: {detector.load_error}"})
                )
                continue

            frame_b64 = msg.get("frame_b64", "")
            if not frame_b64:
                continue

            bgr = _decode_b64_image(frame_b64)
            ih, iw = bgr.shape[:2]
            conf = msg.get("conf")
            blur = bool(msg.get("blur_privacy", settings.blur_privacy))
            auto_report = bool(msg.get("auto_report", True))
            lat = msg.get("latitude")
            lon = msg.get("longitude")
            acc = msg.get("gps_accuracy")

            # Skip privacy/overlay work on raw detection frames unless we actually save a report
            result = detector.predict_bgr(
                bgr,
                conf=conf,
                blur_privacy=False,
                include_polygons=True,
                render_overlay=False,
            )

            report_event = None
            dedup_info = None
            if result.detections and auto_report:
                primary = _pick_primary_detection(result.detections)
                decision = dedup.check(primary["class_name"], lat, lon)
                dedup_info = {
                    "is_duplicate": decision.is_duplicate,
                    "reason": decision.reason,
                    "distance_m": decision.distance_m,
                    "age_s": decision.age_s,
                    "matched_report_id": decision.matched_report_id,
                }
                if not decision.is_duplicate:
                    save_bgr = bgr
                    if blur:
                        save_bgr, _ = blur_sensitive_regions(save_bgr)
                    annotated = render_detections(save_bgr, result.detections)
                    report_event, dedup_info = await _try_record_detection(
                        primary=primary,
                        annotated_bgr=annotated,
                        latitude=lat,
                        longitude=lon,
                        gps_accuracy=acc,
                        source="live_camera",
                    )

            fps_est = round(1000.0 / result.inference_ms, 1) if result.inference_ms > 0 else 0.0
            await websocket.send_text(
                json.dumps(
                    {
                        "detections": result.detections,
                        "image_width": iw,
                        "image_height": ih,
                        "inference_ms": result.inference_ms,
                        "fps_estimate": fps_est,
                        "report_event": report_event,
                        "dedup_info": dedup_info,
                    }
                )
            )
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
