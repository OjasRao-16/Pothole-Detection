"""SQLite persistence, road segment health aggregation, and GeoJSON/CSV exports."""

import csv
import io
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from app.dedup import RecentReport
from app.severity import road_health_index


class ReportStore:
    """Thread-safe SQLite store for road damage reports."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reports (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    severity TEXT NOT NULL,
                    severity_score INTEGER NOT NULL,
                    mask_area_pct REAL NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    gps_accuracy REAL,
                    image_url TEXT,
                    source TEXT NOT NULL DEFAULT 'live_camera',
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_reports_created ON reports(created_at DESC)"
            )
            conn.commit()

    def create_report(
        self,
        class_name: str,
        confidence: float,
        severity: str,
        severity_score: int,
        mask_area_pct: float,
        latitude: float | None = None,
        longitude: float | None = None,
        gps_accuracy: float | None = None,
        image_url: str | None = None,
        source: str = "live_camera",
        created_at: str | None = None,
    ) -> dict:
        ts = created_at or datetime.now(timezone.utc).isoformat()
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO reports (
                    class_name, confidence, severity, severity_score, mask_area_pct,
                    latitude, longitude, gps_accuracy, image_url, source, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    class_name.lower(),
                    round(float(confidence), 4),
                    severity.lower(),
                    int(severity_score),
                    round(float(mask_area_pct), 4),
                    latitude,
                    longitude,
                    gps_accuracy,
                    image_url,
                    source,
                    ts,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (cur.lastrowid,)).fetchone()
        return dict(row)

    def list_reports(
        self,
        class_name: str | None = None,
        severity: str | None = None,
        status: str | None = None,
        limit: int = 500,
    ) -> list[dict]:
        clauses = []
        params: list = []
        if class_name and class_name != "all":
            clauses.append("class_name = ?")
            params.append(class_name.lower())
        if severity and severity != "all":
            clauses.append("severity = ?")
            params.append(severity.lower())
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status.lower())

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        query = f"SELECT * FROM reports {where} ORDER BY id DESC LIMIT ?"
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_recent_for_dedup(self, limit: int = 100) -> list[RecentReport]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, class_name, latitude, longitude, created_at FROM reports ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result: list[RecentReport] = []
        for r in reversed(rows):
            try:
                ts = datetime.fromisoformat(r["created_at"]).timestamp()
            except ValueError:
                ts = 0.0
            result.append(
                RecentReport(
                    report_id=r["id"],
                    class_name=r["class_name"],
                    latitude=r["latitude"],
                    longitude=r["longitude"],
                    timestamp=ts,
                )
            )
        return result

    def update_status(self, report_id: int, status: str) -> dict | None:
        if status not in {"open", "verified", "resolved"}:
            raise ValueError(f"Unsupported status: {status}")
        with self._lock, closing(self._connect()) as conn:
            conn.execute("UPDATE reports SET status = ? WHERE id = ?", (status, report_id))
            conn.commit()
            row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return dict(row) if row else None

    def clear_reports(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM reports")
            conn.commit()
            return cur.rowcount

    def get_summary_stats(self) -> dict:
        reports = self.list_reports(limit=2000)
        counts = {
            "total": len(reports),
            "pothole": sum(1 for r in reports if r["class_name"] == "pothole"),
            "crack": sum(1 for r in reports if r["class_name"] == "crack"),
            "severe": sum(1 for r in reports if r["severity"] == "severe"),
            "moderate": sum(1 for r in reports if r["severity"] == "moderate"),
            "minor": sum(1 for r in reports if r["severity"] == "minor"),
            "open": sum(1 for r in reports if r["status"] == "open"),
            "resolved": sum(1 for r in reports if r["status"] == "resolved"),
        }
        active_sevs = [r["severity"] for r in reports if r["status"] != "resolved"]
        counts["road_health"] = road_health_index(active_sevs)

        # Cluster GPS points into ~45m grid zones for the Road Health Heatmap / Zone overlay
        cells: dict[tuple[float, float], list[dict]] = defaultdict(list)
        for r in reports:
            if r["latitude"] is not None and r["longitude"] is not None and r["status"] != "resolved":
                key = (round(r["latitude"], 3), round(r["longitude"], 3))
                cells[key].append(r)

        zones = []
        for _, grp in cells.items():
            avg_lat = sum(g["latitude"] for g in grp) / len(grp)
            avg_lon = sum(g["longitude"] for g in grp) / len(grp)
            health = road_health_index([g["severity"] for g in grp])
            zones.append(
                {
                    "latitude": round(avg_lat, 6),
                    "longitude": round(avg_lon, 6),
                    "count": len(grp),
                    "health": health,
                }
            )
        counts["road_zones"] = zones
        return counts

    def export_geojson(self) -> dict:
        reports = self.list_reports(limit=5000)
        features = []
        for r in reports:
            if r["latitude"] is None or r["longitude"] is None:
                continue
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [r["longitude"], r["latitude"]],
                    },
                    "properties": {
                        "id": r["id"],
                        "class_name": r["class_name"],
                        "confidence": r["confidence"],
                        "severity": r["severity"],
                        "severity_score": r["severity_score"],
                        "mask_area_pct": r["mask_area_pct"],
                        "status": r["status"],
                        "source": r["source"],
                        "image_url": r["image_url"],
                        "created_at": r["created_at"],
                    },
                }
            )
        return {"type": "FeatureCollection", "features": features}

    def export_csv(self) -> str:
        reports = self.list_reports(limit=5000)
        buf = io.StringIO()
        fieldnames = [
            "id",
            "class_name",
            "confidence",
            "severity",
            "severity_score",
            "mask_area_pct",
            "latitude",
            "longitude",
            "gps_accuracy",
            "status",
            "source",
            "image_url",
            "created_at",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for r in reports:
            writer.writerow({k: r.get(k) for k in fieldnames})
        return buf.getvalue()
