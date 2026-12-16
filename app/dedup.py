"""Spatial-temporal deduplication so one road defect across many frames creates one report."""

import math
import time
from dataclasses import dataclass
from threading import Lock


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 coordinates in meters."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@dataclass
class RecentReport:
    report_id: int
    class_name: str
    latitude: float | None
    longitude: float | None
    timestamp: float


@dataclass
class DedupDecision:
    is_duplicate: bool
    reason: str
    distance_m: float | None = None
    age_s: float | None = None
    matched_report_id: int | None = None


class ReportDeduplicator:
    """Suppresses repeat detections of the same class within a spatial radius and time window."""

    def __init__(self, distance_m: float = 10.0, cooldown_s: float = 20.0):
        self.distance_m = distance_m
        self.cooldown_s = cooldown_s
        self._recent: list[RecentReport] = []
        self._lock = Lock()

    def seed(self, records: list[RecentReport]) -> None:
        with self._lock:
            self._recent = list(records)[-200:]

    def check(
        self,
        class_name: str,
        latitude: float | None,
        longitude: float | None,
        now: float | None = None,
    ) -> DedupDecision:
        ts = now if now is not None else time.time()
        norm_class = class_name.lower()

        with self._lock:
            # Prune stale entries beyond 5x cooldown window (keep spatial memory briefly for slow walkers)
            retention = max(self.cooldown_s * 5, 120.0)
            self._recent = [r for r in self._recent if (ts - r.timestamp) <= retention]

            for prev in reversed(self._recent):
                if prev.class_name != norm_class:
                    continue
                age_s = ts - prev.timestamp

                # If both have GPS, require BOTH spatial proximity and temporal/spatial overlap:
                # 1) Within cooldown AND within distance_m -> definite duplicate from continuous frames
                # 2) Even after cooldown, if GPS barely moved (< distance_m * 0.6) within 3x cooldown -> still same spot
                if (
                    latitude is not None
                    and longitude is not None
                    and prev.latitude is not None
                    and prev.longitude is not None
                ):
                    dist = haversine_meters(latitude, longitude, prev.latitude, prev.longitude)
                    if dist <= self.distance_m and age_s <= self.cooldown_s:
                        return DedupDecision(
                            is_duplicate=True,
                            reason=f"Within {dist:.1f}m and {age_s:.1f}s of report #{prev.report_id}",
                            distance_m=round(dist, 2),
                            age_s=round(age_s, 2),
                            matched_report_id=prev.report_id,
                        )
                    if dist <= (self.distance_m * 0.5) and age_s <= (self.cooldown_s * 3.0):
                        return DedupDecision(
                            is_duplicate=True,
                            reason=f"Stationary GPS ({dist:.1f}m) within {age_s:.1f}s of report #{prev.report_id}",
                            distance_m=round(dist, 2),
                            age_s=round(age_s, 2),
                            matched_report_id=prev.report_id,
                        )
                elif age_s <= self.cooldown_s:
                    # Fallback when GPS is unavailable
                    return DedupDecision(
                        is_duplicate=True,
                        reason=f"No GPS; within {age_s:.1f}s cooldown of report #{prev.report_id}",
                        age_s=round(age_s, 2),
                        matched_report_id=prev.report_id,
                    )

        return DedupDecision(is_duplicate=False, reason="New unique defect")

    def register(
        self,
        report_id: int,
        class_name: str,
        latitude: float | None,
        longitude: float | None,
        now: float | None = None,
    ) -> None:
        ts = now if now is not None else time.time()
        with self._lock:
            self._recent.append(
                RecentReport(
                    report_id=report_id,
                    class_name=class_name.lower(),
                    latitude=latitude,
                    longitude=longitude,
                    timestamp=ts,
                )
            )
            if len(self._recent) > 300:
                self._recent = self._recent[-200:]
