"""Mask-area severity scoring and road segment health calculation."""

from dataclasses import dataclass

# Class-specific mask coverage thresholds (% of total frame area)
_THRESHOLDS = {
    "pothole": {"moderate": 1.5, "severe": 5.0, "weight": 1.25},
    "crack": {"moderate": 0.6, "severe": 2.2, "weight": 0.90},
}
_DEFAULT_THRESHOLD = {"moderate": 1.2, "severe": 4.0, "weight": 1.0}


@dataclass(frozen=True)
class SeverityResult:
    label: str  # "minor" | "moderate" | "severe"
    score: int  # 1..100


def classify_severity(class_name: str, mask_area_pct: float, confidence: float = 1.0) -> SeverityResult:
    """Map segmentation mask coverage (%) and class to minor/moderate/severe + 1..100 score."""
    cfg = _THRESHOLDS.get(class_name.lower(), _DEFAULT_THRESHOLD)
    if mask_area_pct >= cfg["severe"]:
        label = "severe"
    elif mask_area_pct >= cfg["moderate"]:
        label = "moderate"
    else:
        label = "minor"

    normalized = min(1.0, mask_area_pct / max(cfg["severe"] * 1.4, 0.01))
    raw_score = (20.0 + 75.0 * normalized) * cfg["weight"] * (0.7 + 0.3 * confidence)
    score = max(10, min(100, round(raw_score)))
    return SeverityResult(label=label, score=score)


def road_health_index(severities: list[str]) -> dict:
    """Compute a 0-100 Road Health Index (100 = pristine) and condition tier for a set of detections."""
    if not severities:
        return {"index": 100, "tier": "Good", "color": "#10b981"}

    penalties = {"minor": 6, "moderate": 15, "severe": 28}
    total_penalty = sum(penalties.get(s, 10) for s in severities)
    index = max(0, 100 - min(100, total_penalty))
    if index >= 75:
        return {"index": index, "tier": "Good", "color": "#10b981"}
    if index >= 45:
        return {"index": index, "tier": "Fair", "color": "#f59e0b"}
    return {"index": index, "tier": "Critical", "color": "#ef4444"}
