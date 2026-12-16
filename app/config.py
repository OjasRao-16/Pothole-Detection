"""Application configuration resolved from environment variables."""

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve_default_model() -> Path:
    candidates = [
        BASE_DIR / "artifacts" / "training" / "best.onnx",
        BASE_DIR / "artifacts" / "training" / "best.pt",
        BASE_DIR / "models" / "best.onnx",
        BASE_DIR / "models" / "best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[1]


@dataclass(frozen=True)
class Settings:
    model_path: Path = Path(os.getenv("MODEL_PATH", str(_resolve_default_model())))
    db_path: Path = Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "reports.db")))
    captures_dir: Path = Path(
        os.getenv("CAPTURES_DIR", str(BASE_DIR / "app" / "static" / "captures"))
    )
    imgsz: int = int(os.getenv("IMGSZ", "640"))
    conf_threshold: float = float(os.getenv("CONF_THRESHOLD", "0.30"))
    dedup_distance_m: float = float(os.getenv("DEDUP_DISTANCE_METERS", "10.0"))
    dedup_cooldown_s: float = float(os.getenv("DEDUP_COOLDOWN_SECONDS", "20.0"))
    blur_privacy: bool = os.getenv("BLUR_PRIVACY", "true").lower() in {"1", "true", "yes"}


settings = Settings()
