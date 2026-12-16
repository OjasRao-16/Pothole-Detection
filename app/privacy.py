"""Privacy filter to blur faces and vehicle license plates before persisting road photos."""

from pathlib import Path

import cv2
import numpy as np


def _load_cascade(filename: str):
    path = Path(cv2.data.haarcascades) / filename
    if not path.exists():
        return None
    cascade = cv2.CascadeClassifier(str(path))
    return None if cascade.empty() else cascade


_FACE_CASCADE = _load_cascade("haarcascade_frontalface_default.xml")
_PLATE_CASCADE = _load_cascade("haarcascade_russian_plate_number.xml")


def _blur_region(img: np.ndarray, x: int, y: int, w: int, h: int) -> None:
    ih, iw = img.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    kx = max(15, (w // 3) | 1)
    ky = max(15, (h // 3) | 1)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (kx, ky), 0)


def blur_sensitive_regions(bgr_img: np.ndarray) -> tuple[np.ndarray, dict]:
    """Blur detected faces and plate-like boxes in upper 70% of frame; keep lower road intact."""
    out = bgr_img.copy()
    ih, iw = out.shape[:2]
    upper_limit = int(ih * 0.72)
    gray = cv2.cvtColor(out[:upper_limit, :], cv2.COLOR_BGR2GRAY)

    faces_count = 0
    plates_count = 0

    if _FACE_CASCADE is not None:
        faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
        for x, y, w, h in faces:
            _blur_region(out, int(x), int(y), int(w), int(h))
            faces_count += 1

    if _PLATE_CASCADE is not None:
        plates = _PLATE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 14))
        for x, y, w, h in plates:
            aspect = w / max(h, 1)
            if 1.8 <= aspect <= 6.0 and w <= iw * 0.45:
                _blur_region(out, int(x), int(y), int(w), int(h))
                plates_count += 1

    return out, {"faces_blurred": faces_count, "plates_blurred": plates_count}
