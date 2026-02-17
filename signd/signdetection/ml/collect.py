import base64
import re
import time
from typing import Any

from .paths import collected_data_dir


def _decode_data_url(data_url: str) -> bytes | None:
    m = re.match(r"^data:image\/[a-zA-Z0-9.+-]+;base64,(.+)$", data_url)
    if not m:
        return None
    try:
        return base64.b64decode(m.group(1), validate=True)
    except Exception:
        return None


def save_labeled_frame(*, image_data_url: str, label: str) -> dict[str, Any]:
    try:
        import cv2
        import numpy as np
    except Exception:
        return {
            "ok": False,
            "status": 500,
            "error": "Missing dependencies. Install: pip install -r requirements.txt",
        }

    raw = _decode_data_url(image_data_url)
    if raw is None:
        return {"ok": False, "status": 400, "error": "Invalid image data URL"}

    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return {"ok": False, "status": 400, "error": "Could not decode image"}

    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", label.strip()) or "UNKNOWN"
    out_dir = collected_data_dir() / safe
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{int(time.time() * 1000)}.jpg"
    out_path = out_dir / filename

    ok = cv2.imwrite(str(out_path), bgr)
    if not ok:
        return {"ok": False, "status": 500, "error": "Failed to write image"}

    return {"ok": True, "path": str(out_path), "label": safe}

