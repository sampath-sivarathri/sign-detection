import base64
import json
import re
from typing import Any

from .paths import labels_path, model_path


DEFAULT_CLASSES = ["OPEN_PALM", "FIST", "THUMBS_UP", "PEACE", "OK"]


_MODEL = None
_CLASSES = None


def _missing_deps_error() -> dict[str, Any]:
    return {
        "ok": False,
        "status": 500,
        "error": "Missing dependencies. Install: pip install -r requirements.txt",
    }


def get_model_status() -> dict[str, Any]:
    mp = model_path()
    lp = labels_path()
    classes = DEFAULT_CLASSES
    if lp.exists():
        try:
            classes = json.loads(lp.read_text(encoding="utf-8"))
        except Exception:
            classes = DEFAULT_CLASSES
    return {
        "ok": True,
        "model_path": str(mp),
        "model_exists": mp.exists(),
        "labels_path": str(lp),
        "labels_exists": lp.exists(),
        "classes": classes,
    }


def _load_model():
    global _MODEL, _CLASSES

    if _MODEL is not None:
        return _MODEL, _CLASSES

    try:
        import tensorflow as tf
    except Exception:
        return None, None

    mp = model_path()
    if not mp.exists():
        return None, None

    _MODEL = tf.keras.models.load_model(mp)
    lp = labels_path()
    if lp.exists():
        try:
            loaded = json.loads(lp.read_text(encoding="utf-8"))
            if isinstance(loaded, list) and all(isinstance(x, str) for x in loaded):
                _CLASSES = loaded
            else:
                _CLASSES = DEFAULT_CLASSES
        except Exception:
            _CLASSES = DEFAULT_CLASSES
    else:
        _CLASSES = DEFAULT_CLASSES
    return _MODEL, _CLASSES


def _decode_data_url(data_url: str) -> bytes | None:
    m = re.match(r"^data:image\/[a-zA-Z0-9.+-]+;base64,(.+)$", data_url)
    if not m:
        return None
    try:
        return base64.b64decode(m.group(1), validate=True)
    except Exception:
        return None


def predict_from_data_url(data_url: str) -> dict[str, Any]:
    """
    Decode image bytes, preprocess with OpenCV, run CNN, return label.
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return _missing_deps_error()

    model, classes_ = _load_model()
    if model is None:
        return {
            "ok": False,
            "status": 503,
            "error": f"Model not found. Train/export it to {model_path()}",
        }

    raw = _decode_data_url(data_url)
    if raw is None:
        return {"ok": False, "status": 400, "error": "Invalid image data URL"}

    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return {"ok": False, "status": 400, "error": "Could not decode image"}

    # Preprocess: BGR -> RGB, resize, float32
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    x = rgb.astype("float32")  # model has Rescaling layer
    x = np.expand_dims(x, axis=0)

    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = classes_[idx] if 0 <= idx < len(classes_) else "UNKNOWN"

    return {
        "ok": True,
        "label": label,
        "confidence": conf,
        "probs": {classes_[i]: float(probs[i]) for i in range(len(classes_))},
    }

