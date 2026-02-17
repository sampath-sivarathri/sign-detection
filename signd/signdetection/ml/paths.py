from pathlib import Path


def repo_root() -> Path:
    # D:/sign detection/signd/signdetection/ml/paths.py -> ... -> repo root
    return Path(__file__).resolve().parents[4]


def model_path() -> Path:
    return repo_root() / "models" / "sign_cnn.keras"


def labels_path() -> Path:
    return repo_root() / "models" / "sign_cnn.labels.json"


def collected_data_dir() -> Path:
    return repo_root() / "data" / "collected"

