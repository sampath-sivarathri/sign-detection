from pathlib import Path


def repo_root() -> Path:
    # D:/sign detection/signd/signdetection/ml/paths.py -> repo root is 3 parents up:
    # ml -> signdetection -> signd -> <repo root>
    return Path(__file__).resolve().parents[3]


def legacy_root() -> Path:
    """
    Older buggy path resolution accidentally pointed at the drive root (e.g. D:\\).
    We keep this for backwards compatibility if you already collected data / trained there.
    """
    return Path(__file__).resolve().parents[4]


def _first_existing(primary: Path, fallback: Path) -> Path:
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    # Prefer primary location when neither exists (better UX + correct training target).
    return primary


def model_path() -> Path:
    return _first_existing(
        repo_root() / "models" / "sign_cnn.keras",
        legacy_root() / "models" / "sign_cnn.keras",
    )


def labels_path() -> Path:
    return _first_existing(
        repo_root() / "models" / "sign_cnn.labels.json",
        legacy_root() / "models" / "sign_cnn.labels.json",
    )


def collected_data_dir() -> Path:
    # Prefer repo-local data directory; fall back to legacy if it already exists.
    primary = repo_root() / "data" / "collected"
    fallback = legacy_root() / "data" / "collected"
    if primary.exists():
        return primary
    if fallback.exists():
        return fallback
    return primary

