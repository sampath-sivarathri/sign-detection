from __future__ import annotations

import argparse
import json
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def _has_any_images(data_dir: Path) -> bool:
    exts = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}
    if not data_dir.exists():
        return False
    for p in data_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            return True
    return False


def _build_model(*, tf, img_size: int, num_classes: int):
    data_augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ]
    )

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = data_augmentation(inputs)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(x)

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPool2D()(x)
        x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _train_from_collected(*, tf, data_dir: Path, img_size: int, batch_size: int):
    exts = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}
    class_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])

    class_to_files: dict[str, list[Path]] = {}
    for d in class_dirs:
        files = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        if files:
            class_to_files[d.name] = sorted(files)

    if len(class_to_files) < 2:
        counts = {k: len(v) for k, v in class_to_files.items()}
        raise SystemExit(
            "Not enough labeled data to train a classifier.\n"
            f"Found images per label: {counts}\n"
            "You need images in at least TWO labels (e.g. OPEN_PALM and FIST).\n"
            "Go back to the web UI and capture more frames for each label."
        )

    class_names = sorted(class_to_files.keys())
    file_paths: list[str] = []
    labels: list[int] = []
    for i, name in enumerate(class_names):
        for p in class_to_files[name]:
            file_paths.append(str(p))
            labels.append(i)

    total = len(file_paths)
    if total < 10:
        print(f"Warning: only {total} images total. Training will be poor; capture more frames.")

    AUTOTUNE = tf.data.AUTOTUNE
    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    ds = ds.shuffle(min(4096, total), seed=1337, reshuffle_each_iteration=True)

    def load_and_preprocess(path, label):
        img_bytes = tf.io.read_file(path)
        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size), method="bilinear")
        img = tf.cast(img, tf.float32)
        label = tf.cast(label, tf.int32)
        return img, label

    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)

    # Split with at least 1 validation sample when possible
    val_count = max(1, int(0.2 * total)) if total >= 5 else 0
    if val_count == 0:
        train_ds = ds.batch(batch_size).prefetch(AUTOTUNE)
        val_ds = None
    else:
        val_ds = ds.take(val_count).batch(batch_size).prefetch(AUTOTUNE)
        train_ds = ds.skip(val_count).batch(batch_size).prefetch(AUTOTUNE)

    model = _build_model(tf=tf, img_size=img_size, num_classes=len(class_names))
    # Switch to sparse labels to keep pipeline simple
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, class_names, train_ds, val_ds


def _train_from_tfds(*, tf, img_size: int, batch_size: int):
    """
    Best-effort fallback: tries common sign-language dataset builders if installed in TFDS.
    If none are available, raises SystemExit with guidance.
    """
    try:
        import tensorflow_datasets as tfds
    except Exception as e:
        raise SystemExit(
            "No images found in data/collected.\n"
            "Either collect images via the web UI or install TFDS fallback:\n"
            "  pip install tensorflow-datasets\n"
            f"Details: {e}"
        )

    candidates = [
        "sign_language_mnist",
        "asl_mnist",
        "sign_mnist",
    ]
    builder = None
    chosen = None
    for name in candidates:
        try:
            builder = tfds.builder(name)
            chosen = name
            break
        except Exception:
            continue

    if builder is None:
        raise SystemExit(
            "No images found in data/collected, and no built-in TFDS sign dataset was found.\n"
            "Do this instead:\n"
            "  1) Run the server, open the page, use Capture frame\n"
            "  2) Ensure data/collected/<LABEL>/*.jpg exists\n"
            "  3) Run: python train_cnn.py\n"
        )

    builder.download_and_prepare()
    ds = builder.as_dataset(as_supervised=True)

    # Prefer (train, test) splits if present; otherwise use 'train' only.
    train_split = "train" if "train" in builder.info.splits else list(builder.info.splits.keys())[0]
    test_split = "test" if "test" in builder.info.splits else train_split

    train_raw = tfds.load(chosen, split=train_split, as_supervised=True)
    test_raw = tfds.load(chosen, split=test_split, as_supervised=True)

    label_feature = builder.info.features.get("label")
    if hasattr(label_feature, "names") and isinstance(label_feature.names, list) and label_feature.names:
        class_names = [str(x) for x in label_feature.names]
    else:
        # Fallback: unknown names; use numeric labels
        num_classes = int(getattr(label_feature, "num_classes", 0) or 0)
        class_names = [str(i) for i in range(num_classes)] if num_classes else []

    if not class_names:
        # Infer from dataset cardinality of labels is non-trivial; give up with guidance.
        raise SystemExit(
            f"TFDS dataset '{chosen}' loaded, but class names could not be inferred.\n"
            "Use your own collected folder dataset instead."
        )

    def preprocess(image, label):
        # Ensure uint8 -> float32 and 3 channels
        image = tf.cast(image, tf.float32)
        if tf.rank(image) == 2:
            image = tf.expand_dims(image, axis=-1)
        if image.shape[-1] == 1:
            image = tf.repeat(image, repeats=3, axis=-1)
        image = tf.image.resize(image, (img_size, img_size), method="bilinear")
        label = tf.one_hot(tf.cast(label, tf.int32), depth=len(class_names))
        return image, label

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = (
        train_raw.shuffle(4096)
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )
    val_ds = (
        test_raw.map(preprocess, num_parallel_calls=AUTOTUNE)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    model = _build_model(tf=tf, img_size=img_size, num_classes=len(class_names))
    return model, class_names, train_ds, val_ds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        choices=["auto", "collected", "tfds"],
        default="auto",
        help="Training data source. 'auto' uses collected if present, else tries TFDS.",
    )
    args = parser.parse_args()

    import tensorflow as tf

    img_size = 224
    batch_size = 32

    data_dir = repo_root() / "data" / "collected"
    has_images = _has_any_images(data_dir)

    if args.source == "collected" and not has_images:
        raise SystemExit(
            f"No images found in {data_dir}.\n"
            "Run the server, open the page, and use Capture frame to collect images first."
        )

    if args.source == "tfds" or (args.source == "auto" and not has_images):
        print("No local images found. Falling back to TFDS (if available).")
        model, class_names, train_ds, val_ds = _train_from_tfds(
            tf=tf, img_size=img_size, batch_size=batch_size
        )
    else:
        model, class_names, train_ds, val_ds = _train_from_collected(
            tf=tf, data_dir=data_dir, img_size=img_size, batch_size=batch_size
        )

    print("Classes:", class_names)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=25,
        callbacks=callbacks,
    )

    out_dir = repo_root() / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sign_cnn.keras"
    model.save(out_path)
    print("Saved:", out_path)

    labels_path = out_dir / "sign_cnn.labels.json"
    labels_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print("Saved labels:", labels_path)


if __name__ == "__main__":
    main()

