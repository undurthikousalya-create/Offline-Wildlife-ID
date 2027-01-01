from pathlib import Path
import joblib
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch
import torch.nn as nn
from torchvision import models

BASE_DIR = Path(".")
OUT_PATH = Path("models/wildlife_svm.joblib")
CLASS_DIRS = {
    "leopard": BASE_DIR / "leopard_dataset",
    "lion": BASE_DIR / "lion_dataset",
    "tiger": BASE_DIR / "tiger_dataset",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def iter_images(folder: Path):
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def extract_features(class_dirs: dict[str, Path]):
    weights = models.ResNet50_Weights.DEFAULT
    backbone = models.resnet50(weights=weights)
    backbone.fc = nn.Identity()  # type: ignore[assignment]
    backbone.eval()
    preprocess = weights.transforms()

    features = []
    labels = []

    for label_idx, (class_name, class_dir) in enumerate(class_dirs.items()):
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        count = 0
        for img_path in iter_images(class_dir):
            with Image.open(img_path) as img:
                tensor = preprocess(img.convert("RGB")).unsqueeze(0)
            with torch.inference_mode():
                emb = backbone(tensor).squeeze(0).numpy()
            features.append(emb)
            labels.append(label_idx)
            count += 1

        if count == 0:
            raise RuntimeError(f"No images found inside {class_dir}")

    return features, labels


def main():
    classes = list(CLASS_DIRS.keys())
    X, y = extract_features(CLASS_DIRS)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = make_pipeline(
        StandardScaler(),
        LinearSVC(random_state=42),
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision": float(
            precision_score(y_val, y_pred, average="weighted", zero_division=0)
        ),
        "recall": float(
            recall_score(y_val, y_pred, average="weighted", zero_division=0)
        ),
        "f1": float(
            f1_score(y_val, y_pred, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_val, y_pred).tolist(),
        "val_samples": int(len(y_val)),
        "train_samples": int(len(y_train)),
    }

    print(f"Accuracy:  {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall:    {metrics['recall']:.2%}")
    print(f"F1-Score:  {metrics['f1']:.2%}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "classes": classes,
        "metrics": metrics,
    }
    joblib.dump(bundle, OUT_PATH)
    print(f"Saved model bundle to {OUT_PATH}")


if __name__ == "__main__":
    main()
