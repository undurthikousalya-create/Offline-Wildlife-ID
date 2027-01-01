from datetime import datetime
from pathlib import Path
from typing import Any, cast

import joblib
import matplotlib.pyplot as plt
import numpy as np
from PIL import ExifTags, Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models

MODEL_PATH = Path("models/wildlife_svm.joblib")
DEFAULT_CLASSES = ["leopard", "lion", "tiger"]

st.set_page_config(
    page_title="Offline Wildlife ID | U. Kousalya",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
    [data-testid="stMetricValue"] { font-size: 1.45rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_backbone():
    weights = models.ResNet50_Weights.DEFAULT
    backbone = models.resnet50(weights=weights)
    backbone.fc = cast(Any, nn.Identity())
    backbone.eval()
    return backbone, weights.transforms()


@st.cache_resource
def load_svm(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


def get_capture_timestamp(img: Image.Image) -> tuple[str, str]:
    exif = img.getexif()
    dt_tag = next(
        (tag for tag, name in ExifTags.TAGS.items() if name == "DateTimeOriginal"),
        None,
    )
    if exif and dt_tag is not None and dt_tag in exif:
        return str(exif[dt_tag]), "EXIF tag"
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Upload time"


def predict_with_confidence(img: Image.Image, backbone, preprocess, bundle):
    tensor = preprocess(img.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        emb = backbone(tensor).squeeze(0).numpy().reshape(1, -1)

    if isinstance(bundle, dict):
        clf = (
            bundle.get("pipeline")
            or bundle.get("model")
            or bundle.get("estimator")
        )
        classes = bundle.get("classes", DEFAULT_CLASSES)
    else:
        clf = bundle
        classes = DEFAULT_CLASSES

    if clf is None:
        raise KeyError("Missing classifier inside models/wildlife_svm.joblib")

    pred_idx = int(clf.predict(emb)[0])

    if hasattr(clf, "predict_proba"):
        probs = np.asarray(clf.predict_proba(emb)[0], dtype=float)
        note = "Calibrated probability"
        margin = float(np.max(probs))
    elif hasattr(clf, "decision_function"):
        scores = np.asarray(clf.decision_function(emb)[0], dtype=float)
        if scores.ndim == 0:
            scores = np.array([-float(scores), float(scores)])
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)
        note = "Softmax over SVM margins"
        margin = float(np.max(scores))
    else:
        probs = np.zeros(len(classes), dtype=float)
        probs[pred_idx] = 1.0
        note = "Hard prediction only"
        margin = 0.0

    return classes[pred_idx], float(probs[pred_idx]), probs, margin, note, classes


bundle = load_svm(MODEL_PATH)
metrics = bundle.get("metrics") if isinstance(bundle, dict) else None
classes_list = (
    bundle.get("classes", DEFAULT_CLASSES)
    if isinstance(bundle, dict)
    else DEFAULT_CLASSES
)

# Left Sidebar: Project Details (restores your original left-side info)
with st.sidebar:
    st.markdown("### Offline Wildlife ID")
    st.caption("Author: U. Kousalya")
    st.markdown(
        """
        - **Classes:** Leopard, Lion, Tiger
        - **Backbone:** Pre-trained ResNet-50 (embeddings)
        - **Classifier:** StandardScaler + LinearSVC
        - **Mode:** Offline inference via `.joblib`
        """
    )
    if metrics:
        st.divider()
        st.caption(
            f"Validation split: {metrics.get('val_samples', '—')} samples"
        )
    st.divider()
    st.caption("Note: Images outside the 3 classes are forced into the closest match.")

# Header
st.markdown("## Offline Wildlife Identification")
st.caption("Upload a wildlife image for species prediction, confidence breakdown, and SVM diagnostics.")

if bundle is None:
    st.warning(
        "Model file `models/wildlife_svm.joblib` not found. Run `python export_svm.py` first."
    )

tab_predict, tab_metrics = st.tabs(["Prediction & Metadata", "SVM Metrics & Confusion Matrix"])

with tab_predict:
    col_upload, col_result = st.columns([1, 1.35], gap="large")

    with col_upload:
        st.markdown("#### 1. Upload Image")
        uploaded = st.file_uploader(
            "Choose JPG, JPEG, PNG, or WEBP",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            with Image.open(uploaded) as img:
                image_copy = img.copy()
            st.image(image_copy, caption=uploaded.name, use_container_width=True)
        else:
            image_copy = None
            st.info("Upload an image to run inference.")

    with col_result:
        st.markdown("#### 2. Prediction & Confidence")
        if image_copy is None:
            st.caption("Results will appear here once an image is uploaded.")
        else:
            timestamp, source = get_capture_timestamp(image_copy)
            if bundle is not None:
                backbone, preprocess = load_backbone()
                species, conf, probs, margin, note, cls_names = predict_with_confidence(
                    image_copy, backbone, preprocess, bundle
                )

                st.success(f"**Predicted Species:** {species.title()}")

                m1, m2, m3 = st.columns(3)
                m1.metric("Confidence", f"{conf:.1%}")
                m2.metric("Decision Margin", f"{margin:.3f}")
                m3.metric("Timestamp", source)

                st.caption(f"Captured: {timestamp} · {note}")

                st.markdown("**Class Confidence Breakdown**")
                for cls_name, p in zip(cls_names, probs):
                    pct = float(np.clip(p, 0.0, 1.0))
                    st.progress(pct, text=f"{cls_name.title()}: {p:.1%}")
            else:
                st.metric("File Name", uploaded.name)
                st.caption(f"Captured: {timestamp} ({source})")

with tab_metrics:
    if not metrics:
        st.info("No saved metrics found. Run `python export_svm.py` to generate them.")
    else:
        acc = float(metrics.get("accuracy", 0.0))
        prec = float(metrics.get("precision", 0.0))
        rec = float(metrics.get("recall", 0.0))
        f1 = float(metrics.get("f1", 0.0))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy", f"{acc:.2%}")
        k2.metric("Precision", f"{prec:.2%}")
        k3.metric("Recall", f"{rec:.2%}")
        k4.metric("F1-Score", f"{f1:.2%}")

        chart_l, chart_r = st.columns([1, 1.15], gap="large")

        with chart_l:
            st.markdown("#### SVM 4-Measure Visual")
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
            values = [acc * 100, prec * 100, rec * 100, f1 * 100]
            bars = ax.barh(labels[::-1], values[::-1], color=["#2b6cb0", "#3182ce", "#4299e1", "#1a365d"])
            ax.set_xlim(0, 108)
            ax.set_xlabel("Score (%)")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for bar, v in zip(bars, values[::-1]):
                ax.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with chart_r:
            st.markdown("#### Confusion Matrix")
            cm = np.array(metrics["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(classes_list)))
            ax.set_yticks(range(len(classes_list)))
            ax.set_xticklabels([c.title() for c in classes_list])
            ax.set_yticklabels([c.title() for c in classes_list])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            thresh = cm.max() / 2.0 if cm.size else 0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    color = "white" if cm[i, j] > thresh else "black"
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
