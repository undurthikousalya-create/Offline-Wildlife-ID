import os
import time
from PIL import Image, ExifTags
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# =========================================================
# EXIF METADATA & TIMESTAMP EXTRACTION FUNCTION
# =========================================================
def get_image_timestamp(image_path):
    """Extracts EXIF capture time from image; falls back to file modification time if missing."""
    try:
        img = Image.open(image_path)
        exif_data = img._getexif() #type: ignore
        
        if exif_data:
            for tag_id, value in exif_data.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                if tag == 'DateTimeOriginal' or tag == 'DateTime':
                    return f"[EXIF Metadata] Captured On: {value}"
    except Exception:
        pass  # Fall back to file system time if EXIF parsing fails
    
    # Fallback: Read local file system modification time
    mod_time = os.path.getmtime(image_path)
    formatted_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mod_time))
    return f"[File System] Timestamp / Modified On: {formatted_time}"


# =========================================================
# STEP 1: INITIALIZE FEATURE EXTRACTOR (ResNet-50)
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pre-trained ResNet-50 and strip final classification layer
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(device)
feature_extractor = nn.Sequential(*list(model.children())[:-1]).eval().to(device)

# Standard preprocessing pipeline for ResNet-50
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], 
        std=[0.229, 0.224, 0.225]
    )
])

def extract_features(img_pil):
    """Converts PIL image to 2048-dimensional ResNet-50 feature vector."""
    tensor = preprocess(img_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        features = feature_extractor(tensor)
        features = torch.flatten(features, start_dim=1)
    return features.cpu().numpy()


# =========================================================
# STEP 2: SCAN DATASET FOLDERS & EXTRACT FEATURES
# =========================================================
def load_custom_dataset(root_dir="."):
    """Scans subdirectories for images and extracts features."""
    ignored = {'venv', '.git', '__pycache__', '.vscode'}
    
    folders = [
        d for d in os.listdir(root_dir) 
        if os.path.isdir(os.path.join(root_dir, d)) and d not in ignored
    ]

    X, y = [], []
    class_names = []

    print("=" * 60)
    print(" STEP 1: DATASET FEATURE EXTRACTION (ResNet-50)")
    print("=" * 60)

    for folder_name in sorted(folders):
        folder_path = os.path.join(root_dir, folder_name)
        
        image_paths = []
        for root, _, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_paths.append(os.path.join(root, file))

        if len(image_paths) == 0:
            continue

        # Format directory names into clean labels (e.g. 'tiger_dataset' -> 'Tiger')
        clean_label = folder_name.replace("_dataset", "").replace("_", " ").capitalize()
        class_names.append(clean_label)
        class_id = len(class_names) - 1

        print(f" -> Extracting features for '{clean_label}' ({len(image_paths)} images)...")

        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                feat = extract_features(img)
                X.append(feat[0])
                y.append(class_id)
            except Exception:
                continue

    return np.array(X), np.array(y), class_names


# =========================================================
# STEP 3: TRAIN SVM & EVALUATE METRICS
# =========================================================
def train_and_evaluate_svm(X, y, class_names):
    """Trains Linear SVM with Platt Scaling (probability=True) and displays validation metrics."""
    if len(class_names) < 2:
        print("\n[Notice] Need at least 2 class folders to perform evaluation.")
        return None

    # Split dataset into 80% training and 20% validation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n" + "=" * 60)
    print(" STEP 2: SVM CLASSIFIER TRAINING & EVALUATION")
    print("=" * 60)
    
    svm_eval = SVC(kernel='linear', probability=True, random_state=42)
    svm_eval.fit(X_train, y_train)

    predictions = svm_eval.predict(X_test)
    acc = accuracy_score(y_test, predictions) * 100
    cm = confusion_matrix(y_test, predictions)

    print(f" Model Accuracy     : {acc:.2f}%")
    print(f" Feature Dimensions : {X.shape[1]} (from ResNet-50)")
    print(f" Active Classes     : {class_names}")
    print("-" * 60)
    print(" CONFUSION MATRIX GRID:")
    print(cm)
    print("-" * 60)
    print(" CLASSIFICATION REPORT:")
    print(classification_report(y_test, predictions, target_names=class_names))

    # Retrain on full dataset for live predictions
    svm_full = SVC(kernel='linear', probability=True, random_state=42)
    svm_full.fit(X, y)
    return svm_full


# =========================================================
# STEP 4: LIVE INFERENCE ON TEST IMAGE
# =========================================================
def predict_test_image(image_path, svm_model, class_names, top_n=3):
    """Performs feature extraction and SVM inference on input test photo."""
    if not os.path.exists(image_path):
        print(f"\n[Warning] Test photo '{image_path}' not found in directory.")
        return

    # Extract EXIF metadata or fallback file time
    timestamp_info = get_image_timestamp(image_path)

    img = Image.open(image_path).convert("RGB")
    feat = extract_features(img)

    # Obtain calibrated probabilities via Platt Scaling
    probs = svm_model.predict_proba(feat)[0]
    top_indices = np.argsort(probs)[::-1]

    print("\n" + "=" * 60)
    print(f" STEP 3: PREDICTIONS FOR TEST IMAGE ('{os.path.basename(image_path)}')")
    print("=" * 60)
    print(f" {timestamp_info}")
    print("-" * 60)

    num_to_show = min(top_n, len(class_names))
    for rank in range(num_to_show):
        idx = top_indices[rank]
        label = class_names[idx]
        confidence = probs[idx] * 100
        print(f" Suggestion {rank + 1}: {label} ({confidence:.2f}% confidence)")


# =========================================================
# MAIN EXECUTION ROUTINE
# =========================================================
if __name__ == "__main__":
    X, y, class_names = load_custom_dataset(root_dir=".")

    if len(X) > 0:
        svm_model = train_and_evaluate_svm(X, y, class_names)

        if svm_model is not None:
            # Predict for Tiger.jpg present in your VS Code workspace
            predict_test_image("Tiger.jpg", svm_model, class_names, top_n=3)