# Offline Wildlife Identification System

Identifies three animals (**leopard**, **lion**, and **tiger**) from photos on your computer without needing the internet. It uses **ResNet-50** to read image features and a **Linear SVM** to pick the right animal.

## Table of Contents

- [Background](#background)
- [Real-Life Use](#real-life-use)
- [Technologies](#technologies)
- [Install](#install)
- [Usage](#usage)
- [Development](#development)
- [Architecture](#architecture)
- [Structure](#structure)
-  [Quick File Links](#quick-file-links)
- [Resources](#resources)
- [Streamlit Web App](#streamlit-web-app)
- [Live Demo](#live-demo)

## Background

In forests and remote areas, internet connection is often weak or missing. This project runs locally on your computer using **Python** and works offline. We took three animals (**leopard**, **lion**, and **tiger**) from the Kaggle **Animals dataset fifty species** collection and got **97.22%** accuracy on 180 test images running on a regular CPU.

Big image folders and the local `venv` folder are not uploaded to GitHub so the repository stays small and easy to download.

## Real-Life Use

* **Forest and Wildlife Monitoring:** Forest officers and researchers can check wildlife photos on a regular laptop or field computer in areas with no mobile network or Wi-Fi.
* **Camera Trap Photo Sorting:** Wildlife teams often collect hundreds of photos from trail cameras. An offline classifier helps quickly group big-cat sightings (**leopard**, **lion**, and **tiger**) and check when each photo was taken.
* **Human-Wildlife Safety:** Spotting big cats near villages or forest edges quickly helps local teams track movement and warn nearby communities early.
* **Low-Cost Setup:** Because it runs on a normal CPU without paid cloud APIs or expensive GPUs, students, researchers, and small teams can test and use it easily.

## Technologies

* **Programming Language:** Python
* **Image and Deep Learning Tools:** PyTorch, Torchvision (ready-made **ResNet-50** model and image resizing/formatting tools), Pillow (`PIL`) to open images and check photo time info
* **Machine Learning and Math Tools:** Scikit-learn (**Linear SVM** classifier and accuracy tools), NumPy for number arrays

## Install

1. Create and turn on a virtual environment (optional, good practice):

```bash
python -m venv venv
venv\Scripts\activate
```
## Usage

Run the main script locally on CPU to load images, train/evaluate the model, and predict the species for a sample image such as `Tiger.jpg`:

```bash
python app.py
```
## Development

1. **Selected Target Species:** Filtered three big-cat classes (**leopard**, **lion**, and **tiger**) from the Kaggle **Animals dataset fifty species** collection so training stays focused and runs smoothly on a CPU.
2. **Set Up Dependencies:** Added `PyTorch`, `Torchvision`, `Scikit-learn`, `NumPy`, and `Pillow` to `requirements.txt`, while excluding large raw image folders and `venv` from GitHub.
3. **Handled Images and Timestamps:** Used `Pillow` (`PIL`) to open local image files and extract EXIF capture timestamps, falling back to file modification time when EXIF metadata is absent.
4. **Applied Image Preprocessing:** Used `Torchvision` transforms to resize images, convert them into tensors, and normalize pixel values for **ResNet-50**.
5. **Extracted Feature Embeddings:** Passed preprocessed images through a pretrained **ResNet-50** feature extractor to generate numerical embeddings without training a deep network from scratch on CPU.
6. **Trained and Evaluated Linear SVM:** Trained a **Linear SVM** (`SVC(kernel='linear', probability=True)`) on the extracted features, checked accuracy (**97.22%** across 180 evaluated images on CPU), and tested prediction on `Tiger.jpg`.
7. ## Architecture

### Pipeline Flow
1. **Local Dataset and Sample Input:** Reads **leopard**, **lion**, and **tiger** images plus test sample `Tiger.jpg`.
2. **Metadata and Preprocessing:** `Pillow` extracts timestamps; `Torchvision` resizes and normalizes images into input tensors.
3. **Feature Extraction:** Pretrained **ResNet-50** (`resnet.fc = torch.nn.Identity()`) converts image tensors into feature vectors on CPU.
4. **Classification and Output:** **Linear SVM** (`SVC(kernel='linear', probability=True)`) predicts the species with probability scores alongside the image timestamp.
### Component Roles
- **ResNet-50 (Feature Extractor):** Uses pretrained visual layers and residual connections to turn raw pixels into structured feature vectors without slow deep-network training on CPU.
- **Linear SVM (Classifier):** Separates species classes in feature space with a linear decision boundary, training and predicting quickly on CPU with low memory overhead.
- **Data Processing Impact:** Limiting to three classes, standardizing image preprocessing, and separating feature extraction from SVM training keep CPU runs fast and memory usage light.
## Structure

```text
Offline_Wildlife_ID/
├── app.py            # Loads images, reads EXIF timestamps, extracts ResNet-50 features, trains/evaluates Linear SVM, and runs inference
├── Tiger.jpg         # Sample image used to verify local species prediction
├── requirements.txt  # Python dependencies (PyTorch, Torchvision, Scikit-learn, NumPy, Pillow)
└── README.md         # Project documentation
```
### Quick File Links
- [app.py](app.py)
- [streamlit_app.py](streamlit_app.py)
- [Tiger.jpg](Tiger.jpg)
- [requirements.txt](requirements.txt)
## Resources

| Resource | Purpose in Project |
| :--- | :--- |
| [Animals dataset fifty species on Kaggle](https://www.kaggle.com/datasets/anandvashishtha5362/animals-dataset-fifty-species) | Source dataset (filtered locally to **leopard**, **lion**, and **tiger** subsets) |
| **PyTorch & Torchvision** | Pretrained **ResNet-50** feature extractor and image preprocessing transforms |
| **Scikit-learn** | **Linear SVM** classifier (`SVC(kernel='linear', probability=True)`) and evaluation metrics |
| **Pillow (PIL)** | Opening local image files and reading EXIF capture timestamps (with file timestamp fallback) |
| **NumPy** | Managing numerical feature vector arrays on CPU |
## Streamlit Web App
The interactive web interface runs on top of the saved **ResNet-50 + Linear SVM** bundle (`models/wildlife_svm.joblib`) and is organized into a clean sidebar and two focused tabs:

- **Left Sidebar:** Displays project metadata, architecture overview, and usage notes.
- **Prediction & Metadata Tab:** Upload a wildlife photo to classify it as **leopard**, **lion**, or **tiger**, view confidence bars, and inspect extracted image metadata (including EXIF timestamp with fallback).
- **SVM Metrics & Confusion Matrix Tab:** Shows automated Matplotlib visualizations for **Accuracy**, **Precision**, **Recall**, and **F1-Score**, plus a **Confusion Matrix** heatmap.

## Run Streamlit Locally
```bash
streamlit run streamlit_app.py
## Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://offline-wildlife-id.streamlit.app)

**Live Demo:** [https://offline-wildlife-id.streamlit.app](https://offline-wildlife-id.streamlit.app)


