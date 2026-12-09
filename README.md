# Offline Wildlife Identification System

Identifies three animals (**leopard**, **lion**, and **tiger**) from photos on your computer without needing the internet. It uses **ResNet-50** to read image features and a **Linear SVM** to pick the right animal.

## Table of Contents

- [Background](#background)
- [Real-Life Use](#real-life-use)
- [Technologies](#technologies)
- [Install](#install)
- [Usage](#usage)
- [Development Process](#development-process)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Resources](#resources)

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
## Usage

Run the main script locally on CPU to load images, train/evaluate the model, and predict the species for a sample image such as `Tiger.jpg`:

```bash
python app.py
## Development

1. **Select Target Species:** Filter three classes (**leopard**, **lion**, and **tiger**) from the Kaggle **Animals dataset fifty species** collection for focused, CPU-friendly training.
2. **Set Up Dependencies:** Add `PyTorch`, `Torchvision`, `Scikit-learn`, `NumPy`, and `Pillow` to `requirements.txt`, and keep large dataset folders and `venv` out of GitHub.
3. **Load Images and Timestamps:** Use `Pillow` (`PIL`) to open local images and read EXIF capture timestamps, falling back to file modification time when EXIF tags are missing.
4. **Preprocess Images:** Apply `Torchvision` transforms to resize images, convert them to tensors, and normalize pixel values for **ResNet-50**.
5. **Extract Feature Vectors:** Pass preprocessed images through a pretrained **ResNet-50** model (`resnet.fc = torch.nn.Identity()`) to extract numerical feature embeddings without training a deep network from scratch on CPU.
6. **Train and Evaluate Linear SVM:** Train `SVC(kernel="linear", probability=True)` on the extracted embeddings, evaluate accuracy (**97.22%** across 180 evaluated images on CPU), and test inference on `Tiger.jpg`.

## Architecture

### Pipeline Flow
1. **Local Dataset and Sample Input:** Reads **leopard**, **lion**, and **tiger** images plus test sample `Tiger.jpg`.
2. **Metadata and Preprocessing:** `Pillow` extracts timestamps; `Torchvision` resizes and normalizes images into input tensors.
3. **Feature Extraction:** Pretrained **ResNet-50** converts image tensors into feature vectors on CPU.
4. **Classification and Output:** **Linear SVM** predicts the species with probability scores alongside the image timestamp.

### Component Roles
- **ResNet-50 (Feature Extractor):** Uses pretrained visual layers and residual connections to turn raw pixels into structured feature vectors without slow deep-network training on CPU.
- **Linear SVM (Classifier):** Separates species classes in feature space with a linear decision boundary, training and predicting quickly on CPU with low memory overhead.
## Structure

```text
Offline_Wildlife_ID/
├── app.py            # Image loading, EXIF extraction, ResNet-50 features, Linear SVM training/evaluation, and inference
├── Tiger.jpg         # Sample image for local inference testing
├── requirements.txt  # Python package dependencies
└── README.md         # Project documentation
## Resources

| Resource | Purpose in Project |
| :--- | :--- |
| [Animals dataset fifty species on Kaggle](https://www.kaggle.com/datasets/anandvashishtha5362/animals-dataset-fifty-species) | Source dataset (filtered locally to **leopard**, **lion**, and **tiger** subsets) |
| **PyTorch & Torchvision** | Pretrained **ResNet-50** feature extractor and image preprocessing transforms |
| **Scikit-learn** | **Linear SVM** classifier (`SVC(kernel='linear', probability=True)`) and accuracy metrics |
| **Pillow (PIL)** | Opening local image files and reading EXIF capture timestamps |
| **NumPy** | Handling numerical feature vector arrays on CPU |
