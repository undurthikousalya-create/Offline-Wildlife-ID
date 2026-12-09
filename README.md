# Offline Wildlife Identification System

Identifies wildlife species from camera-trap images without an internet connection using **ResNet-50** feature extraction and a **Linear SVM** classifier.

## Features
* Offline inference on local images
* Calibrated confidence scores (Platt Scaling)
* Automatic timestamp extraction from image metadata

## Results
* **Accuracy:** 97.22% (80/20 split across 180 camera-trap images)

## Setup & Run
```bash
pip install -r requirements.txt
python app.py