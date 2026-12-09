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
