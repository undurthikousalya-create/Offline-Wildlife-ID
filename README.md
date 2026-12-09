# Offline Wildlife Identification System

Identifies three selected wildlife species (**leopard**, **lion**, and **tiger**) offline from local images using **ResNet-50** for feature extraction and a **Linear SVM** for classification on CPU.

## Table of Contents

- [Background](#background)
- [Install](#install)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Model Working & Data Processing Impact](#model-working--data-processing-impact)
- [Project Structure](#project-structure)
- [Resources](#resources)

## Background

Wildlife identification in low-connectivity or offline environments benefits from models that run locally without relying on external APIs or heavy cloud infrastructure. From the Kaggle **Animals dataset fifty species** collection, this project uses three selected species subsets (**leopard**, **lion**, and **tiger**), achieving **97.22%** accuracy across 180 evaluated images on local CPU inference.

To keep the repository lightweight and clean, the raw dataset folders and local `venv` environment are excluded from GitHub.

## Install

Set up your local Python environment and install the required dependencies:

```bash
pip install -r requirements.txt
