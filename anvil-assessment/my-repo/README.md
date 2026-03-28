# Blood Cell Anomaly Detection (ML Pipeline)

## Overview
This repository implements a simple machine learning pipeline to detect anomalies in blood cell data. The pipeline is modular and split into preprocessing, model configuration, and training components.

- `preprocessing.py` → data loading, cleaning, splitting, scaling :contentReference[oaicite:0]{index=0}  
- `model_configuration.py` → model definition :contentReference[oaicite:1]{index=1}  
- `train.py` → end-to-end training and evaluation :contentReference[oaicite:2]{index=2}  

## Goal
The goal is to provide a realistic yet minimal ML workflow that can be extended, debugged, and improved.

## Known Limitations (Intentional)

This project intentionally contains simplified or imperfect implementations to simulate real-world development scenarios:

- Non-numeric features are dropped instead of properly encoded  
- No handling of class imbalance  
- Basic missing value strategy (mean imputation only)  
- No model tuning or validation strategy  
- Scaler object is not returned or reused  
- Limited evaluation metric (accuracy only)  

## Purpose

These limitations are intentional and designed to:

- Encourage debugging and improvement  
- Simulate realistic ML issues  
- Serve as a base for iterative enhancements and testing  

## Usage

`python train.py`