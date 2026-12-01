# Handwritten Digit Classification

## Project Overview

This project implements a machine learning classification model to recognize handwritten digits from 0 to 9 using the K-Nearest Neighbors (KNN) algorithm.

The project also demonstrates software development practices using Git, GitHub, feature branches, pull requests and automated testing.

## Dataset

The project uses the built-in Scikit-learn Digits dataset.

- Total samples: 1,797
- Input features: 64
- Image dimensions: 8 × 8 pixels
- Target classes: 0–9
- Training samples: 1,437
- Testing samples: 360

## Methodology

1. Load the dataset.
2. Split the data into training and testing sets.
3. Train the KNN classifier using five nearest neighbors.
4. Evaluate the model.
5. Save the trained model.
6. Perform automated testing.

## Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 98.33% |
| Macro Precision | 98.34% |
| Macro Recall | 98.31% |
| Macro F1-score | 98.30% |

These results were obtained using a stratified 80/20 train-test split with random_state=42.

## Project Structure

- `docs/` — Project planning and documentation
- `data/` — Dataset information
- `src/` — Machine learning source code
- `tests/` — Automated tests
- `models/` — Generated trained models
- `outputs/` — Generated evaluation outputs
- `main.py` — Main pipeline
- `requirements.txt` — Python dependencies

## Installation

Create and activate a Python virtual environment, then install the required dependencies:

`pip install -r requirements.txt`

## Run the Project

`python main.py`

## Run Automated Tests

`python -m pytest -q`

## Technologies Used

- Python
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Pytest
- Git and GitHub

## Purpose

This project was developed as part of an industrial training assignment to demonstrate machine learning classification and GitHub development workflows.

## Limitations

The model was evaluated using the Scikit-learn Digits dataset. Its performance on real-world handwritten images has not been independently validated.