# PCA Face Recognition System

A face recognition system built from scratch using Principal Component Analysis (PCA) on the Yale Faces dataset. The system performs two tasks: person identification and facial expression recognition.

## Tasks

- **Task 1 — Person Identification:** Trains a separate PCA model per subject and identifies a test image by finding the model with the lowest reconstruction loss. Achieved **80% accuracy**.
- **Task 2 — Expression Recognition:** Trains a PCA model per expression using subjects 1–10 and tests on unseen subjects 11–15. Achieved **20% accuracy** (cross-subject generalization is a known challenge for PCA-based methods).

## How It Works

1. Images are loaded, converted to grayscale, resized to 160×121, and flattened into vectors
2. Z-Score standardization is applied to each image vector
3. PCA is computed using the small covariance matrix trick (samples × samples instead of features × features)
4. Components are selected to retain 99% of variance
5. At test time, reconstruction loss is used to classify — the model that best reconstructs the test image wins

## Dataset

[Yale Face Database](http://vision.ucsd.edu/content/yale-face-database) — 15 subjects, 11 images each, across expressions: happy, normal, sad, sleepy, surprised, wink.

Place the dataset folder as `yalefaces/` in the project root.

## Requirements

```bash
pip install numpy pillow
```

## Usage

```bash
python solution.py
```

## Results

| Task | Description | Accuracy |
|------|-------------|----------|
| Task 1 | Person Identification | 80% |
| Task 2 | Expression Recognition | 20% |

## Key Concepts

- PCA via small covariance matrix trick
- Z-Score image standardization
- Reconstruction loss for classification
- Eigenface-style subspace learning