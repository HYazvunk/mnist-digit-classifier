# Real-Time Handwritten Digit Recognition with CNN

A convolutional neural network trained on the MNIST dataset that classifies handwritten digits in real time using a webcam.

---

## Overview

The project has two main parts:

1. **Training** (`cnn.py`) — Builds and trains a CNN on the MNIST dataset, then saves the model.
2. **Inference** (`predict_from_camera.py`) — Loads the saved model and predicts digits written on paper, live from the webcam.

---

## How It Works

- The model is trained on an inverted version of MNIST (white digits on black background → black digits on white background) to match real-world pen-on-paper images.
- A 200×200 px region of interest (ROI) is drawn in the center of the webcam feed. Place your digit inside the box to get a prediction.
- Data augmentation (rotation, shift, zoom) is applied during training to improve robustness.

---

## Model Architecture

```
Conv2D(32, 3×3) → MaxPooling → Conv2D(64, 3×3) → MaxPooling → Flatten → Dense(64) → Dense(10, softmax)
```

- Optimizer: Adam  
- Loss: Sparse Categorical Crossentropy  
- Epochs: 10

---

## Requirements

```bash
pip install -r requirements.txt
```

> Python 3.9+ and a working webcam are required.

---

## Usage

**Step 1 — Train the model:**

```bash
python cnn.py
```

This produces `mnist_cnn_v1.h5` in the project directory.

**Step 2 — Run real-time prediction:**

```bash
python predict_from_camera.py
```

Hold a piece of paper with a handwritten digit in front of your webcam and align it inside the green box. Press `q` to quit.

---

## Project Structure

```
├── cnn.py                  # Model training script
├── predict_from_camera.py  # Real-time webcam inference script
├── requirements.txt        # Python dependencies
└── mnist_cnn_v1.h5         # Saved model (generated after training)
```

---

## Notes

- Write digits with a **dark pen on white paper** for best results.
- The saved model file (`*.h5`) is excluded from version control via `.gitignore`.
