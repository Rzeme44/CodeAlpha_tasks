# Task 3: Handwritten Character Recognition

## Objective
Identify handwritten digits from images using deep learning.

## Approach
- **Model:** Convolutional Neural Network (CNN) built with TensorFlow/Keras
- **Architecture:** 2 Conv2D layers + MaxPooling + Dense layers + Dropout
- Extendable to full alphabet recognition (EMNIST) or word/sentence recognition using a CRNN (CNN + RNN with sequence modeling).

## Dataset
scikit-learn's built-in `digits` dataset — 1,797 8x8 grayscale images of handwritten digits (0–9). Chosen because it loads instantly offline. The same code works with the full-resolution MNIST (28x28) dataset or EMNIST (letters) by swapping the data-loading section.

## How to Run
```bash
pip install -r ../requirements.txt
python handwritten_recognition.py
```

## Outputs
- `sample_digits.png` — sample of dataset images
- `training_history.png` — accuracy/loss curves over training
- `confusion_matrix.png` — per-digit confusion matrix
- `digit_recognition_cnn.keras` — saved trained model

## Results Summary
The CNN achieves ~97.8% test accuracy after 30 epochs.
