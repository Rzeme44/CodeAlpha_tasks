"""
CodeAlpha - Machine Learning Internship
Task 3: Handwritten Character Recognition
-----------------------------------------
Objective: Identify handwritten digits/characters from images.

Approach: Convolutional Neural Network (CNN) built with TensorFlow/Keras.

Dataset: scikit-learn's built-in `digits` dataset (1,797 8x8 grayscale images
of handwritten digits 0-9), which works offline with no external downloads.
The same pipeline scales directly to the full MNIST (28x28) or EMNIST
(letters) datasets - just swap the data-loading section below.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


def main():
    # -------------------------------------------------------
    # 1. Load Dataset
    # -------------------------------------------------------
    digits = load_digits()
    X, y = digits.images, digits.target  # X shape: (1797, 8, 8)
    print("Dataset shape:", X.shape, "| Classes:", np.unique(y))

    # Normalize pixel values to 0-1 and reshape for CNN input (add channel dim)
    X = X / 16.0  # original pixel values range 0-16
    X = X.reshape(-1, 8, 8, 1)
    y_cat = tf.keras.utils.to_categorical(y, num_classes=10)

    X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = train_test_split(
        X, y_cat, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # -------------------------------------------------------
    # 2. Visualize a few sample digits
    # -------------------------------------------------------
    fig, axes = plt.subplots(2, 5, figsize=(8, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i].reshape(8, 8), cmap="gray")
        ax.set_title(f"Label: {y[i]}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("sample_digits.png", dpi=150)
    plt.close()

    # -------------------------------------------------------
    # 3. Build CNN Model
    # -------------------------------------------------------
    model = models.Sequential([
        layers.Input(shape=(8, 8, 1)),
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    # -------------------------------------------------------
    # 4. Train Model
    # -------------------------------------------------------
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=30,
        batch_size=32,
        verbose=2
    )

    # -------------------------------------------------------
    # 5. Evaluate Model
    # -------------------------------------------------------
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\nClassification Report:")
    print(classification_report(y_test_labels, y_pred))

    # Training history plot
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test_labels, y_pred)
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix - Handwritten Digit Recognition")
    plt.colorbar()
    plt.xticks(range(10))
    plt.yticks(range(10))
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    model.save("digit_recognition_cnn.keras")
    print("\nSaved: sample_digits.png, training_history.png, confusion_matrix.png, digit_recognition_cnn.keras")


if __name__ == "__main__":
    main()
