
"""
MNIST Handwritten Digit Classification
Artificial Neural Networks - Assignment 1
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Flatten, Dense


def main():
    # Reproducibility
    tf.keras.utils.set_random_seed(42)

    # --------------------------------------------------
    # 1. Load the MNIST dataset
    # --------------------------------------------------
    print("\nLoading MNIST dataset...")

    (X_train, y_train), (X_test, y_test) = (
        tf.keras.datasets.mnist.load_data()
    )

    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", X_test.shape)
    print("Testing labels:", y_test.shape)

    # --------------------------------------------------
    # 2. Preprocess and normalize the dataset
    # --------------------------------------------------
    print("\nPreprocessing dataset...")

    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    print("Training data range:", X_train.min(), "to", X_train.max())
    print("Testing data range:", X_test.min(), "to", X_test.max())

    # --------------------------------------------------
    # 3. Build a Sequential neural network
    # --------------------------------------------------
    print("\nBuilding neural network...")

    model = Sequential([
        Input(shape=(28, 28)),
        Flatten(),
        Dense(128, activation="relu"),
        Dense(10, activation="softmax")
    ])

    model.summary()

    # --------------------------------------------------
    # 4. Compile the model
    # --------------------------------------------------
    print("\nCompiling model...")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    # --------------------------------------------------
    # 5. Train the model
    # --------------------------------------------------
    print("\nTraining neural network...")

    history = model.fit(
        X_train,
        y_train,
        epochs=5,
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )

    # --------------------------------------------------
    # 6. Evaluate the model using test data
    # --------------------------------------------------
    print("\nEvaluating model...")

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=1
    )

    print("\n========== MODEL RESULTS ==========")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print("===================================")

    # --------------------------------------------------
    # 7. Visualize training performance
    # --------------------------------------------------
    plt.figure(figsize=(12, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_results.png")
    plt.show()

    print("\nTraining graphs saved as training_results.png")


if __name__ == "__main__":
    main()
