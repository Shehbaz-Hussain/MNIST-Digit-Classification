
"""
MNIST Training Visualization

Loads recorded training history and generates
loss and accuracy graphs.
"""

import json
import matplotlib.pyplot as plt

HISTORY_PATH = "outputs/training_history.json"
OUTPUT_PATH = "outputs/graphs/training_results.png"


def plot_training_history():

    # Load training history.
    with open(HISTORY_PATH, "r", encoding="utf-8") as file:
        history = json.load(file)

    epochs = range(1, len(history["train_loss"]) + 1)

    # Create two side-by-side plots.
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss graph.
    axes[0].plot(
        epochs,
        history["train_loss"],
        marker="o",
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy graph.
    axes[1].plot(
        epochs,
        [value * 100 for value in history["train_accuracy"]],
        marker="o",
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        [value * 100 for value in history["val_accuracy"]],
        marker="o",
        label="Validation Accuracy"
    )

    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True)

    figure.suptitle("MNIST Model Training Performance")

    plt.tight_layout()

    # Save graph.
    figure.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")

    print(f"Training graphs saved to: {OUTPUT_PATH}")

    plt.show()


if __name__ == "__main__":
    plot_training_history()
