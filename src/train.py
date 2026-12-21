
"""
MNIST Model Training

Responsibilities:
1. Initialize the neural network.
2. Configure loss function and optimizer.
3. Perform forward propagation.
4. Calculate training loss.
5. Perform backpropagation.
6. Update model parameters.
7. Evaluate validation performance after each epoch.
8. Save the best model checkpoint.
"""

import json
import torch
import torch.nn as nn
import torch.optim as optim

from src.data_loader import get_data_loaders
from src.model import get_model


# Training configuration
EPOCHS = 5
LEARNING_RATE = 0.001
RANDOM_SEED = 42

CHECKPOINT_PATH = "checkpoints/best_model.pth"


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train the model for one complete epoch."""

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        # Clear previously accumulated gradients.
        optimizer.zero_grad()

        # Forward propagation.
        outputs = model(images)

        # Calculate loss.
        loss = criterion(outputs, labels)

        # Backpropagation.
        loss.backward()

        # Update model parameters.
        optimizer.step()

        # Accumulate statistics.
        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def validate(model, loader, criterion, device):
    """Evaluate model performance on validation data."""

    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def main():

    # Reproducibility.
    torch.manual_seed(RANDOM_SEED)

    # Select execution device.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n========== MNIST TRAINING ==========")
    print("Device:", device)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    # Load datasets.
    train_loader, val_loader, _ = get_data_loaders()

    # Initialize model.
    model = get_model().to(device)

    # Configure loss function and optimizer.
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Store training history.
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_val_accuracy = 0.0

    # Training loop.
    for epoch in range(EPOCHS):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = validate(
            model,
            val_loader,
            criterion,
            device
        )

        # Record metrics.
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)

        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}%"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy * 100:.2f}%"
        )

        # Save the best validation checkpoint.
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("Best model checkpoint saved.")

    # Display final training results after all epochs.
    print("\n========== TRAINING COMPLETED ==========")
    print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")

    history_path = "outputs/training_history.json"

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print(f"\nTraining history saved to: {history_path}")

    return history


if __name__ == "__main__":
    main()
