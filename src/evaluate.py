
"""
MNIST Model Evaluation

Evaluates the best saved model using the
independent MNIST test dataset.
"""

import torch
import torch.nn as nn

from src.data_loader import get_data_loaders
from src.model import get_model


CHECKPOINT_PATH = "checkpoints/best_model.pth"


def evaluate_model(model, loader, criterion, device):

    model.eval()

    total_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct_predictions += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    test_loss = total_loss / total_samples

    test_accuracy = correct_predictions / total_samples

    return test_loss, test_accuracy


def main():

    print("\n========== MNIST MODEL EVALUATION ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load the test dataset.
    _, _, test_loader = get_data_loaders()

    # Initialize model.
    model = get_model().to(device)

    # Load the best trained checkpoint.
    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    print("Best model checkpoint loaded successfully.")

    # Define loss function.
    criterion = nn.CrossEntropyLoss()

    # Evaluate the model.
    test_loss, test_accuracy = evaluate_model(
        model,
        test_loader,
        criterion,
        device
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Test Loss: {test_loss:.4f}")

    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    print("========================================")


if __name__ == "__main__":
    main()
