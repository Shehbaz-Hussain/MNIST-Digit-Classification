
"""
MNIST Single-Image Prediction

Loads the trained model and predicts
the digit represented by a test image.
"""

import torch
import matplotlib.pyplot as plt

from src.data_loader import get_data_loaders
from src.model import get_model


CHECKPOINT_PATH = "checkpoints/best_model.pth"


def predict_digit(model, image, device):
    """Predict the digit represented by a single image."""

    model.eval()

    # Add batch dimension: [1, 28, 28] -> [1, 1, 28, 28].
    image = image.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)

        predicted_digit = outputs.argmax(dim=1).item()

    return predicted_digit


def main():

    print("\n========== MNIST SINGLE-IMAGE PREDICTION ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load test dataset.
    _, _, test_loader = get_data_loaders()

    # Initialize model.
    model = get_model().to(device)

    # Load trained parameters.
    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    print("Best model checkpoint loaded successfully.")

    # Select one image from the test dataset.
    images, labels = next(iter(test_loader))

    image = images[0]
    actual_label = labels[0].item()

    # Generate prediction.
    predicted_label = predict_digit(
        model,
        image,
        device
    )

    print("\n========== PREDICTION RESULT ==========")
    print("Actual Digit:", actual_label)
    print("Predicted Digit:", predicted_label)

    if actual_label == predicted_label:
        print("Prediction: Correct")
    else:
        print("Prediction: Incorrect")

    # Reverse normalization for visualization.
    image_to_display = (
        image.squeeze().numpy() * 0.3081 + 0.1307
    )

    # Display image.
    plt.imshow(image_to_display, cmap="gray")
    plt.title(
        f"Actual: {actual_label} | Predicted: {predicted_label}"
    )
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    main()
