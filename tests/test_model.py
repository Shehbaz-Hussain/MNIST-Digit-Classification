
import torch

from src.model import get_model


def main():
    model = get_model()

    print("========== MODEL ARCHITECTURE ==========")
    print(model)

    # Create a dummy batch of 32 MNIST images.
    dummy_input = torch.randn(32, 1, 28, 28)

    # Forward propagation.
    output = model(dummy_input)

    print("\n========== MODEL TEST ==========")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)

    # Count trainable parameters.
    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Trainable parameters:", total_parameters)

    assert output.shape == (32, 10)

    print("\nModel test completed successfully.")


if __name__ == "__main__":
    main()
