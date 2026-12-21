
import torch

from src.data_loader import get_data_loaders


def main():
    print("Loading MNIST dataset...")

    train_loader, val_loader, test_loader = get_data_loaders()

    print("\n========== DATASET INFORMATION ==========")

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Testing samples:", len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("\n========== BATCH INFORMATION ==========")

    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)

    print("Minimum pixel value:", images.min().item())
    print("Maximum pixel value:", images.max().item())

    print("\nData loader test completed successfully.")


if __name__ == "__main__":
    main()
