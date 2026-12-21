
"""
MNIST Dataset Loading and Preprocessing

Responsibilities:
1. Download the MNIST dataset.
2. Normalize image pixel values.
3. Split training data into training and validation sets.
4. Create PyTorch DataLoaders.
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# Dataset configuration
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42


def get_data_loaders(data_dir="data/MNIST"):
    """
    Download MNIST and create training, validation,
    and testing DataLoaders.

    Returns:
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        test_loader: Testing DataLoader.
    """

    # Convert images to tensors and normalize pixel values.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download training dataset.
    full_train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    # Download testing dataset.
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    # Calculate training and validation sizes.
    validation_size = int(
        len(full_train_dataset) * VALIDATION_SPLIT
    )

    training_size = len(full_train_dataset) - validation_size

    # Reproducible dataset splitting.
    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [training_size, validation_size],
        generator=generator
    )

    # Create DataLoaders.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader, test_loader
