
"""
MNIST Neural Network Architecture

A fully connected feedforward neural network
implemented using PyTorch.
"""

import torch.nn as nn


class MNISTClassifier(nn.Module):
    """
    Fully connected neural network for MNIST classification.

    Architecture:
        Input: 784 features
        Hidden: 128 neurons + ReLU
        Output: 10 classes
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


def get_model():
    """Create and return the MNIST classifier."""
    return MNISTClassifier()
