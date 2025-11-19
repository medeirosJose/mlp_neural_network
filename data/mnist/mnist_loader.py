"""Module to load MNIST dataset from a .npz file."""

import numpy as np


def load_mnist(path="mnist.npz"):
    """Load MNIST dataset from a .npz file."""
    with np.load(path) as dataset:
        images = dataset["X"]
        labels = dataset["Y"]
    return images, labels
