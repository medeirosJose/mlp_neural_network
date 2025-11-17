"""Identity activation function implementation."""

import numpy as np


def identity(v):
    """
    Computes the Identity activation function.

    Args:
        v (array): Input array.
    Returns:
        array: The input array, unchanged.
    """
    return v


def identity_derivative(v):
    """
    Computes the derivative of the Identity activation function.

    Args:
        v (array): Input array.
    Returns:
        array: An array of ones, with the same shape as the input.
    """
    return np.ones_like(v)
