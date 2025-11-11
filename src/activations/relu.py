"""Rectified Linear Unit (ReLU) activation function implementation."""

import numpy as np

def relu(x):
    """Compute the ReLU activation function which is defined as max(0, x).
    
    It maps any real-valued number to the range [0, ∞).

    Args:
        x (array): Input array.
    Returns:
        array: the element-wise ReLU of the input.
    """
    return np.maximum(0, x)

def relu_derivative(x):
    """Compute the derivative of the ReLU activation function.

    Args:
        x (array): Input array.
    Returns:
        array: the element-wise derivative of the ReLU of the input.
    """
    return np.where(x >= 0, 1, 0)


