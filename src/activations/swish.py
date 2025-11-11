"""Swish activation function implementation."""

import numpy as np


# refactor: refact later on, may be extracted for reuse later.
def sigmoid(x):
    """Compute the sigmoid activation function which is defined as 1 / (1 + exp(-x)).

    Args:
        x (array): Input array.

    Returns:
        array: Sigmoid activation of the input array.
    """
    return 1 / (1 + np.exp(-x))


def swish(x, b):
    """Compute the Swish activation function which is defined as x * sigmoid(b * x).
    
    Args:
        x (array): Input array.
        b (float): Parameter that controls the shape of the Swish function.
        
    Returns:
        array: Swish activation of the input array.
    """
    return x * sigmoid(b * x)
