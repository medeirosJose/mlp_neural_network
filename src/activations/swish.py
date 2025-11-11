"""Swish activation function implementation."""

import numpy as np


# refactor: refact later on, may be extracted for reuse later.
def sigmoid(x):
    """Compute the sigmoid activation function which is defined as 1 / (1 + exp(-x)).

    Its range is between 0 and 1.

    Args:
        x (array): Input array.

    Returns:
        array: the element-wise signmoid activation of the input.
    """
    return 1 / (1 + np.exp(-x))


def swish(x, b=1.0):
    """Compute the Swish activation function which is defined as x * sigmoid(b * x).

    Args:
        x (array): Input array.
        b (float, optional): Parameter that controls the shape of the Swish function.

    Returns:
        array: the element-wise Swish activation of the input array.
    """
    return x * sigmoid(b * x)
