"""Tanh activation and derivative function implementation."""

import numpy as np


def tanh(x):
    """Compute the Tanh activation function which is
    defined as (exp(x) - exp(-x)) / (exp(x) + exp(-x)).

    It maps any real-valued number to the range (-1, 1).

    Args:
        x (array): Input array.

    Returns:
        array: the element-wise hyporbolic tangent of the input.
    """
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))


def tanh_derivative(x):
    """Compute the derivative of the Tanh activation function.

    The derivative is given by:
    tanh'(x) = 1 - tanh^2(x)

    Args:
        x (array): Input array.

    Returns:
        array: the element-wise derivative of the Tanh activation of the input.
    """
    tanh_x = tanh(x)
    derivate = 1 - tanh_x**2
    return derivate
