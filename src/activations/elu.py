"""Exponential Linear Unit (ELU) activation function implementation."""

import numpy as np

def elu(x, alpha=1.0):
    """Compute the ELU activation function which is defined as x if x >= 0
      else alpha * (exp(x) - 1).

    Args:
        x (array): Input array.
        alpha (float, optional): Parameter that controls the value
          to which an ELU saturates for negative net inputs.
    Returns:
        array: the element-wise ELU of the input.
    """
    return np.where(x >= 0, x, alpha * (np.exp(x) - 1))

def elu_derivative(x, alpha=1.0):
    """Compute the derivative of the ELU activation function.

    Args:
        x (array): Input array.
        alpha (float, optional): Parameter that controls the value
          to which an ELU saturates for negative net inputs.
    Returns:
        array: the element-wise derivative of the ELU of the input.
    """
    return np.where(x >= 0, 1, elu(x, alpha) + alpha)
