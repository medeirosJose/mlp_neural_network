"""Softmax activation function implementation"""

import numpy as np


def softmax(v):
    """
    Softmax activation function which is defined as exp(vi)/sum(exp(vj)).

    It's range is between 0 and 1.

    Arguments: x (array): Input array.

    Returns: array: the element-wise softmax activation of the input.
    """
    # stabilize to prevent overflow
    v = v - np.max(v, axis=0, keepdims=True)
    exp = np.exp(v)
    return exp / np.sum(exp, axis=0, keepdims=True)


def softmax_derivative(v):
    """
    Softmax derivative function which returns the Jacobian matrix of the softmax output.

    The derivative of the softmax is not element-wise; it is defined as a full Jacobian:
    diag(s) - s * s.T, where s is the softmax output.

    Arguments:
        v (array): Input array (logits).

    Returns:
        array: The Jacobian matrix of the softmax derivative.
    """
    s = softmax(v)
    s = s.reshape(-1, 1)
    jacobian = np.diagflat(s) - np.dot(s, s.T)
    return jacobian
