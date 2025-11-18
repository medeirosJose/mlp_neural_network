"""Swish activation and derivative function implementation."""

from src.activations.sigmoid import sigmoid


def swish(x, b=1.0):
    """Compute the Swish activation function which is defined as x * sigmoid(b * x).

    Args:
        x (array): Input array.
        b (float, optional): Parameter that controls the shape of the Swish function.

    Returns:
        array: the element-wise Swish activation of the input array.
    """
    return x * sigmoid(b * x)


def swish_derivative(x, b=1.0):
    """Compute the derivative of the Swish activation function.

    The derivative is given by:
    swish'(x) = swish(x) + sigmoid(b * x) * (1 - swish(x))

    Args:
        x (array): Input array.
        b (float, optional): Parameter that controls the shape of the Swish function.

    Returns:
        array: the element-wise derivative of the Swish activation of the input array.
    """
    swish_x = swish(x, b)
    sigmoid_bx = sigmoid(b * x)
    derivate = swish_x + sigmoid_bx * (1 - swish_x) * b
    return derivate
