"""Categorical Cross-Entropy (CCE) cost function implementation."""

import numpy as np

def cce(y_true, y_pred):
    """Compute the Categorical Cross-Entropy (CCE) cost function.

    for multi-class classification problems.
    CCE measures the difference between the true labels and predicted probabilities.

    Args:
        y_true (array): True labels in one-hot encoded format.
        y_pred (array): Predicted probabilities for each class.
    Returns:
        float: the Categorical Cross-Entropy loss.
    """
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    num_samples = y_true.shape[0]

    return -np.sum(y_true * np.log(y_pred)) / num_samples

def cce_derivative(y_true, y_pred):
    """Compute the derivative of the Categorical Cross-Entropy (CCE) cost function.

    Args:
        y_true (array): True labels in one-hot encoded format.
        y_pred (array): Predicted probabilities for each class.
    Returns:
        array: the element-wise derivative of the CCE loss.
    """
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    num_samples = y_true.shape[0]

    return - (y_true / y_pred) / num_samples

def cce_derivative_soft(y_true, y_pred):
    """
    Computes the derivative of the Categorical Cross-Entropy loss 
    with respect to the softmax outputs.

    This derivative is used during backpropagation to calculate 
    the gradient for updating network weights.

    y_true (array): True labels in one-hot encoded format.
        y_pred (array): Predicted probabilities for each class.

    Returns:
        array: the element-wise derivative of the CCE loss.
    """
    return y_pred - y_true
