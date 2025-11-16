"""Gradient descent implementation for updating weights and biases of a neural network layer."""

import numpy as np


def gradient_descent_layer(weights, biases, dw, db, learning_rate):
    """Update weights and biases using gradient descent. Implementation based on professor's slides.

    Follow sthe formula:
        W(t+1) = W(t) - η * ∂E/∂W
        b(t+1) = b(t) - η * ∂E/∂b

    where:
        - W(t), b(t) are the current weights and biases,
        - η is the learning rate,
        - ∂E/∂W (dw) is the gradient of the weights,
        - and ∂E/∂b (db) is the gradient of the biases.

    Args:
        weights (array): Current weights of the layer.
        biases (array): Current biases of the layer.
        dw (array): Gradient of the weights.
        db (array): Gradient of the biases.
        learning_rate (float): Learning rate for the update.

    Returns:
        tuple: Updated (weights, biases), corresponding to W(t+1) and b(t+1).
    """

    w_next = weights - learning_rate * dw
    b_next = biases - learning_rate * db
    return w_next, b_next
