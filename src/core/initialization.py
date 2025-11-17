"""Module for weight and bias initialization methods."""

import numpy as np


def initialize_weights(
    n_inputs,
    n_outputs,
    method="random",
):
    """
    Initialize weights for a layer using user-defined method.

    Args:
        n_inputs (int): Number of input units (fan-in).
        n_outputs (int): Number of output units (fan-out).
        method (str, optional): Initialization method to use. Defaults to "random".

    Raises:
        ValueError: If an unsupported initialization method is provided.

    Returns:
        numpy.ndarray: An array of shape (n_inputs, n_outputs) containing the initialized weights.
    """

    weight = 0
    if method == "random":
        weight = np.random.randn(n_inputs, n_outputs) * 0.1

    elif method == "xavier_uniform":
        limit = np.sqrt(6.0 / float(n_inputs + n_outputs))
        weight = np.random.uniform(-limit, limit, size=(n_inputs, n_outputs))

    elif method == "xavier_normal":
        limit = np.sqrt(2.0 / float(n_inputs + n_outputs))
        weight = np.random.normal(0, limit, size=(n_inputs, n_outputs))

    elif method == "he_uniform":
        limit = np.sqrt(6.0 / float(n_inputs))
        weight = np.random.uniform(-limit, limit, size=(n_inputs, n_outputs))

    elif method == "he_normal":
        limit = np.sqrt(2.0 / float(n_inputs))
        weight = np.random.normal(0, limit, size=(n_inputs, n_outputs))

    elif method == "lecun_uniform":
        limit = np.sqrt(3.0 / float(n_inputs))
        weight = np.random.uniform(-limit, limit, size=(n_inputs, n_outputs))

    elif method == "lecun_normal":
        limit = np.sqrt(1.0 / float(n_inputs))
        weight = np.random.normal(0, limit, size=(n_inputs, n_outputs))

    else:
        raise ValueError(
            f"Unknown initialization method '{method}'. "
            f"Valid options are: 'random', 'xavier_uniform', 'xavier_normal', "
            f"'he_uniform', 'he_normal', 'lecun_uniform', 'lecun_normal'."
        )

    return weight


def initialize_biases(n_outputs, value=0.0):
    """Initialize biases for a layer.

    Args:
        n_outputs (int): Number of output units.
        value (float, optional): Bias value to initialize with. Defaults to 0.0.
            It's set as optional since some activation functions may benefit from non-zero biases.
    Returns:
        numpy.ndarray: Bias vector of shaeo (n_outputs, 1).
    """
    print("type of n_outputs:", type(n_outputs))
    return np.full((n_outputs, 1), value)
