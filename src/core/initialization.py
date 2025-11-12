import numpy as np


# making both method and activation_function optional
def initialize_weights(n_inputs, n_outputs, method=None, activation_function=None):

    if method is None and activation_function is None:
        method = "random"  # default method or maybe raise an error
    elif method is None:
        if activation_function in ["sigmoid", "tanh"]:
            method = "xavier"
        elif activation_function in ["relu", "leaky_relu"]:
            method = "he"
        elif activation_function == "selu":
            method = "lecun"
        else:
            method = "random"  # fallback

    if method == "random":  # simple random initialization
        weight = np.random.randn(n_inputs, n_outputs) * 0.1
    elif method == "xavier":  # good for sigmoid/tanh activations
        pass
    elif method == "he":  # good for ReLU activations
        pass
    elif method == "lecun":
        pass
    else:
        raise ValueError(f"Unknown initialization method - {method}")
    return weight


def initialize_biases():
    pass
