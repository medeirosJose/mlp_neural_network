import numpy as np


# making both method and activation_function optional
def initialize_weights(
    n_inputs,
    n_outputs,
    method="random",
):

    # maybe add initialization variants for each method,
    # like the normal distribution version of xavier and he

    weight = 0
    if method == "random":
        weight = np.random.randn(n_inputs, n_outputs) * 0.1
    elif method == "xavier_uniform":
        limit = np.sqrt(6.0 / float(n_inputs + n_outputs))
        weight = np.random.uniform(-limit, limit, size=(n_inputs, n_outputs))
    elif method == "he_uniform":
        limit = np.sqrt(6.0 / float(n_inputs))
        weight = np.random.uniform(-limit, limit, size=(n_inputs, n_outputs))
    elif method == "lecun_uniform":
        limit = np.sqrt(3.0 / float(n_inputs))
        weight = np.random.uniform(-limit, limit, size=(n_inputs, n_outputs))

    else:
        raise ValueError(
            f"Unknown initialization method '{method}'. "
            f"Valid options are: 'random', 'xavier', 'he', 'lecun'."
        )

    return weight


def initialize_biases(
    n_outputs, value=0.0
):  # value is default 0.0 but can be changed by the user if needed
    # for example in relu activations, small positive biases can help
    return np.full((1, n_outputs), value)
