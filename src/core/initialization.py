import numpy as np


# making both method and activation_function optional
def initialize_weights(
    n_inputs,
    n_outputs,
    method="random",
):

    weight = 0
    if method == "random":
        weight = np.random.randn(n_inputs, n_outputs) * 0.1
    elif method == "xavier":
        pass
    elif method == "he":
        pass
    elif method == "lecun":
        pass
    else:
        raise ValueError(
            f"Unknown initialization method '{method}'. "
            f"Valid options are: 'random', 'xavier', 'he', 'lecun'."
        )

    return weight


def initialize_biases():
    pass
