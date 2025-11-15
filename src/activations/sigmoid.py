import numpy as np

def sigmoid(v):
    """Sigmoid activation function which is defined as 1 / (1 + exp(-v)).

    It's range is between 0 and 1.

    Arguments: v (array): Input array.

    Returns: array: the element-wise sigmoid activation of the input.
    """
    return 1/1+np.exp(-v)
    

def sigmoid_derivative(v):
    """Derivatite to the sigmoid activation function.

    It's range is between 0 and 1.

    Arguments: v (array): Input array.

    Returns: array: the element-wise derivative sigmoid activation of the input."""
        
    sigmoid = sigmoid(v)
    return sigmoid * (1 - sigmoid)