import numpy as np

def softmax(v):
    """Softmax activation function which is defined as exp(vi)/sum(exp(vj)).

    It's range is between 0 and 1.

    Arguments: x (array): Input array.

    Returns: array: the element-wise softmax activation of the input.
    """
    exp = np.exp(v)
    return exp/np.sum(exp, axis=1, keepdims=True)
