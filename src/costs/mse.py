import numpy as np

def mse(real_values, predicted_values):
    """Mean Squared Error cost function which is defined as 1/n(sum(yi-yi^)^2).
    
     It's range is between 0 and 1.

    Args:
        x (array): Input array.
    Returns:
        array: the mean squared error for the input.
    """
    return np.mean((real_values - predicted_values)**2)

