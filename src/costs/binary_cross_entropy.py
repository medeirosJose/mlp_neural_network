"""Binary Cross Entropy (BCE) cost function implementation"""

import numpy as np

def binary_cross_entropy(real_values, predicted_values):
    """
    Binary Cross Entropy cost function implementation which is defined as:
    -1/n * ( sum(yi * log(p(yi)) + (1 - yi) * log(1 - p(yi))) )
    
    Args:
        real_values (array): Input array.
        predicted_values (array): Input array
    Returns:
        float: the cost result calculated.
    """
    #avoid log(0), cause generate infinite result
    eps = 1e-15
    predicted_values = np.clip(predicted_values, eps, 1 - eps)
    n = real_values.shape[0]
    return -(np.sum(real_values * np.log(predicted_values) +
                    (1 - real_values) * np.log(1 - predicted_values)
                )
            )/n

def binary_cross_entropy_derivative(real_values, predicted_values):
    """
    Binary Cross Entropy cost function derivative implementation which is defined as:
    ((1-y)/(1-p))-y/p
        
    Args:
        real_values (array): Input array.
        predicted_values (array): Input array
    Returns:
        float: the cost result calculated.
    """
    #avoid log(0), cause generate infinite result
    eps = 1e-15
    predicted_values = np.clip(predicted_values, eps, 1 - eps)
    return (1 - real_values) / (1 - predicted_values) - real_values / predicted_values

def binary_cross_entropy_derivative_with_sigmoid(real_values, predicted_values):
    """
    Binary Cross Entropy cost function derivative implementation, 
    when the last layer uses sigmoid activation function 
    which is defined as: y-p
        
    Args:
        real_values (array): Input array.
        predicted_values (array): Input array
    Returns:
        float: the cost result calculated.
    """
    return predicted_values - real_values
