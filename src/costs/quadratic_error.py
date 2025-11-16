import numpy as np

def quadratic_error(real_values, predicted_values):
    return np.mean((real_values - predicted_values)**2)

