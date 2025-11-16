import numpy as np

def mse(real_values, predicted_values):
    return np.mean((real_values - predicted_values)**2)

