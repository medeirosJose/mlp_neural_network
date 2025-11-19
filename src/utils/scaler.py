import numpy as np

class StandardScaler:
    def __init__(self):

        self.mean = None
        self.std = None

    def fit(self, data):
        """ 
        Calculate the mean and standard deviation to be used in the scale.
        """
        self.mean = np.mean(data, axis=0)
        self.std = np.std(data, axis=0)

        self.std[self.std == 0] = 1.0
        return self
    
    def transform(self, data):
        """
        Applies standardization
        
        (z = (x - u) / s)

        """
        if self.mean is None:
            raise RuntimeError("Scaler has not been fitted yet.")
        
        return (data - self.mean) / self.std
    
    def inverse_transform(self, data):
        """
        Reverts the scale of the data to the original representation.

        (X_original = (X_scaled * std) + mean)
        """
        if self.mean is None:
           raise RuntimeError("Scaler has not been fitted yet.")
        
        return (data * self.std) + self.mean