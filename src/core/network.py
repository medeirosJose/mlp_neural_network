""" Module for the neutral network class"""
import numpy as np
from src.core.layer import Layer 
from src.costs.gradient_descent import gradient_descent_layer
#from src.costs.cce import cce, cce_derivative
#from src.costs.mse import mse, mse_derivative

class Network:
    """
    The main Network class.

    Manages the Layer list and the complete training process
    (Forward, Backward, Gradient Descent).
    """
    def __init__(
            self,
            cost_function,
            cost_derivative,
            learning_rate=0.01
    ):
        self.layers = []
        self.cost = cost_function
        self.cost_deriv = cost_derivative
        self.learning_rate = learning_rate

    def add_layer(self, layer):
        """
        Adds a layer to the network
        """
        self.layers.append(layer)

    def feed_forward(self, inputs):
        """
        Execute the feedforward for all layers.
        """
        current_out = inputs

        for layer in self.layers:
            current_out = layer.feed_forward(current_out)

        return current_out

    def back_propagation(self):
        pass

    def gradient_descent(self):
        """
        Execute the gradient descent.
        
        Updates the weights and biases of each layer
        """
        for layer in self.layers:
            w_next, b_next = gradient_descent_layer(
                weights=layer.weights,
                biases=layer.biases,
                dw=layer.d_weights,
                db=layer.d_biases,
                learning_rate=self.learning_rate
            )
            layer.weights = w_next
            layer.biases = b_next

    def fit(self):
        pass