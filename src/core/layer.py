"""Module for the neural network layer class"""

import numpy as np
from src.core.initialization import initialize_weights, initialize_biases

# pylint: disable=too-many-instance-attributes, too-many-arguments, too-many-positional-arguments


# interesting video for this part ->
# https://www.youtube.com/watch?v=gmjzbpSVY1A&list=PLQVvvaa0QuDcjD5BAw2DxE6OF2tius3V3&index=6
class Layer:
    """
    Represents a single layer in a neural network.

    This class encapsulates the layer's weights, biases, and the
    logic for both the forward and backward propagation.

    Attributes:
        weights (array): The weight matrix (W) of the layer
        biases (array): The bias vector (b) of the layer
        activation (function): The activation function to be used
        activation_deriv (function): The derivative of the activation function
        inputs (array): Saves the input from the feedForward pass
        v (array): Saves the linear combination (V) from the feedForward pass
    """

    def __init__(
        self,
        n_inputs,
        n_outputs,
        activation_function,
        activation_derivative,
        weight_init_method="random",
        bias_init_value=0.0,
    ):
        """
        Initializes the layer's parameters (weights and biases).

        Args:
            n_inputs (int): The number of input neurons for this layer.
            n_outputs (int): The number of output neurons for this layer.
            activation_function (function): The activation function for this layer
            activation_derivative (function): The derivative of the activation function
            weight_init_method (function or str): Method used to initialize the layer's weights, 
                as, 'random', 'xavier', 'he', 'lecun'.
            bias_init_value:  Initial value(s) for the bias term(s) of the layer.
        """

        self.n_inputs = n_inputs
        self.n_outputs = n_outputs

        self.activation_function = activation_function
        self.activation_derivative = activation_derivative

        self.inputs = None
        self.v = None

        self.weights = initialize_weights(n_inputs, n_outputs, weight_init_method)
        self.biases = initialize_biases(n_outputs, bias_init_value)
        self.d_weights = None
        self.d_bias = None

    def feed_forward(self, inputs):
        """
        Executes feedforward for this layer.

        Args:
            inputs (array): The output (activation) of the previous layer
            Shape: (n_inputs, num_samples)
        Returns:
            array: The output (activation) of this layer
        """
        # Summation (∑)
        v = np.dot(self.weights, inputs) + self.biases

        # Activation
        outputs = self.activation_function(v)

        # Saves the values
        self.inputs = inputs
        self.v = v

        return outputs

    def back_propagation(self, error):
        """
        Executes backpropagation for this layer.

        Args:
            inputs (array): The output error of the previous layer
        Returns:
            array: The output cost of this layer
        """

        # calculate the derivative of the activation function
        local_gradient = self.activation_derivative(self.v)

        # calculate the cost of this layer
        delta = error * local_gradient

        # calculate the weights gradient
        self.d_weights = np.dot(delta, self.inputs.T)

        # calculate the bias gradient
        self.d_bias = np.sum(delta, axis=1, keepdims=True)

        # propagate the cost
        error_propagated = np.dot(self.weights.T, delta)

        return error_propagated
