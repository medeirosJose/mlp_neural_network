"""Module for the neutral network class"""

import numpy as np
from src.costs.gradient_descent import gradient_descent_layer


class Network:
    """
    The main Network class.

    Manages the Layer list and the complete training process
    (Forward, Backward, Gradient Descent).
    """

    def __init__(self, cost_function, cost_derivative, learning_rate=0.01):
        self.layers = []
        self.cost = cost_function
        self.cost_deriv = cost_derivative
        self.learning_rate = learning_rate

    def add_layer(self, layer):
        """
        Adds a layer to the network.

        Args:
            layer (Layer): A Layer object
        """
        self.layers.append(layer)

    def feed_forward(self, inputs):
        """
        Execute the feedforward for all layers.

        Args:
            inputs (array): The input data for the network.

        Returns:
            array: The final output (prediction) from the last layer.
        """
        current_out = inputs

        for layer in self.layers:
            current_out = layer.feed_forward(current_out)

        return current_out

    def back_propagation(self, y_train, y_pred):
        """
        Execute the backward phase of backpropagation through all layers,
        starting from the last one.

        Computes the derivative of the cost function with respect to the network's
        output (initial error) and propagates this error backward through each layer.
        Each layer returns the error to be propagated to the previous one.

        Args:
            y_train (array): The true labels.
            y_pred  (array): The predicted output from the network.
        """
        error = self.cost_deriv(y_train, y_pred)

        for layer in reversed(self.layers):
            error = layer.back_propagation(error)

    def gradient_descent(self):
        """
        Execute the gradient descent.

        Iterates over all layers in the network and updates their weights
        and biases using the gradients calculated during the backpropagation
        pass and the network's learning rate.

        """
        for layer in self.layers:
            w_next, b_next = gradient_descent_layer(
                weights=layer.weights,
                biases=layer.biases,
                dw=layer.d_weights,
                db=layer.d_bias,
                learning_rate=self.learning_rate,
            )
            layer.weights = w_next
            layer.biases = b_next

    def predict(self, x):
        """
        Generates predictions for the given input data using the network.

        Passes the input through all network layers in a forward pass
        to compute the output values.

        Args:
            X (array): The input data for which predictions are to be made.

        Returns:
            array: The network's output predictions for the input data.
        """
        return self.feed_forward(x)

    def train(self, x_train, y_train, epochs, batch_size=0):
        """
        The main training loop of the network.

        iterates over the training data for a number of epochs,
        executing the complete learning cycle (forward, backward, update)

        Args:
            X_train (array): The input data for training.
            y_train (array): The training labels (correct answers).
            epochs (int): The number of times the training cycle should
              be repeated over the entire dataset.
        """
        if not isinstance(epochs, int) or epochs <= 0:
            raise ValueError("epochs must be a positive integer")

        if batch_size is None or batch_size == "" or batch_size is False:
            batch_size = 0

        if isinstance(batch_size, int) and batch_size < 0:
            raise ValueError("batch_size must be non-negative")

        print(f"Starting training by {epochs} epochs...")
        num_samples = x_train.shape[1]

        loss_history = []

        # training without mini-batches (full-batch gradient descent)
        if batch_size == 0:

            for epoch in range(1, epochs + 1):
                y_pred = self.feed_forward(x_train)
                cost = self.cost(y_train, y_pred)

                loss_history.append(cost)

                self.back_propagation(y_train, y_pred)
                self.gradient_descent()

                if epoch % 5 == 0 or epoch == 1:
                    print(f"[ Epoch {epoch}/{epochs} ] --- Cost: {cost:.4f}")

            print("Complete training")
            return {"loss": loss_history, "y_pred_train": y_pred}

        # main training loop: iterate over epochs, shuffle data
        for epoch in range(1, epochs + 1):

            random_indices = np.random.permutation(num_samples)
            x_shuffled = x_train[:, random_indices]
            y_shuffled = y_train[:, random_indices]

            epoch_cost = 0.0
            num_batches = 0

            # iterate over mini-batches within the current epoch
            for start_idx in range(0, num_samples, batch_size):
                end_idx = start_idx + batch_size

                x_batch = x_shuffled[:, start_idx:end_idx]
                y_batch = y_shuffled[:, start_idx:end_idx]

                y_pred = self.feed_forward(x_batch)
                cost = self.cost(y_batch, y_pred)
                epoch_cost += cost
                num_batches += 1

                self.back_propagation(y_batch, y_pred)
                self.gradient_descent()

            avg_cost = epoch_cost / num_batches
            loss_history.append(avg_cost)

            if epoch % 5 == 0 or epoch == 1:
                print(f"[ Epoch {epoch}/{epochs} ] --- Cost: {avg_cost:.4f}")

        print("Complete training")

        final_pred = self.feed_forward(x_train)

        return {"loss": loss_history, "y_pred_train": final_pred}
