from src.core.initialization import initialize_weights, initialize_biases


# interesting video for this part -> https://www.youtube.com/watch?v=gmjzbpSVY1A&list=PLQVvvaa0QuDcjD5BAw2DxE6OF2tius3V3&index=6
class Layer:
    def __init__(
        self,
        n_inputs,
        n_outputs,
        activation_function,
        weight_init_method="random",
        bias_init_value=0.0,
    ):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs

        self.activation_function = activation_function

        self.weights = initialize_weights(n_inputs, n_outputs, weight_init_method)
        self.biases = initialize_biases(n_outputs, bias_init_value)

    def fastForward():
        pass

    # we might need all activation functions derivatives here later
    def backPropagation():
        pass
