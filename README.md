## Notice

This GitHub repository is a mirror/migration of the project originally developed and hosted on the Federal University of Santa Catarina GitLab instance:

https://codigos.ufsc.br/medeiros.jose/rede-neural-mlp

The commit history, branches, and tags were preserved during the migration whenever possible.

----

<div style="width: 100%; padding: 20px; border-radius: 12px;
            background: #f5f5f5; display: flex; align-items: center;
            gap: 20px; border: 1px solid #ddd;"><div style="font-size: 1.2rem; color: black; font-weight: bold;">
    MLP - Multi Layer Perceptron from Scratch
     </div>
<img src="https://upload.wikimedia.org/wikipedia/commons/3/3d/Neural_network.svg"
         alt="Neural Network Banner" style="height: 80px;">
          
     
</div>

<br>
This project involves implementing a Multi-Layer Perceptron (MLP) neural network from scratch using Python and NumPy. It is part of the final assignment for the Machine Learning course taught by Prof. Dr. Eduardo Inácio Camilo at Universidade Federal de Santa Catarina - UFSC. The implemented MLP should be capable of handling **regression, binary classification, and multi-class classification tasks**.

In this implementation, we are **not allowed to use** any machine learning libraries such as **TensorFlow, Keras or PyTorch**. The only libraries to help throughtout this journey is Numpy for numerical operaitons.

## Authors

- Jenifer Sofia Ovejero (22200500) 
    - @jenifer.so
- José Eduardo Medeiros Jochem (22204180)
    - @medeiros.jose
- Victória Duarte Eleutério dos Santos (22202681) 
    - @victoria.des 

## Setup Instructions

> *These setup instructions are only necessary if you intend to modify the source code.  If not, you may skip this whole section.*

This project was developed and tested using **Python 3.12**. It is also recommended that you run the following commands inside a **Python virtual environment** to prevent dependency conflicts with other Python projects on your machine.

 Follow the steps below to set up the environment:

**1. Clone this repository:**

```
git clone git@codigos.ufsc.br:medeiros.jose/rede-neural-mlp.git
```

**2. Install the required dependencies:**
```
pip install -r requirements.txt
```

## Usage Instructions

Since this is a library project, there is no need to run any main script. You can simply import the modules you need in your own scripts or Jupyter notebooks.

In case you want to try it, you may use this simple XOR example:

```python
import numpy as np
from src.core.network import Network
from src.core.layer import Layer
from src.activations.sigmoid import sigmoid, sigmoid_derivative
from src.activations.relu import relu, relu_derivative
from src.costs.mse import mse, mse_derivative

# XOR Dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]).T
y = np.array([[0, 1, 1, 0]])

# Init Network using MSE and learning rate 0.1
net = Network(cost_function=mse, cost_derivative=mse_derivative, learning_rate=0.1)

# Add Layers
# Hidden Layer: 2 inputs, 4 neurons, ReLU activation, He Uniform init
net.add_layer(
    Layer(
        n_inputs=2,
        n_outputs=4,
        activation_function=relu,
        activation_derivative=relu_derivative,
        weight_init_method="he_uniform",
    )
)

# Output Layer: 4 inputs, 1 neuron, Sigmoid activation
net.add_layer(
    Layer(
        n_inputs=4,
        n_outputs=1,
        activation_function=sigmoid,
        activation_derivative=sigmoid_derivative,
        weight_init_method="xavier_uniform",
    )
)

# Train
history = net.train(X, y, epochs=10000, batch_size=4)

# Predict
predicoes = net.predict(X)
print("Predict:", predicoes)
```

Simply copy and paste the code above into a Python script or Jupyter notebook and run it to see the MLP in action on the XOR problem.

## Project Structure

This library was organized in the following structure:

```bash
rede-neural-mlp/
├── src/
│   ├── activations/
│   │   ├── sigmoid.py
│   │   ├── relu.py
│   │   └── ...
│   ├── costs/
│   │   ├── mse.py
│   │   └── ...
│   ├── core/
│   │   ├── network.py
│   │   ├── layer.py
│   │   └── ...
│   └── utils/
│       └── ...
├── data/
├── .gitignore
├── main.py
├── requirements.txt
└── README.md
```
#### -> src/activations/
This directory contains various activation functions and their derivatives.

#### -> src/costs/
This directory contains different cost functions and their derivatives.

#### -> src/core/
This directory contains the core implementation of the MLP, including the Network and Layer classes.

#### -> src/utils/
This directory contains utility functions that support the main implementation.

### Main Components

- **Network Class**: Manages the overall structure of the MLP, including adding layers, training, and making predictions.

- **Layer Class**: Represents a single layer in the MLP, handling forward and backward propagation for that layer.

## Implemented Features

### Activation Functions
Available at `src/activations/`:

- Sigmoid
- ReLU
- Tanh
- Softmax
- ELU
- Swish
- Identity

### Cost Functions
Available at `src/costs/`:

- Mean Squared Error (MSE)
- Binary Cross-Entropy (BCE)
- Categorical Cross-Entropy (CCE)

### Weight Initialization Methods
Available at `src/core/initialization.py`:

- Random
- Xavier Uniform
- Xavier Normal
- He Uniform
- He Normal
- LeCun Uniform
- LeCun Normal

## Limitations of the Implementation

- The current implementation **may not be optimized for very large datasets** or deep networks.

- **No GPU acceleration** is utilized; all computations are performed on the CPU which may lead to slower training times and high CPU usage during intensive tasks, i.e. NMIST dataset training. Besides that, there are no parallel processing techniques implemented.

- Some activations and cost functions may not be present in this current version.

## References

Many references were used to implement this project. Below are some of the most important ones:


<details>
<summary>1. Activation Functions </summary>

- **Swish Activation Function – GeeksforGeeks**  
  https://www.geeksforgeeks.org/deep-learning/swish-activation-function/

- **A Review of Activation Function for Artificial Neural Network – Rasamoelina et al.**  
  https://2024.sci-hub.se/8170/cf9ddecdba315b9e97b834549c43b206/rasamoelina2020.pdf

- **Tanh Activation in Neural Network – GeeksforGeeks**  
  https://www.geeksforgeeks.org/deep-learning/tanh-activation-in-neural-network/

- **Sigmoid vs. Tanh – Baeldung**  
  https://www.baeldung.com/cs/sigmoid-vs-tanh-functions

- **Introduction to Activation Functions – DataCamp**  
  https://www.datacamp.com/tutorial/introduction-to-activation-functions-in-neural-networks/

</details>



<details>
<summary>2. Weight Initialization</summary>

- **Understanding Weight Initialization – PyImageSearch**  
  https://pyimagesearch.com/2021/05/06/understanding-weight-initialization-for-neural-networks/

- **Weight Initialization in Deep Neural Networks – Comet**  
  https://www.comet.com/site/blog/weight-initialization-in-deep-neural-networks/

- **Weight Initialization for Deep Learning – Machine Learning Mastery**  
  https://machinelearningmastery.com/weight-initialization-for-deep-learning-neural-networks/

- **Weight Initialization – Wikipedia**  
  https://en.wikipedia.org/wiki/Weight_initialization

- **Understanding Weight Initialization Techniques – Medium**  
  https://medium.com/@piyushkashyap045/understanding-weight-initialization-techniques-in-neural-networks-582e80a1e839

</details>


<details>
<summary>3 DevOps and Coding Standards</summary>

- **Conventional Commits**  
  https://www.conventionalcommits.org/en/v1.0.0/

- **PEP 8 – Style Guide for Python**  
  https://peps.python.org/pep-0008/

- **PEP 257 – Docstring Conventions**  
  https://peps.python.org/pep-0257/

</details>


<details>
<summary>4 Project Structure</summary>

- **Structuring ML Projects with MLOps in Mind – Towards Data Science**  
  https://towardsdatascience.com/structuring-your-machine-learning-project-with-mlops-in-mind-41a8d65987c9/

- **Directory Structure Deep Learning – Gist**  
  https://gist.github.com/Nivratti/ea81e952e07ffbbf03e6d44a7dbbef8f

</details>



<details>
<summary>5. Building Neural Networks from Scratch</summary>

- **Implementing Backpropagation with NumPy – Medium**  
  https://medium.com/@andresberejnoi/how-to-implement-backpropagation-with-numpy-andres-berejnoi-e7c14f2e683a

- **Implementing a Neural Network from Scratch – Denny Britz**  
  https://dennybritz.com/posts/wildml/implementing-a-neural-network-from-scratch

- **Constructing Neural Networks from Scratch – DigitalOcean**  
  https://www.digitalocean.com/community/tutorials/constructing-neural-networks-from-scratch

- **Intro to Neural Networks – Victor Zhou**  
  https://victorzhou.com/blog/intro-to-neural-networks/

- **Neural Network from Scratch with NumPy – GeeksforGeeks**  
  https://www.geeksforgeeks.org/numpy/implementation-of-neural-network-from-scratch-using-numpy/

- **Build a Neural Network from Scratch – Stackademic**  
  https://blog.stackademic.com/learn-to-build-a-neural-network-from-scratch-yes-really-cac4ca457efc

- **Python AI: Building Your First Neural Network – RealPython**  
  https://realpython.com/python-ai-neural-network/#python-ai-starting-to-build-your-first-neural-network

</details>

<details>
<summary>6. Data Processing</summary>

- **ML-From-Scratch by eriklindernoren – GitHub, line 104**  
  https://github.com/eriklindernoren/ML-From-Scratch/blob/master/mlfromscratch/utils/data_manipulation.py

- **Scikit Learn Preprocessing - Scikit Learn Library on GitHub, line 740**  
  https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/preprocessing/_data.py


</details>
