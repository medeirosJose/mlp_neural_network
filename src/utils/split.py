"""Split of Test and Train dataset implementation."""
import numpy as np

def split(matrix_x, vector_y, test_size = 0.2, seed = 2 ):
    """
    Split the dataset into random train and test subsets.

    Args:
        matrix_x: the input feature matrix
        vector_y: the target values vector
        test_size: the proportion of the dataset to include in the test split
        seed: the seed used by the random number generator for reproducibility
    
    Retuns:
        tuple: A tuple containing (X_train, X_test, y_train, y_test)
    """

    if seed:
        np.random.seed(seed)

    indices = np.arange(matrix_x.shape[0])
    np.random.shuffle(indices)

    split_index = int(matrix_x.shape[0] * (1 - test_size))

    train_index = indices[:split_index]
    test_index = indices[split_index:]

    return (
        matrix_x[train_index],
        matrix_x[test_index],
        vector_y[train_index],
        vector_y[test_index],
    )
