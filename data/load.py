import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from tensorflow.keras.datasets import cifar10

# Load MNIST
def load_MNIST():
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X, y = mnist['data'], mnist['target'].astype(int)

    # Normalize
    X = X / 255.0

    # Train / test split
    num_train = 500
    X_train, X_test = X[:num_train], X[num_train:]
    y_train, y_test = y[:num_train], y[num_train:]

    print(X_train.shape, y_train.shape)
    
    return X_train, X_test, y_train, y_test

def load_CIFAR_10():
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    
    subset = 5000

    X_train_small = X_train[:subset]
    y_train_small = y_train[:subset]

    # Flatten
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    # Normalize
    X_train = X_train.astype(np.float32) / 255.0
    X_test = X_test.astype(np.float32) / 255.0

    y_train = y_train.flatten()
    y_test = y_test.flatten()

    print(X_train.shape)
    
    return X_train, X_test, y_train, y_test