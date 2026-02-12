import numpy as np
import matplotlib.pyplot as plt
from models.linear_classifier import softmax_vectorized
from models.two_layer_net import TwoLayerNet
from data import load


def train_softmax(W, X, y, lr=1e-1, regu=1e-5, epochs=10, batch_size=200):
    loss_history = []

    for epoch in range(epochs):
        idx = np.random.choice(X.shape[0], batch_size)
        X_batch = X[idx]
        y_batch = y[idx]

        loss, grad = softmax_vectorized(W, X_batch, y_batch, regu)

        W -= lr * grad

        loss_history.append(loss)

        if epoch % 1 == 0:
            print(f"Epoch {epoch} : loss = {loss:.4f}")

    return W, loss_history


def accuracy(W, X, y):
    scores = X.dot(W)
    y_pred = np.argmax(scores, axis=1)
    return np.mean(y_pred == y)


def softmax_test(X_train, X_test, y_train, y_test, epoch, regu):
    W = 0.001 * np.random.randn(784, 10)

    W, loss_history = train_softmax(W, X_train, y_train, epochs=epoch, regu=regu)

    print("Train acc:", accuracy(W, X_train, y_train))
    print("Test acc:", accuracy(W, X_test, y_test))
    plt.plot(loss_history)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.show()

    fig, axes = plt.subplots(1, 10, figsize=(15, 4))
    for i in range(10):
        axes[i].imshow(W[:, i].reshape(28, 28), cmap="gray")
        axes[i].set_title(str(i))
        axes[i].axis("off")
    plt.show()


def two_layer_net_tarin(net, X, y, lr=1e-1, reg=1e-5, epochs=2000, batch_size=200):

    loss_history = []

    for epoch in range(epochs):
        idx = np.random.choice(X.shape[0], batch_size)
        X_batch = X[idx]
        y_batch = y[idx]

        loss, grads = net.loss(X_batch, y_batch, reg)

        for param in net.params:
            net.params[param] -= lr * grads[param]

        loss_history.append(loss)
        
        for param in grads:
            print(param, np.linalg.norm(grads[param]))

        if epoch % 1 == 0:
            print(f"Epoch : {epoch}, Loss {loss:.4f}")

    return loss_history

def two_layer_net_tarin_with_momentum(net, X, y, lr=1e-1, reg=1e-5, epochs=2000, batch_size=200):

    loss_history = []
    
    velocity = {}
    for param in net.params:
        velocity[param] = np.zeros_like(net.params[param])


    for epoch in range(epochs):
        idx = np.random.choice(X.shape[0], batch_size)
        X_batch = X[idx]
        y_batch = y[idx]

        loss, grads = net.loss(X_batch, y_batch, reg)

        mu = 0.9  # momentum coefficient

        for param in net.params:
            velocity[param] = mu * velocity[param] - lr * grads[param]
            net.params[param] += velocity[param]


        loss_history.append(loss)
        
        
        for param in grads:
            print(param, np.linalg.norm(grads[param]))

        if epoch % 1 == 0:
            print(f"Epoch : {epoch}, Loss {loss:.4f}")

    return loss_history


def accuracy_two_layer(net, X, y):
    W1, b1 = net.params["W1"], net.params["b1"]
    W2, b2 = net.params["W2"], net.params["b2"]

    z1 = X.dot(W1) + b1
    a1 = np.maximum(0, z1)
    scores = a1.dot(W2) + b2

    y_pred = np.argmax(scores, axis=1)
    return np.mean(y_pred == y)


def two_layer_net_test(trainFunction, X_train, X_test, y_train, y_test, epoch, regu):
    # net = TwoLayerNet(784, 128, 10) # For Dataset mnist_784
    net = TwoLayerNet(3072, 128, 10) # For Dataset cifar10
    loss_history = trainFunction(
        net, X_train, y_train, lr=1e-1, epochs=epoch, reg=regu
    )
    print("Train acc:", accuracy_two_layer(net, X_train, y_train))
    print("Test acc:", accuracy_two_layer(net, X_test, y_test))
    plt.plot(loss_history)
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    if trainFunction == two_layer_net_tarin: 
        plt.title("Training Loss (Two Layer Net)")
    else:
        plt.title("Training Loss (Two Layer Net) with Momentum")
    plt.show()

    W1 = net.params["W1"]

    hidden_size = W1.shape[1]

    fig, axes = plt.subplots(1, 10, figsize=(15, 4))

    for i in range(10):
        axes[i].imshow(W1[:, i].reshape(32, 32, 3), cmap="gray")
        axes[i].set_title(f"H{i}")
        axes[i].axis("off")

    plt.show()


if __name__ == "__main__":
    # X_train, X_test, y_train, y_test = load.load_MNIST()
    X_train, X_test, y_train, y_test = load.load_CIFAR_10()
    epoch = 2000
    reg = 1e-2

    
    # For Dataset mnist_784
    two_layer_net_test(two_layer_net_tarin,X_train, X_test, y_train, y_test, epoch=epoch, regu=reg)
    two_layer_net_test(two_layer_net_tarin_with_momentum, X_train, X_test, y_train, y_test, epoch=epoch, regu=reg)
    # softmax_test(X_train, X_test, y_train, y_test, epoch=epoch, regu=reg)
