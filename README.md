# Re-build Everything From Scratch

## Project Overview

This repository is a step-by-step reimplementation of introductory deep learning exercises ([reminiscent of Stanford CS231n](https://cs231n.github.io/)): training a linear softmax classifier and a two-layer fully-connected neural network from scratch using NumPy. The intent is pedagogical: implement forward/backward passes, train with SGD (and momentum), inspect gradients, and visualize learned weights and loss curves.

---

## File Structure

- [train.py](train.py) — main training scripts / experiment runner that orchestrates experiments for Softmax and Two-Layer net.
- [models/linear_classifier.py](models/linear_classifier.py) — vectorized and (attempted) naive implementations of softmax loss and gradient.
- [models/two_layer_net.py](models/two_layer_net.py) — `TwoLayerNet` class providing forward pass, ReLU activation, softmax loss, and analytic backward pass returning gradients.
- [data/load.py](data/load.py) — helper functions to load MNIST (`mnist_784`) and CIFAR-10 datasets, normalize and split.
- [assets/](assets/) — saved figures (loss curves and training visualizations) used in the report.

---

## Data Description

- MNIST (grayscale, 28×28) flattened to vectors of length $784$. Intended for Day-1 experiments.
- CIFAR-10 (RGB, 32×32) flattened to vectors of length $3072$. Used for later experiments highlighting the limitations of fully-connected networks on natural images.

The loader functions:
- `load.load_MNIST()` loads MNIST via `fetch_openml`, normalizes to $[0,1]$ and returns a small training subset (first 500 examples) and the remaining test set.
- `load.load_CIFAR_10()` loads CIFAR-10 using `tensorflow.keras.datasets.cifar10`, uses a subset (first 5000 training examples by default), flattens images, and normalizes to $[0,1]$.

---

## Implementation Notes & Math Intuition

### Softmax Linear Classifier (Day 1)

- Model: scores $s = XW$ where $X$ is input (shape $N\times D$) and $W$ is weights ($D\times C$).

- Softmax probabilities for sample $i$:
$$p_{ij} = \frac{e^{s_{ij}}}{\sum_{k} e^{s_{ik}}}$$

- Loss (cross-entropy with L2 regularization):
$$L = -\frac{1}{N} \sum_{i} \log p_{i,y_i} + \lambda \|W\|_2^2$$

- Gradient derivation (vectorized): form $P$ matrix of probabilities, subtract 1 for correct class rows, divide by $N$, then:

 $$ \nabla W = X^T P + 2\lambda $$

In code: see `models/linear_classifier.py` — `softmax_vectorized` returns `(loss, dw)`.

### Two-Layer Fully Connected Network (Day 2)

- Architecture: Input → Linear (W1,b1) → ReLU → Linear (W2,b2) → Softmax

- Forward pass:
  - $z^{(1)} = X W_1 + b_1$
  - $a^{(1)} = \text{ReLU}(z^{(1)}) = \max(0, z^{(1)})$
  - $s = a^{(1)} W_2 + b_2$ (scores)

- Loss: cross-entropy on $s$ + L2 on both weight matrices.

- Backprop (high level):
  - From softmax scores compute $dscores$ same as softmax case.
  - $\nabla_{W2} = a^{(1)T} dscores + 2\lambda W_2$
  - Propagate to hidden: $da^{(1)} = dscores W_2^T$ and through ReLU use mask $(z^{(1)}>0)$ to get $dz^{(1)}$.
  - $\nabla_{W1} = X^T dz^{(1)} + 2\lambda W_1$ and biases by summing across batch.

See `models/two_layer_net.py` for the exact implementation in `TwoLayerNet.loss()`.

---

## Training Loops & Optimization (Day 3)

train.py contains training routines and experimental harnesses:

- `train_softmax(W, X, y, lr=1e-1, regu=1e-5, epochs=10, batch_size=200)`:
  - Repeats `epochs` iterations. On each iteration samples a minibatch of size `batch_size`, computes loss and gradient with `softmax_vectorized`, and performs a parameter update `W -= lr * grad` (vanilla SGD step).
  - Learning rate in examples: `1e-1` (0.1). Regularization default `1e-5` but other values (e.g., `1e-2`) are used when running experiments.

- `two_layer_net_tarin(net, X, y, lr=1e-1, reg=1e-5, epochs=2000, batch_size=200)`:
  - For each epoch, samples minibatch, computes `(loss, grads) = net.loss(X_batch, y_batch, reg)`, then updates each parameter with simple gradient descent: `param -= lr * grads[param]`.
  - Prints gradient norms every iteration and logs loss history.
  - Typical hyperparameters in this repo: `lr=0.1`, `hidden_size=128`, `epochs=2000`, `batch_size=200`, `reg` explored around `1e-2`.

- `two_layer_net_tarin_with_momentum(...)`:
  - Implements classical momentum with velocity dictionary initialized to zeros.
  - Update rule per parameter:
  
  $$v \leftarrow \mu v - \eta \nabla \quad\text{and}\quad param \leftarrow param + v$$

  where `mu = 0.9` and `eta = lr` (0.1 in examples).

- Accuracy helpers:
  - `accuracy(W, X, y)` for linear classifier (predict via `argmax(X.W)`).
  - `accuracy_two_layer(net, X, y)` computes forward pass manually and returns mean accuracy.

---

## Experiments & Results (Day 1–4)

The repository runs two primary experimental setups in `train.py`:

1. Softmax on MNIST (Day 1 ideas)
   - Small subset of MNIST can be used to visualize learned weight vectors (reshape weights to 28×28) to interpret class templates.
   - Typical behavior: slow convergence when using small data / vanilla SGD without tuning.
   - Asset: loss curve `assets/softmax_training_loss.png`.

   ![Softmax loss](assets/softmax_training_loss.png)

2. Two-Layer Fully Connected Net on CIFAR-10 (Days 2–4 experiments)
   - Network: input size `3072` (32×32×3 flattened) → hidden `128` → output `10`.
   - Training with vanilla SGD vs. SGD+momentum; plots saved in `assets/`.

   - Example loss curves:

   ![Two-layer loss](assets/two_layer_nerwork_training_loss.png)

   ![Two-layer with momentum](assets/two_layer_nerwork_training_loss_with_momentum.png)

   - CIFAR-specific variations (separate asset files indicate CIFAR runs):

   ![Two-layer CIFAR](assets/two_layer_nerwork_training_loss_cifar10_dataset.png)

   ![Two-layer momentum CIFAR](assets/two_layer_nerwork_training_loss_with_momentum_cifar10_dataset.png)

Observations typically reported in such experiments (and reflected by the code’s intent):
- A small fully-connected net can fit small subsets but generalizes poorly on natural images — the flattened input loses spatial structure and FC layers have limited inductive bias for images.
- Momentum stabilizes and speeds up convergence in many runs (compare momentum vs no-momentum plots).
- Visualizing first-layer weights (reshape W1 columns to image shape) often shows noisy patterns for natural images, indicating weak feature learning compared to convolutional networks.

---

## How to Run

Prerequisites (suggested in a virtual environment):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy matplotlib scikit-learn tensorflow
```

Then run the main training script:

```powershell
python train.py
```

Notes:
- `train.py` currently executes the two-layer net CIFAR-10 experiments by default (it calls `load_CIFAR_10()` and sets `TwoLayerNet(3072, 128, 10)`).
- To run the MNIST softmax example, uncomment `load_MNIST()` in `train.py` and call `softmax_test(...)` or adapt the `if __name__=="__main__"` block.
- Adjust `epoch`, `reg`, `lr`, `batch_size`, and `hidden_size` inside `train.py` or by editing the training call parameters.

---

## Hyperparameters Found in Code

- Learning rate (lr): `1e-1` (0.1) used in `train.py` for both softmax and two-layer runs.
- Regularization (`reg` / `regu`): defaults vary — `1e-5` in many training functions, but `train.py` sets `reg = 1e-2` for the main run.
- Batch size: `200` (minibatch sampling in training loops).
- Hidden size: `128` (TwoLayerNet created with hidden size 128 in `train.py`).
- Momentum coefficient: `mu = 0.9`.
- Epochs: softmax default 10, two-layer default 2000 (set in train.py to 2000 for CIFAR-10 runs).

---

## Insights & Takeaways

- Overfitting vs. generalization: On small datasets, fully-connected nets can overfit; regularization and early stopping help. With CIFAR-10, flattening images removes spatial locality; the model has insufficient inductive bias to capture hierarchical feature structure — hence convolutional nets (CNNs) outperform FCs.

- Optimization: Simple SGD can converge but is noisy; momentum often speeds up and stabilizes training.

- Visualization: For MNIST the learned weights of a linear classifier often look like digit prototypes. For CIFAR-10, first-layer weights are noisy and uninterpretable unless stronger structure is enforced.

---


## References & Notes

- See implemented modules for exact code:
  - [train.py](train.py)
  - [models/linear_classifier.py](models/linear_classifier.py)
  - [models/two_layer_net.py](models/two_layer_net.py)
  - [data/load.py](data/load.py)
