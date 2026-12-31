"""Train the neural network from nn.py on the scikit-learn digits data set."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits

from nn import NNClassifier

N_TRAIN = 1000


def main():
    """Train on the first N_TRAIN images and test on the rest."""
    # X and Y are the usual names for the data and target matrices.
    # pylint: disable=invalid-name
    digits = load_digits()
    X, y = digits.data, digits.target
    print("Data shape:", X.shape)

    # One-hot encode the labels: one output node per digit.
    Y = (np.arange(10) == y[:, None]).astype(int)

    # 64 input pixels (8 x 8 images), 10 hidden nodes and 10 output nodes.
    nn = NNClassifier(layer_sizes=(64, 10, 10))
    nn.fit(X[:N_TRAIN], Y[:N_TRAIN], niter=1000, alpha=0.3, lmbda=10)

    y_test = y[N_TRAIN:]
    # The predicted digit is the output node with the highest activation.
    predictions = np.argmax(nn.predict(X[N_TRAIN:]), axis=1)
    print(f"Accuracy: {np.mean(predictions == y_test) * 100:.1f}%")

    # Show the first test image together with its prediction.
    plt.imshow(digits.images[N_TRAIN], cmap="gray", interpolation="nearest")
    plt.title(f"Predicted: {predictions[0]}, actual: {y_test[0]}")
    plt.show()


if __name__ == "__main__":
    main()
