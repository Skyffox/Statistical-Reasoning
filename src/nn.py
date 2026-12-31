"""
Neural Network in Numpy

In this 'toy' implementation of a neural network we will follow the notational
conventions used by Andrew Ng in his Coursera course as close as possible.

This implementation is based on the one from XXX.

Throughout the program we will keep our data organized in rows. Feature vectors
are the rows in an array. The learning set is thus an array with shape (m,n).

Consider two consecutive layers l1 and l2 and let the activation of layer l1
be a vector a1 of shape (s1,).
The activation a2 of layer l2 with shape (s2,) is then given by

a2 = g(theta @ aa1)

where theta is the weight matrix describing the linear combinations of
activations in the l1 layer resulting in the z2 vector (note that a2=g(z2)).
Here we have used the notation aa1 to denote the vector a1 with an added bias
element equal to one.

Note that theta is of shape (s2, s1+1)

In case we stack a lot of activation vectors to form a (m, s1) array A1 we
cannot write

z2 = theta @ aa1
(m,s2) /= (s2,s1+1) (m,s1+1)

but we have to write

z2 = (theta @ aa1.T).T
   = aa1 @ theta.T

This is used in the predict method of the NN class.

@author: rein
"""

# The capital names (X, Y, A, Z, Delta) follow the notation explained above.
# pylint: disable=invalid-name

import numpy as np


def sigm(v):
    """The sigmoid function."""
    return 1 / (1 + np.exp(-v))


def sigm_prime(v):
    """The derivative of the sigmoid function."""
    return sigm(v) * (1 - sigm(v))


def add_bias(A):
    """Prepend a column of ones to A."""
    return np.hstack((np.ones((len(A), 1)), A))


class NNClassifier:
    """Fully connected feed-forward network trained with gradient descent."""

    def __init__(self, layer_sizes):
        """Start with random weights; `layer_sizes` is the number of nodes per layer.

        The first layer is the input and the last layer is the output.
        thetas[i] holds the weights from layer i to layer i + 1.
        """
        self.thetas = []
        for s_in, s_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
            # Uniform weights in [-eps, eps], scaled to the layer sizes so that
            # the sigmoids do not start in their flat (slowly learning) range.
            eps = np.sqrt(6 / (s_in + s_out))
            self.thetas.append(2 * eps * np.random.rand(s_out, s_in + 1) - eps)

        # Activations, weighted sums and errors per layer, filled in by predict() and backprop().
        self.As = []
        self.Zs = []
        self.Deltas = []

    def predict(self, X, save=False):
        """Forward pass; `save` keeps the activations needed by backprop."""
        A = X
        if save:
            self.As = [A]
            self.Zs = [None]  # the input layer has no Z; keeps the indices equal to As

        for theta in self.thetas:
            Z = add_bias(A) @ theta.T
            A = sigm(Z)
            if save:
                self.As.append(A)
                self.Zs.append(Z)
        return A

    def backprop(self, Y):
        """Calculate the error (delta) of every layer, from the output backwards.

        Uses the activations stored by predict(X, save=True).
        """
        n_layers = len(self.As)
        self.Deltas = [None] * n_layers  # the input layer has no error
        # With the cross-entropy cost, the derivative of the sigmoid cancels out
        # in the output layer and only the difference with the target remains.
        self.Deltas[-1] = self.As[-1] - Y
        for i in range(n_layers - 2, 0, -1):
            # Skip column 0 of theta: no error flows back to the bias.
            self.Deltas[i] = self.Deltas[i + 1] @ self.thetas[i][:, 1:] * sigm_prime(self.Zs[i])

    def grad_descent(self, alpha, lmbda):
        """Update the weights with learning rate alpha and regularization lmbda."""
        m = len(self.As[0])
        for i, theta in enumerate(self.thetas):
            regterm = theta.copy()
            regterm[:, 0] = 0  # the bias is not regularized
            gradient = self.Deltas[i + 1].T @ add_bias(self.As[i])
            # In-place, so this updates the matrix in self.thetas.
            theta -= alpha / m * (gradient + lmbda * regterm)

    def fit(self, X, Y, niter, alpha, lmbda):
        """Learn the weights with `niter` gradient descent steps on all of X and Y."""
        for _ in range(niter):
            self.predict(X, save=True)
            self.backprop(Y)
            self.grad_descent(alpha, lmbda)


def main():
    """Learn the XOR function; some random starting weights do not converge."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = np.array([[0], [1], [1], [0]])

    nn = NNClassifier(layer_sizes=(2, 2, 1))
    nn.fit(X, Y, niter=10000, alpha=0.5, lmbda=0.001)
    print(nn.predict(X))


if __name__ == "__main__":
    main()
