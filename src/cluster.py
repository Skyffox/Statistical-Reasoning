"""k-means clustering on a two-dimensional toy data set, plotted step by step."""

# X is the usual name for a data matrix.
# pylint: disable=invalid-name

import matplotlib.pyplot as plt
import numpy as np


def make_data(rng, n_per_cluster=50):
    """Return points drawn around four well separated centers."""
    centers = np.array([[0, 0], [6, 6], [6, 0], [0, 6]])
    return np.vstack([rng.standard_normal((n_per_cluster, 2)) + c for c in centers])


def kmeans(X, k, rng, on_step=None):
    """Cluster the rows of X into k groups.

    The centers start at random positions inside the bounding box of X.
    `on_step(X, assignments, centers)` is called after every iteration.
    Returns the cluster index of every point and the final centers.
    """
    centers = rng.uniform(X.min(axis=0), X.max(axis=0), size=(k, X.shape[1]))
    assignments = None

    while True:
        # Distance from every point to every center, shape (n_points, k).
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        new_assignments = distances.argmin(axis=1)
        if assignments is not None and np.array_equal(assignments, new_assignments):
            return assignments, centers
        assignments = new_assignments

        # Move every center to the mean of its points.
        # A center without any points stays where it is.
        for i in np.unique(assignments):
            centers[i] = X[assignments == i].mean(axis=0)

        if on_step is not None:
            on_step(X, assignments, centers)


def draw_clusters(X, assignments, centers):
    """Plot every cluster in its own color, with the centers as red dots."""
    k = len(centers)
    colors = plt.get_cmap("gist_rainbow")(np.arange(k) / k)

    _, ax = plt.subplots()
    for i, color in enumerate(colors):
        points = X[assignments == i]
        ax.plot(points[:, 0], points[:, 1], "x", color=color)
    ax.plot(centers[:, 0], centers[:, 1], "ro")
    plt.show()


def main():
    """Cluster random data and show a plot after every iteration."""
    rng = np.random.default_rng()
    X = make_data(rng)

    plt.plot(X[:, 0], X[:, 1], "+")
    plt.show()

    kmeans(X, k=4, rng=rng, on_step=draw_clusters)


if __name__ == "__main__":
    main()
