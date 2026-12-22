"""Итерации Ллойда с воспроизводимыми начальными центрами."""
from pathlib import Path

import numpy as np
from sklearn.cluster import kmeans_plusplus
from sklearn.datasets import make_blobs


def points(mode):
    if mode == "map":
        return np.loadtxt(Path(__file__).parent / "data/california.csv", delimiter=",", skiprows=1)
    return make_blobs(n_samples=240, centers=[(-3, 2), (3, 3), (0, -3), (4, -2)],
                      cluster_std=0.95, random_state=42)[0]


def assign(x, centers):
    squared = ((x[:, None, :] - centers) ** 2).sum(axis=2)
    return squared.argmin(axis=1), float(squared.min(axis=1).sum())


def steps(x, k, init):
    if init == "k-means++":
        centers, _ = kmeans_plusplus(x, n_clusters=k, random_state=42)
    else:
        centers = np.random.default_rng(42).choice(np.unique(x, axis=0), k, replace=False)
    labels, inertia = assign(x, centers)
    frames = [(centers, labels, inertia, 0.)]
    for _ in range(300):
        new = np.array([x[labels == i].mean(axis=0) if (labels == i).any() else c
                        for i, c in enumerate(centers)])
        shift = float(np.linalg.norm(new - centers, axis=1).max())
        updated, inertia = assign(x, new)
        frames.append((new, updated, inertia, shift))
        if np.array_equal(updated, labels):
            break
        centers, labels = new, updated
    return frames


def elbow(x, init):
    return [steps(x, k, init)[-1][2] for k in range(1, 11)]
