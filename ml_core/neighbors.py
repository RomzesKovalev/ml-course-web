"""Двумерная классификация. Все варианты k используют одинаковое разбиение."""
import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier


def boundary(dataset, noise, k, weights):
    if dataset == "moons":
        x, y = make_moons(260, noise=noise, random_state=42)
    else:
        x, y = make_blobs(260, centers=[(-1, -0.5), (1, 0.5)],
                          cluster_std=0.25 + 2.5 * noise, random_state=42)
    train, test, yt, yv = train_test_split(x, y, test_size=0.3, stratify=y, random_state=42)
    model = KNeighborsClassifier(n_neighbors=k, weights=weights, algorithm="kd_tree")
    model.fit(train, yt)
    axes = [np.linspace(col.min() - 0.25, col.max() + 0.25, 144) for col in x.T]
    xx, yy = np.meshgrid(*axes)
    regions = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    return axes, regions, [(train, yt), (test, yv)], model.score(train, yt), model.score(test, yv)
