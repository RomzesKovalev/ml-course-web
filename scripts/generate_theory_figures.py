from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patches import Circle
from sklearn.datasets import make_classification, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "static"
    / "images"
    / "lessons"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#2563eb"
RED = "#dc2626"
GREEN = "#16a34a"
ORANGE = "#ea580c"


def save_figure(fig, filename):
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Created: {filename}")


def generate_eda_figures():
    area = rng.uniform(30, 120, 100)
    price = 0.13 * area + rng.normal(0, 1.2, 100)

    prices_with_outliers = np.append(
        price, [30, 35, 40]
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.boxplot(
        prices_with_outliers,
        vert=False,
        patch_artist=True,
        boxprops={"facecolor": "#bfdbfe"},
        medianprops={"color": RED, "linewidth": 2},
        flierprops={
            "marker": "o",
            "markerfacecolor": RED,
            "markeredgecolor": RED,
        },
    )

    ax.set_title("Диаграмма размаха стоимости квартир")
    ax.set_xlabel("Стоимость, млн руб.")
    ax.set_yticks([])
    ax.grid(axis="x", alpha=0.25)

    save_figure(fig, "eda_boxplot.png")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        area,
        price,
        color=BLUE,
        alpha=0.65,
        label="Наблюдения",
    )

    coefficients = np.polyfit(area, price, 1)
    line_x = np.linspace(area.min(), area.max(), 100)

    ax.plot(
        line_x,
        np.polyval(coefficients, line_x),
        color=RED,
        linewidth=2,
        label="Линия тренда",
    )

    correlation = np.corrcoef(area, price)[0, 1]

    ax.set_title(
        f"Связь площади и стоимости (r = {correlation:.2f})"
    )

    ax.set_xlabel("Площадь, м²")
    ax.set_ylabel("Стоимость, млн руб.")
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "eda_scatter.png")


def generate_classification_figures():
    z = np.linspace(-8, 8, 400)
    sigmoid = 1 / (1 + np.exp(-z))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(z, sigmoid, color=BLUE, linewidth=2.5)

    ax.axhline(
        0.5,
        color=RED,
        linestyle="--",
        label="Порог 0,5",
    )

    ax.axvline(0, color="gray", linestyle="--")

    ax.set_title("Сигмоидная функция")
    ax.set_xlabel("Линейная комбинация признаков z")
    ax.set_ylabel("Вероятность положительного класса")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "classification_sigmoid.png")

    X, y = make_classification(
        n_samples=600,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = np.linspace(0, 1, 101)

    precision_values = []
    recall_values = []
    f1_values = []

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision_values.append(
            precision_score(
                y_val, predictions, zero_division=0
            )
        )

        recall_values.append(
            recall_score(
                y_val, predictions, zero_division=0
            )
        )

        f1_values.append(
            f1_score(
                y_val, predictions, zero_division=0
            )
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        thresholds,
        precision_values,
        color=BLUE,
        label="Precision",
    )

    ax.plot(
        thresholds,
        recall_values,
        color=RED,
        label="Recall",
    )

    ax.plot(
        thresholds,
        f1_values,
        color=GREEN,
        label="F1",
    )

    ax.set_title("Влияние порога классификации на метрики")
    ax.set_xlabel("Порог классификации")
    ax.set_ylabel("Значение метрики")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "classification_threshold.png")

    fpr, tpr, _ = roc_curve(y_val, probabilities)
    auc = roc_auc_score(y_val, probabilities)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        color=BLUE,
        linewidth=2.5,
        label=f"ROC-AUC = {auc:.3f}",
    )

    ax.fill_between(fpr, tpr, alpha=0.12, color=BLUE)

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Случайное ранжирование",
    )

    ax.set_title("ROC-кривая")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    save_figure(fig, "classification_roc.png")


def generate_knn_figures():
    X, y = make_moons(
        n_samples=300,
        noise=0.28,
        random_state=42,
    )

    query = np.array([0.6, 0.3])

    distances = np.linalg.norm(X - query, axis=1)
    nearest = np.argsort(distances)[:5]

    fig, ax = plt.subplots(figsize=(9, 6))

    for class_id, color in [(0, BLUE), (1, RED)]:
        ax.scatter(
            X[y == class_id, 0],
            X[y == class_id, 1],
            color=color,
            alpha=0.55,
            label=f"Класс {class_id}",
        )

    ax.scatter(
        query[0],
        query[1],
        marker="*",
        s=250,
        color=ORANGE,
        edgecolor="black",
        zorder=5,
        label="Новый объект",
    )

    for index in nearest:
        ax.plot(
            [query[0], X[index, 0]],
            [query[1], X[index, 1]],
            color="black",
            linestyle="--",
            alpha=0.8,
        )

    circle = Circle(
        query,
        distances[nearest[-1]],
        fill=False,
        linestyle="--",
        linewidth=2,
        color=GREEN,
    )

    ax.add_patch(circle)

    ax.set_title("Пять ближайших соседей нового объекта")
    ax.set_xlabel("Признак 1")
    ax.set_ylabel("Признак 2")
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(fig, "knn_neighbors.png")

    age = rng.uniform(18, 65, 80)
    income = rng.uniform(30000, 180000, 80)

    raw_data = np.column_stack([age, income])
    scaled_data = StandardScaler().fit_transform(raw_data)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(
        raw_data[:, 0],
        raw_data[:, 1],
        color=BLUE,
        alpha=0.65,
    )

    axes[0].set_title("Исходные признаки")
    axes[0].set_xlabel("Возраст")
    axes[0].set_ylabel("Доход, руб.")
    axes[0].grid(alpha=0.2)

    axes[1].scatter(
        scaled_data[:, 0],
        scaled_data[:, 1],
        color=GREEN,
        alpha=0.65,
    )

    axes[1].set_title("После стандартизации")
    axes[1].set_xlabel("Возраст (стандартизированный)")
    axes[1].set_ylabel("Доход (стандартизированный)")
    axes[1].set_aspect("equal")
    axes[1].grid(alpha=0.2)

    save_figure(fig, "knn_scaling.png")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 180),
        np.linspace(y_min, y_max, 180),
    )

    grid = np.column_stack([xx.ravel(), yy.ravel()])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, k in zip(axes, [1, 5, 20]):
        model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k),
        )

        model.fit(X_train, y_train)

        predictions = model.predict(grid).reshape(xx.shape)

        ax.contourf(
            xx,
            yy,
            predictions,
            levels=[-0.5, 0.5, 1.5],
            colors=["#bfdbfe", "#fecaca"],
            alpha=0.8,
        )

        for class_id, color in [(0, BLUE), (1, RED)]:
            ax.scatter(
                X_train[y_train == class_id, 0],
                X_train[y_train == class_id, 1],
                color=color,
                s=18,
                edgecolor="white",
                linewidth=0.3,
            )

        accuracy = model.score(X_val, y_val)

        ax.set_title(f"k = {k}, Accuracy = {accuracy:.2f}")
        ax.set_xlabel("Признак 1")
        ax.set_ylabel("Признак 2")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

    save_figure(fig, "knn_boundaries.png")

    k_values = list(range(1, 21))

    train_scores = []
    validation_scores = []

    for k in k_values:
        model = make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=k),
        )

        model.fit(X_train, y_train)

        train_scores.append(
            model.score(X_train, y_train)
        )

        validation_scores.append(
            model.score(X_val, y_val)
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        k_values,
        train_scores,
        marker="o",
        color=BLUE,
        label="Обучающая выборка",
    )

    ax.plot(
        k_values,
        validation_scores,
        marker="s",
        color=RED,
        label="Валидационная выборка",
    )

    ax.set_title("Зависимость качества kNN от количества соседей")
    ax.set_xlabel("Количество соседей k")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(k_values)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "knn_accuracy.png")


def main():
    generate_eda_figures()
    generate_classification_figures()
    generate_knn_figures()

    print()
    print("All 9 theory figures generated successfully.")


if __name__ == "__main__":
    main()