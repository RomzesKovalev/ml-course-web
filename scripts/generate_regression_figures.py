
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "static" / "images" / "lessons"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


rng = np.random.default_rng(42)

x = np.linspace(0, 10, 50)
y = 2.5 * x + 3 + rng.normal(0, 2, size=x.shape)


w = 0.0
b = 0.0

learning_rate = 0.01
iterations = 1000

loss_history = []


for _ in range(iterations):
    predictions = w * x + b
    errors = predictions - y

    mse = np.mean(errors ** 2)
    loss_history.append(mse)

    dw = 2 * np.mean(errors * x)
    db = 2 * np.mean(errors)

    w -= learning_rate * dw
    b -= learning_rate * db


predictions = w * x + b


plt.figure(figsize=(10, 6))

plt.scatter(
    x,
    y,
    color="#2563eb",
    alpha=0.75,
    label="Исходные данные",
)

plt.plot(
    x,
    predictions,
    color="#dc2626",
    linewidth=2.5,
    label="Линейная регрессия",
)

plt.title("Линейная регрессия")
plt.xlabel("Признак x")
plt.ylabel("Целевая переменная y")
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "linear_regression.png",
    dpi=150,
)

plt.close()


plt.figure(figsize=(10, 6))

plt.plot(
    range(1, iterations + 1),
    loss_history,
    color="#2563eb",
    linewidth=2,
)

plt.title("Изменение функции потерь при градиентном спуске")
plt.xlabel("Номер итерации")
plt.ylabel("Среднеквадратичная ошибка (MSE)")
plt.yscale("log")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "gradient_descent_loss.png",
    dpi=150,
)

plt.close()


print("Графики успешно созданы.")
print(f"Коэффициент w: {w:.4f}")
print(f"Коэффициент b: {b:.4f}")
print(f"Начальная MSE: {loss_history[0]:.4f}")
print(f"Итоговая MSE: {np.mean((predictions - y) ** 2):.4f}")
print(f"Папка сохранения: {OUTPUT_DIR}")
