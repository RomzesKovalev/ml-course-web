import numpy as np


def generate_regression_data():
    rng = np.random.default_rng(42)

    x = np.linspace(0, 4, 50)
    y = 2 * x + 1 + rng.normal(0, 0.5, len(x))

    return x, y


def calculate_mse(x, y, w, b):
    predictions = w * x + b
    return float(np.mean((predictions - y) ** 2))


def gradient_descent(learning_rate=0.03, iterations=100):
    learning_rate = float(learning_rate)
    iterations = int(iterations)

    if not 0.001 <= learning_rate <= 1.0:
        raise ValueError("Invalid learning rate")

    if not 1 <= iterations <= 1000:
        raise ValueError("Invalid number of iterations")

    x, y = generate_regression_data()

    w = 0.0
    b = 0.0

    loss_history = [calculate_mse(x, y, w, b)]
    weight_history = [w]
    bias_history = [b]

    diverged = False

    for _ in range(iterations):
        predictions = w * x + b
        errors = predictions - y

        dw = 2 * np.mean(errors * x)
        db = 2 * np.mean(errors)

        new_w = float(w - learning_rate * dw)
        new_b = float(b - learning_rate * db)

        loss = calculate_mse(x, y, new_w, new_b)

        if not np.isfinite(loss) or loss > 1e8:
            diverged = True
            break

        w = new_w
        b = new_b

        loss_history.append(loss)
        weight_history.append(w)
        bias_history.append(b)

    return {
        "x": x.tolist(),
        "y": y.tolist(),
        "predictions": (w * x + b).tolist(),
        "w": w,
        "b": b,
        "mse": loss_history[-1],
        "loss_history": loss_history,
        "weight_history": weight_history,
        "bias_history": bias_history,
        "learning_rate": learning_rate,
        "iterations": iterations,
        "completed_iterations": len(loss_history) - 1,
        "diverged": diverged,
    }


def calculate_loss_surface():
    x, y = generate_regression_data()

    w_values = np.linspace(-1, 4, 80)
    b_values = np.linspace(-2, 4, 80)

    w_grid, b_grid = np.meshgrid(
        w_values,
        b_values,
    )

    predictions = (
        w_grid[:, :, None] * x
        + b_grid[:, :, None]
    )

    losses = np.mean(
        (predictions - y) ** 2,
        axis=2,
    )

    optimal_w, optimal_b = np.polyfit(x, y, 1)

    return {
        "w_values": w_values.tolist(),
        "b_values": b_values.tolist(),
        "losses": losses.tolist(),
        "optimal_w": float(optimal_w),
        "optimal_b": float(optimal_b),
    }