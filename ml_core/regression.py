import numpy as np

from sklearn.linear_model import LinearRegression


def generate_regression_data():
    rng = np.random.default_rng(42)

    x = np.linspace(0, 4, 100)
    y = 2 * x + 1 + rng.normal(0, 0.5, len(x))

    return x, y


def calculate_mse(x, y, w, b):
    predictions = w * x + b
    return float(np.mean((predictions - y) ** 2))


def calculate_optimal_parameters():
    x, y = generate_regression_data()

    model = LinearRegression()
    model.fit(x.reshape(-1, 1), y)

    optimal_w = float(model.coef_[0])
    optimal_b = float(model.intercept_)

    return optimal_w, optimal_b


def gradient_descent(
    learning_rate=0.03,
    iterations=100,
    initial_w=0.0,
    initial_b=0.0,
):
    learning_rate = float(learning_rate)
    iterations = int(iterations)
    initial_w = float(initial_w)
    initial_b = float(initial_b)

    if not 0.0001 <= learning_rate <= 1.0:
        raise ValueError("Invalid learning rate")

    if not 10 <= iterations <= 500:
        raise ValueError("Invalid number of iterations")

    if not -1 <= initial_w <= 4:
        raise ValueError("Invalid initial weight")

    if not -2 <= initial_b <= 4:
        raise ValueError("Invalid initial bias")

    x, y = generate_regression_data()

    w = initial_w
    b = initial_b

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

    optimal_w, optimal_b = calculate_optimal_parameters()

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
        "initial_w": initial_w,
        "initial_b": initial_b,
        "completed_iterations": len(loss_history) - 1,
        "diverged": diverged,
        "optimal_w": optimal_w,
        "optimal_b": optimal_b,
        "optimal_mse": calculate_mse(
            x, y, optimal_w, optimal_b
        ),
        "weight_difference": abs(w - optimal_w),
        "bias_difference": abs(b - optimal_b),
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

    optimal_w, optimal_b = calculate_optimal_parameters()

    return {
        "w_values": w_values.tolist(),
        "b_values": b_values.tolist(),
        "losses": losses.tolist(),
        "optimal_w": optimal_w,
        "optimal_b": optimal_b,
    }