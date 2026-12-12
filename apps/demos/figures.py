import json

import plotly.graph_objects as go


def build_regression_figure(result):
    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=result["x"],
            y=result["y"],
            mode="markers",
            name="Исходные данные",
            marker=dict(
                color="#0d6efd",
                size=8,
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=result["x"],
            y=result["predictions"],
            mode="lines",
            name="Линия регрессии",
            line=dict(
                color="#dc3545",
                width=3,
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Признак X",
        yaxis_title="Значение Y",
        template="plotly_white",
        margin=dict(l=60, r=30, t=30, b=60),
        legend=dict(orientation="h"),
        autosize=True,
    )

    return figure


def build_loss_figure(result):
    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=list(range(len(result["loss_history"]))),
            y=result["loss_history"],
            mode="lines",
            name="MSE",
            line=dict(
                color="#198754",
                width=3,
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Итерация",
        yaxis_title="Ошибка MSE",
        yaxis_type="log",
        template="plotly_white",
        margin=dict(l=60, r=30, t=30, b=60),
        autosize=True,
    )

    return figure


def build_trajectory_figure(result, surface):
    figure = go.Figure()

    figure.add_trace(
        go.Contour(
            x=surface["w_values"],
            y=surface["b_values"],
            z=surface["losses"],
            colorscale="Viridis",
            reversescale=True,
            colorbar=dict(title="MSE"),
            contours=dict(
                coloring="heatmap",
                showlines=True,
            ),
            name="Функция потерь",
        )
    )

    figure.add_trace(
        go.Scatter(
            x=result["weight_history"],
            y=result["bias_history"],
            mode="lines+markers",
            name="Траектория",
            line=dict(
                color="#dc3545",
                width=3,
            ),
            marker=dict(size=5),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[result["weight_history"][0]],
            y=[result["bias_history"][0]],
            mode="markers",
            name="Начальная точка",
            marker=dict(
                color="#198754",
                size=12,
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[result["w"]],
            y=[result["b"]],
            mode="markers",
            name="Конечная точка",
            marker=dict(
                color="#dc3545",
                size=12,
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[surface["optimal_w"]],
            y=[surface["optimal_b"]],
            mode="markers",
            name="Оптимальные параметры",
            marker=dict(
                color="#ffc107",
                size=16,
                symbol="star",
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Вес w",
        yaxis_title="Смещение b",
        xaxis=dict(
            range=[
                min(surface["w_values"]),
                max(surface["w_values"]),
            ]
        ),
        yaxis=dict(
            range=[
                min(surface["b_values"]),
                max(surface["b_values"]),
            ]
        ),
        template="plotly_white",
        margin=dict(l=60, r=30, t=30, b=80),
        legend=dict(
            orientation="h",
            y=-0.2,
        ),
        autosize=True,
    )

    return figure


def build_gradient_descent_figures(result, surface):
    figures = {
        "regression": build_regression_figure(result),
        "loss": build_loss_figure(result),
        "trajectory": build_trajectory_figure(
            result,
            surface,
        ),
    }

    return {
        name: json.loads(figure.to_json())
        for name, figure in figures.items()
    }