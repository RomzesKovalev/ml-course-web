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

def build_confusion_matrix_figure(result):
    matrix = result["confusion_matrix"]

    labels = [
        ["TN", "FP"],
        ["FN", "TP"],
    ]

    text = [
        [
            f"{labels[i][j]}: {matrix[i][j]}"
            for j in range(2)
        ]
        for i in range(2)
    ]

    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Доброкачественная", "Злокачественная"],
            y=["Доброкачественная", "Злокачественная"],
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=20),
            colorscale="Blues",
            showscale=True,
            zmin=0,
            zmax=114,
            colorbar=dict(
                len=0.85,
                lenmode="fraction",
                thickness=18,
                y=0.5,
                yanchor="middle",
                x=1.02,
                xanchor="left",
            ),
            hovertemplate=(
                "Фактический класс: %{y}<br>"
                "Предсказанный класс: %{x}<br>"
                "Количество: %{z}<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Предсказанный класс",
        yaxis_title="Фактический класс",
        template="plotly_white",
        height=450,
        margin=dict(
            l=170,
            r=90,
            t=25,
            b=80,
        ),
        autosize=True,
    )

    figure.update_xaxes(
        automargin=True,
        fixedrange=True,
    )

    figure.update_yaxes(
        autorange="reversed",
        automargin=True,
        fixedrange=True,
    )

    return figure

def build_roc_figure(result, roc):
    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=roc["fpr"],
            y=roc["tpr"],
            mode="lines",
            name=f"ROC-кривая (AUC = {roc['auc']:.4f})",
            line=dict(
                color="#0d6efd",
                width=3,
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Случайный классификатор",
            line=dict(
                color="#6c757d",
                dash="dash",
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[result["current_fpr"]],
            y=[result["current_tpr"]],
            mode="markers",
            name=f"Порог = {result['threshold']:.2f}",
            marker=dict(
                color="#dc3545",
                size=14,
            ),
        )
    )

    figure.update_layout(
        xaxis_title="False Positive Rate (FPR)",
        yaxis_title="True Positive Rate (TPR)",
        xaxis=dict(range=[0, 1.02]),
        yaxis=dict(range=[0, 1.02]),
        template="plotly_white",
        margin=dict(l=60, r=30, t=30, b=80),
        legend=dict(
            orientation="h",
            y=-0.2,
        ),
        autosize=True,
    )

    return figure


def build_threshold_figure(result, threshold_curve):
    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=threshold_curve["thresholds"],
            y=threshold_curve["precision"],
            mode="lines",
            name="Precision",
            line=dict(
                color="#0d6efd",
                width=3,
            ),
        )
    )

    figure.add_trace(
        go.Scatter(
            x=threshold_curve["thresholds"],
            y=threshold_curve["recall"],
            mode="lines",
            name="Recall",
            line=dict(
                color="#198754",
                width=3,
            ),
        )
    )

    figure.add_vline(
        x=result["threshold"],
        line_width=2,
        line_dash="dash",
        line_color="#dc3545",
        annotation_text=(
            f"Порог: {result['threshold']:.2f}"
        ),
        annotation_position="top",
    )

    figure.add_trace(
        go.Scatter(
            x=[result["threshold"]],
            y=[result["precision"]],
            mode="markers",
            name="Текущий Precision",
            marker=dict(
                color="#0d6efd",
                size=11,
            ),
            showlegend=False,
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[result["threshold"]],
            y=[result["recall"]],
            mode="markers",
            name="Текущий Recall",
            marker=dict(
                color="#198754",
                size=11,
            ),
            showlegend=False,
        )
    )

    figure.update_layout(
        xaxis_title="Порог классификации",
        yaxis_title="Значение метрики",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.05]),
        template="plotly_white",
        margin=dict(l=60, r=30, t=40, b=60),
        legend=dict(orientation="h"),
        autosize=True,
    )

    return figure


def build_classification_figures(
    result,
    roc,
    threshold_curve,
):
    figures = {
        "confusion_matrix": build_confusion_matrix_figure(
            result
        ),
        "roc": build_roc_figure(
            result,
            roc,
        ),
        "threshold": build_threshold_figure(
            result,
            threshold_curve,
        ),
    }

    return {
        name: json.loads(figure.to_json())
        for name, figure in figures.items()
    }