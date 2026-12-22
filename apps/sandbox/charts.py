"""Фигуры Plotly для json_script. Имена из CSV считаются недоверенным текстом."""
from html import escape

import plotly.graph_objects as go

from ml_core.eda import histogram


def label(text):
    return escape(text[:32] + ("…" if len(text) > 32 else ""))


def figures(numeric):
    charts = {}
    for name in numeric:
        values = histogram(numeric[name])
        if values is None:
            continue
        x, y = values
        fig = go.Figure(go.Bar(x=x, y=y, marker_color="#235bca"))
        fig.update_layout(template="none", title="Распределение значений", bargap=0.04,
                          xaxis_title=label(name), yaxis_title="Число строк")
        charts[name] = fig.to_dict()
    corr = None
    if len(numeric.columns) > 1:
        names = [label(name) for name in numeric]
        matrix = numeric.corr().round(3)
        z = matrix.astype(object).where(matrix.notna(), None).values.tolist()
        fig = go.Figure(go.Heatmap(
            x=names, y=names, z=z, zmin=-1, zmax=1, colorscale=["#c24133", "#f7f9ff", "#194fc0"],
            colorbar=dict(title="r", thickness=12), hoverongaps=False,
            hovertemplate="%{x} · %{y}<br>r = %{z}<extra></extra>",
        ))
        fig.update_layout(template="none", title="Корреляция Пирсона",
                          xaxis_title="Признак", yaxis_title="Признак",
                          xaxis_type="category", yaxis_type="category", yaxis_autorange="reversed")
        corr = fig.to_dict()
    return {"histograms": charts, "correlation": corr}
