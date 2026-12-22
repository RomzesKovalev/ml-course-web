import json
from pathlib import Path
import folium
import plotly.graph_objects as go
from django import forms
from django.contrib.auth.decorators import login_required
from django.core.cache import cache
from django.shortcuts import render
from django.templatetags.static import static
from django.views.decorators.http import require_GET

from ml_core.clustering import elbow, points, steps
from ml_core.neighbors import boundary

COLORS = ["#194fc0", "#ce4a19", "#00836c", "#803bbe", "#bc2469",
          "#666123", "#1a758c", "#64534f", "#4148aa", "#9d5a12"]


def slider(label, lo, hi, value, step=1):
    field = forms.IntegerField if step == 1 else forms.FloatField
    return field(label=label, min_value=lo, max_value=hi, initial=value, step_size=step,
                 widget=forms.NumberInput(attrs={"type": "range", "class": "form-range"}))


def choice(label, options):
    return forms.ChoiceField(label=label, initial=options[0][0], choices=options,
                             widget=forms.Select(attrs={"class": "form-select"}))


class NeighborsForm(forms.Form):
    dataset = choice("Выборка", [("moons", "Две луны"), ("blobs", "Два облака")])
    noise = slider("Уровень шума", 0, 0.6, 0.32, 0.01)
    k = slider("Число соседей", 1, 30, 1)
    weights = choice("Вес соседей", [("uniform", "Равный"), ("distance", "По расстоянию")])


class ClusterForm(forms.Form):
    mode = choice("Данные", [("plane", "Плоскость"), ("map", "Карта")])
    k = slider("Число кластеров", 2, 10, 4)
    init = choice("Начальные центры", [("random", "Случайные"), ("k-means++", "k-means++")])
    step = forms.IntegerField(min_value=0, max_value=300, required=False, widget=forms.HiddenInput)


def layout(fig, xlabel, ylabel):
    fig.update_layout(template="none", xaxis_title=xlabel, yaxis_title=ylabel,
                      margin=dict(l=52, r=16, b=55, t=16), font=dict(color="#172940"),
                      legend=dict(orientation="h", y=-0.16), plot_bgcolor="#f5f8fe")
    return fig.to_dict()


def neighbors(dataset, noise, k, weights):
    axes, regions, sets, train, test = boundary(dataset, noise, k, weights)
    fig = go.Figure(go.Heatmap(x=axes[0].tolist(), y=axes[1].tolist(), z=regions.tolist(),
                    colorscale=["#d9e7ff", "#ffe4d5"], showscale=False, hoverinfo="skip"))
    for (x, y), name, symbol in zip(sets, ["Обучение", "Тест"], ["circle", "diamond"]):
        for i in range(2):
            subset = x[y == i]
            fig.add_scatter(x=subset[:, 0].tolist(), y=subset[:, 1].tolist(),
                            name=f"{name} · {i}", mode="markers",
                            marker=dict(color=COLORS[i], symbol=symbol, size=9,
                                        line=dict(width=1, color="white" if symbol == "circle" else "#142239")))
    return dict(graphs=[layout(fig, "Признак 1", "Признак 2")],
                training=train * 100, test=test * 100, gap=(train-test)*100, k=k)


def map_html(x, labels, old, centers):
    m = folium.Map(location=[37, -119], zoom_start=5, control_scale=True, prefer_canvas=True, tiles=None)
    m.default_js = [("leaflet", static("vendor/leaflet/leaflet.js"))]
    m.default_css = [("leaflet_css", static("vendor/leaflet/leaflet.css"))]
    outline = json.loads(Path(__file__).with_name("california.json").read_text())
    folium.GeoJson(outline, style_function=lambda _: {
        "weight": 1.5, "color": "#7793a9", "fillColor": "#fbfcff", "fillOpacity": .92
    }).add_to(m)
    for name, pos in [("Сан-Франциско", [37.77, -122.42]), ("Лос-Анджелес", [34.05, -118.24]),
                      ("Сакраменто", [38.58, -121.49]), ("Сан-Диего", [32.72, -117.16])]:
        folium.Marker(pos, icon=folium.DivIcon(html=f'<b style="background:white;white-space:nowrap">{name}</b>',
                                              icon_anchor=(-9, 0))).add_to(m)
    m.fit_bounds([x.min(axis=0)[::-1].tolist(), x.max(axis=0)[::-1].tolist()])
    for p, label in zip(x, labels):
        folium.CircleMarker(p[::-1].tolist(), radius=4, color=COLORS[label], weight=1,
                            fill=True, fill_opacity=.85, tooltip=f"Группа {label+1}").add_to(m)
    for i, (a, b) in enumerate(zip(old, centers)):
        folium.PolyLine([a[::-1].tolist(), b[::-1].tolist()], color="#142239", weight=3).add_to(m)
        folium.CircleMarker(b[::-1].tolist(), radius=10, color="black", fill=True,
                            fill_color=COLORS[i], fill_opacity=1, tooltip=f"Центр {i+1}").add_to(m)
    return m.get_root().render()


def clusters(mode, k, init, step):
    x = points(mode)
    frames = steps(x, k, init)
    last = len(frames)-1
    index = min(step or 0, last)
    centers, labels, inertia, shift = frames[index]
    old = frames[max(0, index-1)][0]
    fig = go.Figure()
    for i, center in enumerate(centers):
        subset = x[labels == i]
        fig.add_scatter(x=subset[:, 0].tolist(), y=subset[:, 1].tolist(), mode="markers",
                        name=f"Группа {i+1}", marker=dict(color=COLORS[i], size=7, opacity=.8))
        fig.add_scatter(x=[old[i, 0], center[0]], y=[old[i, 1], center[1]],
                        mode="lines+markers", showlegend=False, line=dict(color="#172940", width=3),
                        marker=dict(symbol=["circle-open", "x"], size=[12, 16], color="#172940"))
    for axis, col in zip(("x", "y"), x.T):
        fig.update_layout(**{axis+"axis": dict(range=[col.min()-.35, col.max()+.35])})
    values = cache.get_or_set(f"elbow:{mode}:{init}", lambda: elbow(x, init), 3600)
    curve = go.Figure(go.Scatter(x=list(range(1, 11)), y=values, mode="lines+markers",
                                line=dict(color=COLORS[0]), showlegend=False))
    curve.add_scatter(x=[k], y=[values[k-1]], mode="markers", marker=dict(color=COLORS[1], size=14),
                      showlegend=False)
    axes = ("Долгота", "Широта") if mode == "map" else ("Признак 1", "Признак 2")
    return dict(graphs=[layout(fig, *axes), layout(curve, "Число кластеров", "Инерция")],
                map=map_html(x, labels, old, centers) if mode == "map" else "",
                step=index, finished=index == last, inertia=inertia, shift=shift)


@login_required
@require_GET
def lab(request, kind):
    cluster = kind == "kmeans"
    cls = ClusterForm if cluster else NeighborsForm
    data = {n: f.initial for n, f in cls.base_fields.items()}
    data.update(request.GET.dict())
    form = cls(data)
    ctx = dict(cluster=cluster, form=form, title="k-means по шагам" if cluster else "kNN и границы решений")
    if form.is_valid():
        values = form.cleaned_data
        if not cluster:
            values["noise"] = round(values["noise"], 2)
        key = kind + ":" + ":".join(str(v) for v in values.values())
        calculate = clusters if cluster else neighbors
        ctx.update(cache.get_or_set(key, lambda: calculate(**values), 600))
    template = "demos/partials/lab_result.html" if request.headers.get("HX-Request") else "demos/lab.html"
    return render(request, template, ctx)
