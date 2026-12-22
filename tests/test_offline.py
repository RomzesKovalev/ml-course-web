"""Проверки загрузки фронтенда без внешнего CDN."""
import re
from html import unescape
from pathlib import Path

import pytest
from django.contrib.staticfiles import finders
from django.urls import reverse


@pytest.mark.django_db
def test_frontend_is_local(client, django_user_model):
    client.force_login(django_user_model.objects.create_user(username="offline"))
    for name in ("home", "demos:gradient_descent", "demos:classification",
                 "demos:knn", "demos:kmeans", "sandbox"):
        response = client.get(reverse(name), {"mode": "map"} if name == "demos:kmeans" else {})
        assert response.status_code == 200
        html = unescape(response.content.decode())
        paths = re.findall(r'<(?:script|link|img)\b[^>]*?\s(?:src|href)="([^"]+)"', html)
        assert any("plotly.min.js" in p for p in paths)
        if name == "demos:kmeans":
            assert any("leaflet.js" in p for p in paths)
        for path in paths:
            if path.startswith("data:"):
                continue
            assert path.startswith("/static/"), path
            assert finders.find(path.split("?")[0][8:]), path


@pytest.mark.parametrize("file", ["katex/katex.min.css", "leaflet/leaflet.css",
                                   "bootstrap/bootstrap.min.css"])
def test_css_resources(file):
    css = Path(finders.find("vendor/" + file))
    for url in re.findall(r"url\(([^)]+)\)", css.read_text(encoding="utf-8")):
        path = url.strip("'\" ")
        if not path.startswith(("data:", "#")):
            assert (css.parent / path.split("?")[0]).is_file(), path
