import numpy as np
import pytest
from django.urls import reverse
from django.core.files.uploadedfile import SimpleUploadedFile
from apps.sandbox.models import SandboxDataset
from apps.demos.labs import NeighborsForm, ClusterForm
from ml_core.neighbors import boundary
from ml_core.clustering import points, steps, elbow


@pytest.mark.parametrize("data", ["moons", "blobs"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 30])
def test_boundary(data, weights, k):
    _, grid, _, train, test = boundary(data, .32, k, weights)
    assert grid.shape == (144, 144)
    assert 0 < test <= 1
    if k == 1:
        assert train == 1 and test < train


@pytest.mark.parametrize("mode", ["plane", "map"])
@pytest.mark.parametrize("k", [2, 4, 10])
@pytest.mark.parametrize("init", ["random", "k-means++"])
def test_lloyd(mode, k, init):
    x = points(mode)
    assert x.shape[1] == 2 and len(x) <= 2000
    frames = steps(x, k, init)
    assert all(a[2] >= b[2] - 1e-8 for a, b in zip(frames, frames[1:]))
    centers, labels, inertia, _ = frames[-1]
    assert np.array_equal(labels, frames[-2][1])
    assert np.isclose(inertia, ((x - centers[labels])**2).sum())
    assert np.isclose(elbow(x, init)[k-1], inertia)


@pytest.mark.parametrize("bad", [0, 31, "x"])
def test_parameters(bad):
    assert not NeighborsForm(dict(k=bad, dataset="moons", weights="uniform", noise=.2)).is_valid()
    assert not ClusterForm(dict(k=bad, mode="map", init="random")).is_valid()


@pytest.mark.django_db
@pytest.mark.parametrize("name", ["knn", "kmeans"])
def test_pages(client, django_user_model, name):
    url = reverse("demos:" + name)
    assert client.get(url).status_code == 302
    client.force_login(django_user_model.objects.create_user(username="demo"))
    assert b"lab-form" in client.get(url).content
    fragment = client.get(url, {"k": 3}, HTTP_HX_REQUEST="true")
    assert b"lab-graphs" in fragment.content and b"<html" not in fragment.content
    assert b"alert-danger" in client.get(url, {"k": 44}).content
    if name == "kmeans":
        response = client.get(url, {"mode": "map", "step": 300})
        assert response.context["finished"] and b"leaflet" in response.content


@pytest.mark.django_db
def test_internal_download(client, django_user_model, settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path
    settings.NGINX_MEDIA = True
    client.force_login(django_user_model.objects.create_user(username="author"))
    client.post(reverse("sandbox"), {"file": SimpleUploadedFile("ok.csv", b"a,b\n1,2\n")})
    data = SandboxDataset.objects.get()
    url = reverse("sandbox_download", args=[data.pk])
    assert client.get(url)["X-Accel-Redirect"] == data.file.url
    client.force_login(django_user_model.objects.create_user(username="second"))
    assert client.get(url).status_code == 404
