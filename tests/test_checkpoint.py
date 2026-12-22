"""Контрольные значения, проверка HTTP и загрузок на изолированной БД."""
from pathlib import Path
import re
import sys

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse
from sklearn import metrics
from sklearn.datasets import load_iris, load_diabetes
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apps.sandbox.models import SandboxDataset
from ml_core.training import train


def test_iris_reference():
    # 120 обучающих, 30 тестовых, seed 42. Контрольные числа для k=5.
    frame = load_iris(as_frame=True).frame
    result = train(frame, "target", "classification", "KNeighborsClassifier", 0.2)
    assert result["random_state"] == 42
    assert result["metrics"] == pytest.approx(
        {"Accuracy": 0.9333333333, "Precision": 0.9444444444,
         "Recall": 0.9333333333, "F1": 0.9326599327}, abs=1e-8)


@pytest.mark.parametrize("classification", [True, False])
def test_sandbox_against_sklearn(classification):
    data = (load_iris if classification else load_diabetes)(as_frame=True)
    model = LogisticRegression(max_iter=1000, random_state=42) if classification else LinearRegression()
    task = "classification" if classification else "regression"
    actual = train(data.frame, "target", task, type(model).__name__, 0.2)
    a, b, y, z = train_test_split(data.data, data.target, test_size=0.2, random_state=42,
                                  stratify=data.target if classification else None)
    pred = make_pipeline(StandardScaler(), model).fit(a, y).predict(b)
    if classification:
        expected = {"Accuracy": metrics.accuracy_score(z, pred),
                    "Precision": metrics.precision_score(z, pred, average="macro"),
                    "Recall": metrics.recall_score(z, pred, average="macro"),
                    "F1": metrics.f1_score(z, pred, average="macro")}
    else:
        expected = {"MAE": metrics.mean_absolute_error(z, pred),
                    "MSE": metrics.mean_squared_error(z, pred),
                    "RMSE": metrics.root_mean_squared_error(z, pred),
                    "R²": metrics.r2_score(z, pred)}
    assert actual["metrics"] == pytest.approx(expected, abs=1e-8)


@pytest.fixture
def student(db, client, django_user_model, settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path
    client.force_login(django_user_model.objects.create_user(username="check"))
    return client


@pytest.mark.parametrize("case,error", [
    ("binary", "двоичные"), ("size", "больше 5 МБ"),
    ("empty", "Файл пуст"), ("extension", "расширением .csv"),
])
def test_bad_files(student, case, error, tmp_path):
    name, raw = "test.csv", b"a,b\n1,2\n"
    if case == "binary":
        # Только чтение системного исполняемого файла как набора байтов.
        path = Path("/bin/true") if Path("/bin/true").exists() else Path(sys.executable)
        raw = path.read_bytes()[:5 * 1024**2]
        assert raw.startswith((b"MZ", b"\x7fELF", b"\xcf\xfa", b"\xca\xfe"))
    elif case == "size":
        raw = b"a,b\n" + b"1,2\n" * (5 * 1024**2 - 1)
        assert len(raw) == 20 * 1024**2
    elif case == "empty":
        raw = b""
    else:
        name = "test.txt"
    response = student.post(reverse("sandbox"), {"file": SimpleUploadedFile(name, raw)})
    assert response.status_code == 200 and error in str(response.context["form"].errors)
    assert not SandboxDataset.objects.exists() and not list(tmp_path.rglob("*.csv"))


def test_relative_upload(student, tmp_path):
    # Передаём имя прямо в multipart, чтобы тестовый клиент не обрезал путь заранее.
    raw = (b'--sample\r\nContent-Disposition: form-data; name="file"; filename="../demo.csv"\r\n'
           b'Content-Type: text/csv\r\n\r\na,b\n1,2\n\r\n--sample--\r\n')
    r = student.post(reverse("sandbox"), raw, content_type="multipart/form-data; boundary=sample")
    assert r.status_code == 302
    dataset = SandboxDataset.objects.get()
    assert dataset.original_name == "demo.csv"
    assert re.fullmatch(r"sandbox/datasets/[0-9a-f]{32}\.csv", dataset.file.name)
    assert Path(dataset.file.path).resolve().is_relative_to(tmp_path.resolve())


@pytest.mark.parametrize("value", ["100000", "text"])
def test_invalid_rate(student, value):
    data = dict(learning_rate=value, iterations=100, initial_w=0, initial_b=0)
    response = student.get(reverse("demos:gradient_descent_calculate"), data, HTTP_HX_REQUEST="true")
    assert response.status_code == 400
    assert "learning_rate" in response.context["form"].errors


@pytest.mark.parametrize("name,params", [
    ("gradient_descent_calculate", dict(learning_rate=.03, iterations=100, initial_w=0, initial_b=0)),
    ("classification_calculate", dict(threshold=.5)), ("knn", dict(k=3)), ("kmeans", dict(step=1)),
])
def test_partial(student, name, params):
    r = student.get(reverse("demos:" + name), params, HTTP_HX_REQUEST="true")
    assert r.status_code == 200
    assert r.content.strip() and b"<html" not in r.content.lower() and b"<!doctype" not in r.content.lower()
    assert any("/partials/" in (t.name or "") for t in r.templates)
