
import pandas as pd
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client
from django.urls import reverse
from sklearn.model_selection import train_test_split

from apps.sandbox.models import SandboxDataset, SandboxRun
from ml_core.csv_loader import MAX_BYTES, CSVValidationError, validate_csv
from ml_core.eda import summary
from ml_core.training import TrainingError, suggest_task, train
from scripts.sandbox_samples import export_samples


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    path = tmp_path_factory.mktemp("examples")
    export_samples(path)
    return path


@pytest.fixture
def student(db, client, django_user_model, settings, tmp_path):
    settings.MEDIA_ROOT = tmp_path / "uploads"
    user = django_user_model.objects.create_user(username="owner")
    client.force_login(user)
    return client


def upload(client, path):
    with path.open("rb") as file:
        return client.post(reverse("sandbox"), {"file": file})


def params(model="LogisticRegression", task="classification", **overrides):
    data = dict(model_name=model, task_type=task, target_column="target", test_size=0.2)
    return {**data, **overrides}


@pytest.mark.parametrize("enc", ["utf-8", "utf-8-sig", "cp1251"])
@pytest.mark.parametrize("sep", [",", ";"])
def test_encoding_and_quoted_field(enc, sep):
    raw = f'Город{sep}Дом\n"Омск, ул. Мира; центр"{sep}4\n'.encode(enc)
    result = validate_csv("sample.CSV", raw)
    assert result["delimiter"] == sep
    assert result["dataframe"]["Город"][0] == "Омск, ул. Мира; центр"


@pytest.mark.parametrize("name,raw,error", [
    ("x.txt", b"a,b\n1,2", ".csv"),
    ("x.csv", b"a|b\n1|2", "разделитель"),
    ("x.csv", b"a,b\n1,2,3", "полей"),
    ("x.csv", b"a,b\n1", "полей"),
    ("x.csv", b"a,a\n1,2", "название"),
    ("x.csv", b"a,\n1,2", "название"),
    ("x.csv", b"a,b\n", "нет данных"),
    ("x.csv", b'a,b\n"1,2', "кавычки"),
    ("x.csv", b"a,b\n" + b"1,2\n"*50_001, "50 000"),
    ("x.csv", (",".join(map(str, range(51)))+"\n").encode(), "50 столбцов"),
])
def test_bad_structure(name, raw, error):
    with pytest.raises(CSVValidationError, match=error):
        validate_csv(name, raw)


def test_allowed_limits():
    header = ",".join(map(str, range(50))) + "\n"
    content = (header + ("1,"*49 + "1\n") * 50_000).encode()
    assert validate_csv("limit.csv", content)["dataframe"].shape == (50_000, 50)
    line = b"x," + b"a"*125 + b"\n"
    raw = b"a,b\n" + line * (MAX_BYTES // len(line) - 1)
    raw = raw[:-1] + b"b"*(MAX_BYTES-len(raw)) + b"\n"
    assert validate_csv("full.csv", raw)["file_size"] == MAX_BYTES


@pytest.mark.parametrize("name,error", [
    ("empty", "Файл пуст"), ("too_big", "Файл больше 5 МБ"), ("not_csv", "двоичные данные")
])
def test_rejected_upload(student, settings, files, name, error):
    response = upload(student, files / f"{name}.csv")
    assert error in response.content.decode()
    assert not SandboxDataset.objects.exists()
    assert not list(settings.MEDIA_ROOT.rglob("*.csv"))


def test_constant_target(student, files):
    url = upload(student, files / "constant.csv").url
    response = student.post(url, params())
    assert "минимум два разных" in response.content.decode()
    assert not SandboxRun.objects.exists()


def test_private_storage_and_history(student, django_user_model, files):
    path = files / "iris.csv"
    url = upload(student, path).url
    dataset = SandboxDataset.objects.get()
    assert dataset.owner.username == "owner"
    assert dataset.file.name.startswith("sandbox/datasets/")
    assert "iris" not in dataset.file.name
    assert dataset.row_count == 150 and dataset.column_count == 5
    assert len(student.get(url).context["rows"]) == 10
    download = reverse("sandbox_download", args=[dataset.pk])
    response = student.get(download)
    assert response["Content-Disposition"].startswith("attachment")
    assert b"".join(response.streaming_content) == path.read_bytes()
    run_url = student.post(url, params()).url
    assert "iris.csv" in student.get(reverse("sandbox")).content.decode()
    assert student.get(run_url).status_code == 200
    assert student.get(dataset.file.url).status_code == 404
    other = Client()
    for endpoint in [url, download, run_url]:
        assert other.get(endpoint).url.startswith(reverse("accounts:login"))
    other.force_login(django_user_model.objects.create_user(username="other"))
    for endpoint in [url, download, run_url, dataset.file.url]:
        assert other.get(endpoint).status_code == 404
    assert other.post(url, params()).status_code == 404
    assert "iris.csv" not in other.get(reverse("sandbox")).content.decode()
    assert SandboxRun.objects.count() == 1


def test_csrf_required(student, files):
    client = Client(enforce_csrf_checks=True)
    client.cookies = student.cookies
    assert upload(client, files / "iris.csv").status_code == 403
    url = upload(student, files / "iris.csv").url
    assert client.post(url, params()).status_code == 403


def test_eda_and_missing(student, files):
    url = upload(student, files / "cities.csv").url
    ctx = student.get(url).context
    assert ctx["types"][2][2] == 5
    assert len(ctx["statistics"]) == 3
    assert ctx["statistics"][0][1][1] == pytest.approx(39.5)
    assert dict(ctx["frequencies"][0][2]) == {"Омск": 15, "Тула": 15}
    assert ctx["charts"]["correlation"]["data"][0]["z"][0][2] == 1
    assert sum(ctx["charts"]["histograms"]["Комнаты"]["data"][0]["y"]) == 25
    student.post(url, params("LinearRegression", "regression", target_column="Цена"))
    run = SandboxRun.objects.get()
    assert run.feature_columns == ["Площадь", "Комнаты"]


@pytest.mark.parametrize("change", [
    {"test_size": 0.09}, {"test_size": 0.51}, {"test_size": "a"},
    {"model_name": "LinearRegression"}, {"target_column": "absent"},
    {"task_type": "bad"}, {"model_name": "absent"},
])
def test_form_validation(student, files, change):
    url = upload(student, files / "iris.csv").url
    response = student.post(url, params(**change))
    assert response.context["form"].errors and not SandboxRun.objects.exists()


@pytest.mark.parametrize("name,model,expected", [
    ("iris", "LogisticRegression", .93333333),
    ("iris", "DecisionTreeClassifier", .93333333),
    ("iris", "KNeighborsClassifier", .93333333),
    ("breast_cancer", "LogisticRegression", .98245614),
    ("diabetes", "LinearRegression", 42.79409),
    ("diabetes", "KNeighborsRegressor", 42.77753),
    ("diabetes", "DecisionTreeRegressor", 53.92135),
])
def test_workflow(student, files, name, model, expected):
    path = files / f"{name}.csv"
    df = pd.read_csv(path)
    task = suggest_task(df.target)
    url = upload(student, path).url
    response = student.post(url, params(model, task), follow=True)
    assert response.status_code == 200
    run = SandboxRun.objects.get()
    assert "target" not in run.feature_columns
    assert run.test_size == .2 and run.random_state == 42
    assert run.results["train"] + run.results["test"] == len(df)
    assert run.metrics.keys() == run.baseline_metrics.keys()
    if name == "diabetes":
        assert run.metrics["MAE"] == pytest.approx(expected, abs=.0001)
        assert run.metrics["MSE"] == pytest.approx(run.metrics["RMSE"] ** 2)
        assert run.baseline_metrics["MAE"] == pytest.approx(64.00646, abs=.0001)
        assert run.metrics["R²"] > run.baseline_metrics["R²"]
    else:
        assert run.metrics["Accuracy"] == pytest.approx(expected)
        assert sum(map(sum, run.results["matrix"])) == run.results["test"]
        if name == "iris":
            assert run.baseline_metrics["F1"] == pytest.approx(1/6)
            assert run.results["test"] == 30
        else:
            assert run.metrics["F1"] == pytest.approx(.98611111)
    assert "Базовая модель" in response.content.decode()


def test_categorical_target_and_no_leakage():
    df = pd.DataFrame({"n": range(40), "class": ["a", "b"] * 20, "city": ["X"]*40})
    df.loc[1,"class"] = None
    train_id, test_id = train_test_split(df.dropna().index, test_size=.3, random_state=42,
                                         stratify=df.dropna()["class"])
    df["only_test"] = float("nan")
    df.loc[test_id, "only_test"] = 20
    output = train(df, "class", "classification", "LogisticRegression", .3)
    assert output["feature_columns"] == ["n"]
    assert output["results"]["excluded"] == 1
    assert output["results"]["labels"] == ["a", "b"]


@pytest.mark.parametrize("task,model", [
    ("classification", "LogisticRegression"), ("regression", "LinearRegression")
])
def test_test_split_ends(files, task, model):
    for size in [.1, .5]:
        df = pd.read_csv(files / "iris.csv")
        assert train(df, "target", task, model, size)["results"]["test"] == int(size*150)


def test_escaped_preview(student):
    f = SimpleUploadedFile("x.csv", b'a,b\n1,<script>alert(42)</script>\n')
    url = student.post(reverse("sandbox"), {"file": f}).url
    assert "<script>alert(42)" not in student.get(url).content.decode()


def test_rare_class_and_invalid_target():
    df = pd.DataFrame({"x": range(20), "y": ["yes"]*19 + ["no"]})
    with pytest.raises(TrainingError, match="стратификации"):
        train(df, "y", "classification", "LogisticRegression", .2)
    with pytest.raises(TrainingError, match="числовые"):
        train(df, "y", "regression", "LinearRegression", .2)


def test_full_frequencies_and_access(student, django_user_model):
    raw = "code,x\n" + "".join(f"name{i},{i}\n" for i in range(60))
    upload_file = SimpleUploadedFile("categories.csv", raw.encode())
    url = student.post(reverse("sandbox"), {"file": upload_file}).url
    path = reverse("sandbox_frequencies", args=[SandboxDataset.objects.get().pk, 0])
    assert path in student.get(url).content.decode()
    assert len(student.get(path + "?page=2").context["page"]) == 10
    student.force_login(django_user_model.objects.create_user(username="visitor"))
    assert student.get(path).status_code == 404


def test_history_and_limits(student, files):
    url = upload(student, files / "iris.csv").url
    for part in [.1, .5]:
        run_url = student.post(url, params(test_size=part)).url
        assert student.get(run_url).context["run"].test_size == part
    assert len(student.get(reverse("sandbox")).context["runs"]) == 2
