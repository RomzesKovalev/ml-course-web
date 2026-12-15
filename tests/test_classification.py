import json
import re

from unittest.mock import patch

import numpy as np
import pytest

from django.core.cache import cache
from django.urls import reverse

from apps.accounts.models import User
from apps.demos.forms import ClassificationThresholdForm
from apps.demos.views import get_classification_model_data

from ml_core.classification import (
    train_classification_model,
    calculate_classification_metrics,
)


@pytest.fixture(scope="module")
def model_data():
    return train_classification_model()


@pytest.fixture
def student_client(client, db):
    user = User.objects.create_user(
        username="classification_student",
        password="TestPassword123!",
        role=User.Role.STUDENT,
    )

    client.force_login(user)

    return client


@pytest.fixture(autouse=True)
def clean_cache():
    cache.clear()

    yield

    cache.clear()


# Проверка математического модуля


def test_dataset_size(model_data):
    assert model_data["total_samples"] == 569
    assert model_data["feature_count"] == 30


def test_train_test_split(model_data):
    assert model_data["train_size"] == 455
    assert model_data["test_size"] == 114


def test_probability_count(model_data):
    assert len(model_data["probabilities"]) == 114
    assert len(model_data["y_test"]) == 114


def test_probability_range(model_data):
    probabilities = np.asarray(
        model_data["probabilities"]
    )

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_model_reproducibility(model_data):
    second_model = train_classification_model()

    np.testing.assert_allclose(
        model_data["probabilities"],
        second_model["probabilities"],
    )


def test_roc_auc_quality(model_data):
    assert 0.9 <= model_data["auc"] <= 1


@pytest.mark.parametrize(
    "threshold",
    [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1],
)
def test_metrics_range(model_data, threshold):
    result = calculate_classification_metrics(
        model_data,
        threshold,
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
    ]:
        assert 0 <= result[metric] <= 1


@pytest.mark.parametrize(
    "threshold",
    [0, 0.1, 0.5, 0.9, 1],
)
def test_confusion_matrix_size(
    model_data,
    threshold,
):
    result = calculate_classification_metrics(
        model_data,
        threshold,
    )

    matrix = np.asarray(
        result["confusion_matrix"]
    )

    assert matrix.shape == (2, 2)
    assert matrix.sum() == 114


def test_zero_threshold(model_data):
    result = calculate_classification_metrics(
        model_data,
        0,
    )

    assert result["tn"] == 0
    assert result["fn"] == 0
    assert result["recall"] == 1
    assert all(
        prediction == 1
        for prediction in result["predictions"]
    )


def test_one_threshold(model_data):
    result = calculate_classification_metrics(
        model_data,
        1,
    )

    expected = (
        np.asarray(model_data["probabilities"]) >= 1
    ).astype(int)

    np.testing.assert_array_equal(
        result["predictions"],
        expected,
    )


def test_recall_decreases_with_threshold(model_data):
    thresholds = np.linspace(0, 1, 101)

    recalls = [
        calculate_classification_metrics(
            model_data,
            threshold,
        )["recall"]
        for threshold in thresholds
    ]

    assert all(
        first >= second
        for first, second in zip(
            recalls,
            recalls[1:],
        )
    )


def test_auc_does_not_change(model_data):
    low = calculate_classification_metrics(
        model_data,
        0.1,
    )

    high = calculate_classification_metrics(
        model_data,
        0.9,
    )

    assert low["auc"] == high["auc"]


def test_threshold_curve_size(model_data):
    assert len(model_data["thresholds"]) == 101
    assert len(model_data["precision_values"]) == 101
    assert len(model_data["recall_values"]) == 101


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_math_threshold(
    model_data,
    threshold,
):
    with pytest.raises(ValueError):
        calculate_classification_metrics(
            model_data,
            threshold,
        )


# Проверка Django Forms


@pytest.mark.parametrize(
    "threshold",
    [0, 0.1, 0.5, 0.9, 1],
)
def test_valid_form(threshold):
    form = ClassificationThresholdForm(
        {"threshold": threshold}
    )

    assert form.is_valid()


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, "abc", "", "nan", "inf"],
)
def test_invalid_form(threshold):
    form = ClassificationThresholdForm(
        {"threshold": threshold}
    )

    assert not form.is_valid()
    assert "threshold" in form.errors


def test_missing_threshold():
    form = ClassificationThresholdForm({})

    assert not form.is_valid()


# Проверка доступа


def test_guest_demo_redirect(client):
    response = client.get(
        reverse("demos:classification")
    )

    assert response.status_code == 302
    assert reverse("accounts:login") in response.url


def test_guest_calculate_redirect(client):
    response = client.get(
        reverse("demos:classification_calculate"),
        {"threshold": 0.5},
    )

    assert response.status_code == 302
    assert reverse("accounts:login") in response.url


def test_student_demo_access(student_client):
    response = student_client.get(
        reverse("demos:classification")
    )

    assert response.status_code == 200
    assert "threshold-slider" in response.content.decode()


# Проверка HTML и графиков


def test_calculation_response(student_client):
    response = student_client.get(
        reverse("demos:classification_calculate"),
        {"threshold": 0.5},
    )

    assert response.status_code == 200
    assert "text/html" in response["Content-Type"]

    html = response.content.decode()

    assert "confusion-matrix-chart" in html
    assert "roc-chart" in html
    assert "threshold-chart" in html
    assert "classification-figures-data" in html


def test_figures_json(student_client):
    response = student_client.get(
        reverse("demos:classification_calculate"),
        {"threshold": 0.5},
    )

    html = response.content.decode()

    match = re.search(
        r'<script[^>]*id="classification-figures-data"'
        r'[^>]*>(.*?)</script>',
        html,
        re.DOTALL,
    )

    assert match is not None

    figures = json.loads(match.group(1))

    assert set(figures.keys()) == {
        "confusion_matrix",
        "roc",
        "threshold",
    }

    assert len(
        figures["confusion_matrix"]["data"]
    ) == 1

    assert len(figures["roc"]["data"]) == 3

    assert len(
        figures["threshold"]["data"]
    ) == 4


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, "abc", "", "nan", "inf"],
)
def test_invalid_http_threshold(
    student_client,
    threshold,
):
    response = student_client.get(
        reverse("demos:classification_calculate"),
        {"threshold": threshold},
    )

    assert response.status_code == 400
    assert "threshold" in response.context["form"].errors


# Проверка кеширования


def test_model_is_cached():
    get_classification_model_data()

    assert cache.get(
        "classification_model_v1"
    ) is not None


def test_model_is_not_trained_again():
    get_classification_model_data()

    with patch(
        "apps.demos.views.train_classification_model"
    ) as mocked_train:
        get_classification_model_data()

        mocked_train.assert_not_called()


def test_threshold_result_is_cached(student_client):
    student_client.get(
        reverse("demos:classification_calculate"),
        {"threshold": 0.5},
    )

    assert cache.get(
        "classification_render_v2:0.50"
    ) is not None


def test_cached_result_skips_calculation(student_client):
    url = reverse(
        "demos:classification_calculate"
    )

    student_client.get(
        url,
        {"threshold": 0.5},
    )

    with patch(
        "apps.demos.views.calculate_classification_metrics"
    ) as mocked_calculate:
        response = student_client.get(
            url,
            {"threshold": 0.5},
        )

        assert response.status_code == 200

        mocked_calculate.assert_not_called()


def test_different_thresholds_use_same_model(
    student_client,
):
    url = reverse(
        "demos:classification_calculate"
    )

    student_client.get(
        url,
        {"threshold": 0.1},
    )

    with patch(
        "apps.demos.views.train_classification_model"
    ) as mocked_train:
        response = student_client.get(
            url,
            {"threshold": 0.9},
        )

        assert response.status_code == 200

        mocked_train.assert_not_called()

    assert cache.get(
        "classification_render_v2:0.10"
    ) is not None

    assert cache.get(
        "classification_render_v2:0.90"
    ) is not None

@pytest.mark.parametrize("threshold", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_metrics_match_sklearn(model_data, threshold):
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
    )

    from ml_core.classification import calculate_classification_metrics

    y_test = np.asarray(model_data["y_test"])
    probabilities = np.asarray(model_data["probabilities"])

    predictions = (probabilities >= threshold).astype(int)

    result = calculate_classification_metrics(
        model_data,
        threshold,
    )

    assert result["accuracy"] == pytest.approx(
        accuracy_score(y_test, predictions)
    )

    assert result["precision"] == pytest.approx(
        precision_score(y_test, predictions, zero_division=0)
    )

    assert result["recall"] == pytest.approx(
        recall_score(y_test, predictions, zero_division=0)
    )

    assert result["f1"] == pytest.approx(
        f1_score(y_test, predictions, zero_division=0)
    )