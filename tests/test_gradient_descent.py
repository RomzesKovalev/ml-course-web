import json
import re
from unittest.mock import patch

import numpy as np
import pytest

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.urls import reverse

from sklearn.linear_model import LinearRegression

from apps.demos.forms import GradientDescentForm

from ml_core.regression import (
    generate_regression_data,
    gradient_descent,
    calculate_loss_surface,
)


VALID_PARAMS = {
    "learning_rate": 0.03,
    "iterations": 100,
    "initial_w": 0,
    "initial_b": 0,
}


@pytest.fixture
def student_client(client):
    user = get_user_model().objects.create_user(
        username="demo_student",
        password="TestPassword123!",
    )
    client.force_login(user)
    return client


@pytest.fixture
def clean_cache():
    cache.clear()
    yield
    cache.clear()


# Mathematical tests


def test_regression_data_size():
    x, y = generate_regression_data()

    assert len(x) == 100
    assert len(y) == 100


def test_regression_data_reproducibility():
    x1, y1 = generate_regression_data()
    x2, y2 = generate_regression_data()

    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)


def test_gradient_descent_reduces_loss():
    result = gradient_descent(0.03, 500)

    assert result["mse"] < result["loss_history"][0]
    assert result["diverged"] is False


def test_gradient_descent_convergence():
    x, y = generate_regression_data()

    model = LinearRegression()
    model.fit(x.reshape(-1, 1), y)

    result = gradient_descent(
        learning_rate=0.03,
        iterations=500,
        initial_w=0,
        initial_b=0,
    )

    assert result["diverged"] is False

    assert abs(
        result["w"] - model.coef_[0]
    ) <= 0.01

    assert abs(
        result["b"] - model.intercept_
    ) <= 0.01


def test_gradient_descent_initial_parameters():
    result = gradient_descent(
        learning_rate=0.03,
        iterations=100,
        initial_w=3.0,
        initial_b=-1.0,
    )

    assert result["weight_history"][0] == 3.0
    assert result["bias_history"][0] == -1.0


def test_gradient_descent_divergence():
    result = gradient_descent(1.0, 100)

    assert result["diverged"] is True
    assert result["completed_iterations"] < 100


def test_gradient_descent_trajectory():
    result = gradient_descent(0.03, 100)

    assert len(result["weight_history"]) > 1

    assert len(result["weight_history"]) == len(
        result["bias_history"]
    )

    assert len(result["weight_history"]) == len(
        result["loss_history"]
    )

    assert len(result["loss_history"]) == (
        result["completed_iterations"] + 1
    )


def test_loss_surface_dimensions():
    result = calculate_loss_surface()

    assert len(result["w_values"]) == 80
    assert len(result["b_values"]) == 80
    assert len(result["losses"]) == 80

    assert all(
        len(row) == 80
        for row in result["losses"]
    )


# Form validation tests


def test_gradient_form_valid():
    form = GradientDescentForm(VALID_PARAMS)

    assert form.is_valid()


@pytest.mark.parametrize(
    "field, value",
    [
        ("learning_rate", -1),
        ("learning_rate", 0),
        ("learning_rate", 0.00001),
        ("learning_rate", 2),
        ("learning_rate", "nan"),
        ("learning_rate", "inf"),
        ("learning_rate", "abc"),
        ("iterations", 0),
        ("iterations", 9),
        ("iterations", 501),
        ("iterations", 1001),
        ("iterations", "abc"),
        ("initial_w", -2),
        ("initial_w", 5),
        ("initial_b", -3),
        ("initial_b", 5),
    ],
)
def test_gradient_form_invalid(field, value):
    params = VALID_PARAMS.copy()
    params[field] = value

    form = GradientDescentForm(params)

    assert not form.is_valid()
    assert field in form.errors


@pytest.mark.parametrize(
    "learning_rate, iterations, initial_w, initial_b",
    [
        (0.0001, 10, -1, -2),
        (1.0, 500, 4, 4),
    ],
)
def test_gradient_form_boundaries(
    learning_rate,
    iterations,
    initial_w,
    initial_b,
):
    form = GradientDescentForm(
        {
            "learning_rate": learning_rate,
            "iterations": iterations,
            "initial_w": initial_w,
            "initial_b": initial_b,
        }
    )

    assert form.is_valid()


# Access control tests


@pytest.mark.django_db
def test_guest_cannot_access_gradient_demo(client):
    response = client.get(
        reverse("demos:gradient_descent")
    )

    assert response.status_code == 302
    assert "/accounts/login/" in response.url


@pytest.mark.django_db
def test_guest_cannot_calculate_gradient(client):
    response = client.get(
        reverse("demos:gradient_descent_calculate"),
        VALID_PARAMS,
    )

    assert response.status_code == 302
    assert "/accounts/login/" in response.url


@pytest.mark.django_db
def test_student_can_open_gradient_demo(student_client):
    response = student_client.get(
        reverse("demos:gradient_descent")
    )

    assert response.status_code == 200


# HTML fragment tests


@pytest.mark.django_db
def test_gradient_calculation_html(student_client):
    response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        VALID_PARAMS,
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 200

    assert response["Content-Type"].startswith(
        "text/html"
    )

    html = response.content.decode("utf-8")

    assert 'id="regression-chart"' in html
    assert 'id="loss-chart"' in html
    assert 'id="trajectory-chart"' in html
    assert 'id="gradient-figures-data"' in html
    assert "LinearRegression" in html

    assert response.context["result"]["diverged"] is False


@pytest.mark.django_db
def test_gradient_plotly_figures(student_client):
    response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        VALID_PARAMS,
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 200

    html = response.content.decode("utf-8")

    match = re.search(
        r'<script[^>]*id="gradient-figures-data"[^>]*>'
        r'(.*?)</script>',
        html,
        re.DOTALL,
    )

    assert match is not None

    figures = json.loads(match.group(1))

    assert set(figures.keys()) == {
        "regression",
        "loss",
        "trajectory",
    }

    assert len(figures["regression"]["data"]) == 2
    assert len(figures["loss"]["data"]) == 1
    assert len(figures["trajectory"]["data"]) == 5

    for figure in figures.values():
        assert "data" in figure
        assert "layout" in figure


@pytest.mark.django_db
def test_gradient_divergence_warning(student_client):
    params = VALID_PARAMS.copy()
    params["learning_rate"] = 1.0

    response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        params,
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 200

    html = response.content.decode("utf-8")

    assert "Обнаружена расходимость алгоритма" in html


@pytest.mark.django_db
@pytest.mark.parametrize(
    "field, value",
    [
        ("learning_rate", -1),
        ("learning_rate", 0),
        ("learning_rate", 2),
        ("learning_rate", "nan"),
        ("learning_rate", "inf"),
        ("learning_rate", "abc"),
        ("iterations", 0),
        ("iterations", 501),
        ("iterations", "abc"),
        ("initial_w", 5),
        ("initial_b", -3),
    ],
)
def test_invalid_gradient_parameters(
    student_client,
    field,
    value,
):
    params = VALID_PARAMS.copy()
    params[field] = value

    response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        params,
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 400
    assert field in response.context["form"].errors


# Cache tests


@pytest.mark.django_db
def test_loss_surface_cache(student_client, clean_cache):
    cache_key = "gradient_descent_loss_surface_v2"

    assert cache.get(cache_key) is None

    response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        VALID_PARAMS,
    )

    assert response.status_code == 200

    cached_surface = cache.get(cache_key)

    assert cached_surface is not None

    assert cached_surface == response.context["surface"]


@pytest.mark.django_db
def test_gradient_result_cache(student_client, clean_cache):
    cache_key = (
        "gradient_descent_render_v3:"
        "0.03000000:100:0.0000:0.0000"
    )

    assert cache.get(cache_key) is None

    first_response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        VALID_PARAMS,
    )

    assert first_response.status_code == 200
    assert cache.get(cache_key) is not None

    with patch(
        "apps.demos.views.gradient_descent"
    ) as mocked_gradient:

        second_response = student_client.get(
            reverse("demos:gradient_descent_calculate"),
            VALID_PARAMS,
        )

        assert second_response.status_code == 200

        mocked_gradient.assert_not_called()

    assert first_response.content == second_response.content


@pytest.mark.django_db
def test_gradient_cache_different_parameters(
    student_client,
    clean_cache,
):
    first_response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        VALID_PARAMS,
    )

    params = VALID_PARAMS.copy()
    params["initial_w"] = 3.0

    second_response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        params,
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 200

    first_key = (
        "gradient_descent_render_v3:"
        "0.03000000:100:0.0000:0.0000"
    )

    second_key = (
        "gradient_descent_render_v3:"
        "0.03000000:100:3.0000:0.0000"
    )

    assert cache.get(first_key) is not None
    assert cache.get(second_key) is not None

    assert first_response.content != second_response.content