import pytest

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.urls import reverse

from ml_core.regression import (
    gradient_descent,
    calculate_loss_surface,
)


@pytest.fixture
def student_client(client):
    user = get_user_model().objects.create_user(
        username="demo_student",
        password="TestPassword123!",
    )
    client.force_login(user)
    return client


def test_gradient_descent_reduces_loss():
    result = gradient_descent(0.03, 500)

    assert result["mse"] < result["loss_history"][0]
    assert result["diverged"] is False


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


def test_loss_surface_dimensions():
    result = calculate_loss_surface()

    assert len(result["w_values"]) == 80
    assert len(result["b_values"]) == 80
    assert len(result["losses"]) == 80
    assert all(
        len(row) == 80 for row in result["losses"]
    )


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
        reverse("demos:gradient_descent_calculate")
    )

    assert response.status_code == 302
    assert "/accounts/login/" in response.url


@pytest.mark.django_db
def test_student_can_open_gradient_demo(student_client):
    response = student_client.get(
        reverse("demos:gradient_descent")
    )

    assert response.status_code == 200


@pytest.mark.django_db
def test_gradient_calculation_api(student_client):
    response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        {
            "learning_rate": 0.03,
            "iterations": 100,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "mse" in data
    assert "predictions" in data
    assert "loss_surface" in data
    assert data["diverged"] is False


@pytest.mark.django_db
@pytest.mark.parametrize(
    "learning_rate, iterations",
    [
        ("-1", "100"),
        ("0", "100"),
        ("2", "100"),
        ("nan", "100"),
        ("inf", "100"),
        ("abc", "100"),
        ("0.03", "0"),
        ("0.03", "1001"),
        ("0.03", "abc"),
    ],
)
def test_invalid_gradient_parameters(
    student_client,
    learning_rate,
    iterations,
):
    response = student_client.get(
        reverse("demos:gradient_descent_calculate"),
        {
            "learning_rate": learning_rate,
            "iterations": iterations,
        },
    )

    assert response.status_code == 400


@pytest.mark.django_db
def test_loss_surface_cache(student_client):
    cache_key = "gradient_descent_loss_surface_v1"
    cache.delete(cache_key)

    try:
        response = student_client.get(
            reverse("demos:gradient_descent_calculate"),
            {
                "learning_rate": 0.03,
                "iterations": 100,
            },
        )

        assert response.status_code == 200
        assert cache.get(cache_key) is not None
        assert cache.get(cache_key) == (
            response.json()["loss_surface"]
        )
    finally:
        cache.delete(cache_key)