import os
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1]),
)

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "config.settings",
)

import django

django.setup()

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import Client, override_settings
from django.urls import reverse


PARAMS = {
    "learning_rate": 0.03,
    "iterations": 500,
    "initial_w": 0,
    "initial_b": 0,
}

REPEATS = 10


def measure_request(client, url):
    start = perf_counter()

    response = client.get(
        url,
        PARAMS,
        HTTP_HX_REQUEST="true",
    )

    elapsed = (perf_counter() - start) * 1000

    if response.status_code != 200:
        raise RuntimeError(
            f"HTTP status: {response.status_code}"
        )

    return elapsed


def main():
    user = get_user_model().objects.filter(
        is_active=True
    ).first()

    if user is None:
        raise RuntimeError("No active users found")

    client = Client()
    client.force_login(user)

    url = reverse(
        "demos:gradient_descent_calculate"
    )

    cold_times = []
    warm_times = []

    with override_settings(
        ALLOWED_HOSTS=["testserver"]
    ):
        for _ in range(REPEATS):
            cache.clear()

            cold_times.append(
                measure_request(client, url)
            )

            warm_times.append(
                measure_request(client, url)
            )

    cold_mean = mean(cold_times)
    warm_mean = mean(warm_times)

    print("\nGRADIENT DESCENT BENCHMARK")
    print("-" * 45)

    print(f"Requests per mode: {REPEATS}")
    print(f"Learning rate: {PARAMS['learning_rate']}")
    print(f"Iterations: {PARAMS['iterations']}")

    print("\nCold cache:")
    print(f"Average: {cold_mean:.2f} ms")
    print(f"Minimum: {min(cold_times):.2f} ms")
    print(f"Maximum: {max(cold_times):.2f} ms")

    print("\nWarm cache:")
    print(f"Average: {warm_mean:.2f} ms")
    print(f"Minimum: {min(warm_times):.2f} ms")
    print(f"Maximum: {max(warm_times):.2f} ms")

    print("\nResults:")
    print(
        f"Speedup: {cold_mean / warm_mean:.2f}x"
    )

    print(
        f"Time reduction: "
        f"{(1 - warm_mean / cold_mean) * 100:.2f}%"
    )

    print(
        "Cold cache under 1 second:",
        max(cold_times) <= 1000,
    )

    print(
        "Warm cache under 1 second:",
        max(warm_times) <= 1000,
    )

    cache.clear()


if __name__ == "__main__":
    main()