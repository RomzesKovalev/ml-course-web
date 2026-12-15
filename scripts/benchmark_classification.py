import os
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "config.settings",
)

import django

django.setup()

from django.core.cache import cache
from django.test import Client, override_settings
from django.urls import reverse

from apps.accounts.models import User


def measure_request(client, url, threshold):
    start = perf_counter()

    response = client.get(
        url,
        {"threshold": threshold},
    )

    elapsed = (perf_counter() - start) * 1000

    if response.status_code != 200:
        raise RuntimeError(
            f"HTTP error: {response.status_code}"
        )

    return elapsed


def print_results(name, values):
    print(f"\n{name}")
    print(f"Average: {mean(values):.2f} ms")
    print(f"Minimum: {min(values):.2f} ms")
    print(f"Maximum: {max(values):.2f} ms")


def main():
    user = User.objects.filter(
        is_active=True
    ).first()

    if user is None:
        raise RuntimeError("No active users found")

    client = Client()
    client.force_login(user)

    url = reverse(
        "demos:classification_calculate"
    )

    cold_times = []
    warm_times = []
    new_threshold_times = []

    with override_settings(
        ALLOWED_HOSTS=["testserver"]
    ):
        for i in range(10):
            cache.clear()

            cold = measure_request(
                client,
                url,
                0.5,
            )

            warm = measure_request(
                client,
                url,
                0.5,
            )

            new_threshold = measure_request(
                client,
                url,
                0.9,
            )

            cold_times.append(cold)
            warm_times.append(warm)
            new_threshold_times.append(
                new_threshold
            )

            print(
                f"Run {i + 1}: "
                f"cold={cold:.2f} ms, "
                f"warm={warm:.2f} ms, "
                f"new threshold={new_threshold:.2f} ms"
            )

    print("\n" + "=" * 50)
    print("CLASSIFICATION BENCHMARK")
    print("=" * 50)

    print_results(
        "Cold requests",
        cold_times,
    )

    print_results(
        "Warm requests",
        warm_times,
    )

    print_results(
        "New threshold, cached model",
        new_threshold_times,
    )

    speedup = mean(cold_times) / mean(warm_times)

    reduction = (
        1 - mean(warm_times) / mean(cold_times)
    ) * 100

    print(f"\nCache speedup: {speedup:.2f}x")
    print(f"Time reduction: {reduction:.2f}%")

    print(
        "Cold requests under 1 second:",
        max(cold_times) < 1000,
    )

    print(
        "Warm requests under 1 second:",
        max(warm_times) < 1000,
    )

    print(
        "New threshold requests under 1 second:",
        max(new_threshold_times) < 1000,
    )

    cache.clear()


if __name__ == "__main__":
    main()