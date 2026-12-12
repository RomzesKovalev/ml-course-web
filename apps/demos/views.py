import math
from django.core.cache import cache
from django.contrib.auth.decorators import login_required
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.http import require_GET
from ml_core.regression import (
    gradient_descent,
    calculate_loss_surface,
)


@login_required
def demo_list(request):
    return render(request, "demos/index.html")


@login_required
@require_GET
def gradient_descent_demo(request):
    return render(
        request,
        "demos/gradient_descent.html",
        {
            "learning_rate": 0.03,
            "iterations": 100,
        },
    )


@login_required
@require_GET
def gradient_descent_calculate(request):
    try:
        learning_rate = float(
            request.GET.get("learning_rate", "0.03")
        )
        iterations = int(
            request.GET.get("iterations", "100")
        )

        if not math.isfinite(learning_rate):
            raise ValueError

        if not 0.001 <= learning_rate <= 1.0:
            raise ValueError

        if not 1 <= iterations <= 1000:
            raise ValueError

        result = gradient_descent(
            learning_rate=learning_rate,
            iterations=iterations,
        )

    except (ValueError, TypeError, OverflowError):
        return JsonResponse(
            {
                "error": (
                    "Скорость обучения должна быть "
                    "от 0.001 до 1, а количество "
                    "итераций — от 1 до 1000."
                )
            },
            status=400,
        )

    result["loss_surface"] = cache.get_or_set(
        "gradient_descent_loss_surface_v1",
        calculate_loss_surface,
        timeout=3600,
    )

    return JsonResponse(result)