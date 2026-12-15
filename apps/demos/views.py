from django.core.cache import cache
from django.contrib.auth.decorators import login_required
from django.shortcuts import render
from django.views.decorators.http import require_GET

from .figures import build_gradient_descent_figures
from .figures import build_classification_figures

from .forms import GradientDescentForm
from .forms import ClassificationThresholdForm

from ml_core.classification import (
    train_classification_model,
    calculate_classification_metrics,
)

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
            "form": GradientDescentForm(),
            "learning_rate": 0.03,
            "iterations": 100,
            "initial_w": 0.0,
            "initial_b": 0.0,
        },
    )


@login_required
@require_GET
def gradient_descent_calculate(request):
    form = GradientDescentForm(request.GET)

    if not form.is_valid():
        return render(
            request,
            "demos/partials/gradient_descent_result.html",
            {
                "error": "Некорректные параметры обучения.",
                "form": form,
            },
            status=400,
        )

    learning_rate = round(
        form.cleaned_data["learning_rate"], 8
    )
    iterations = form.cleaned_data["iterations"]

    initial_w = round(
        form.cleaned_data["initial_w"], 4
    )
    initial_b = round(
        form.cleaned_data["initial_b"], 4
    )

    cache_key = (
        f"gradient_descent_render_v3:"
        f"{learning_rate:.8f}:"
        f"{iterations}:"
        f"{initial_w:.4f}:"
        f"{initial_b:.4f}"
    )

    def calculate():
        result = gradient_descent(
            learning_rate=learning_rate,
            iterations=iterations,
            initial_w=initial_w,
            initial_b=initial_b,
        )

        surface = cache.get_or_set(
            "gradient_descent_loss_surface_v2",
            calculate_loss_surface,
            timeout=3600,
        )

        figures = build_gradient_descent_figures(
            result,
            surface,
        )

        return {
            "result": result,
            "surface": surface,
            "figures": figures,
        }

    context = cache.get_or_set(
        cache_key,
        calculate,
        timeout=3600,
    )

    return render(
        request,
        "demos/partials/gradient_descent_result.html",
        context,
    )

def get_classification_model_data():
    return cache.get_or_set(
        "classification_model_v1",
        train_classification_model,
        timeout=None,
    )


@login_required
@require_GET
def classification_demo(request):
    return render(
        request,
        "demos/classification.html",
        {
            "form": ClassificationThresholdForm(),
            "threshold": 0.5,
        },
    )


@login_required
@require_GET
@login_required
@require_GET
def classification_calculate(request):
    form = ClassificationThresholdForm(request.GET)

    if not form.is_valid():
        return render(
            request,
            "demos/partials/classification_result.html",
            {
                "error": "Некорректный порог классификации.",
                "form": form,
            },
            status=400,
        )

    threshold = round(
        form.cleaned_data["threshold"],
        2,
    )

    cache_key = (
        f"classification_render_v2:"
        f"{threshold:.2f}"
    )

    def calculate():
        model_data = get_classification_model_data()

        result = calculate_classification_metrics(
            model_data,
            threshold,
        )

        roc = {
            "fpr": model_data["fpr"],
            "tpr": model_data["tpr"],
            "auc": model_data["auc"],
        }

        threshold_curve = {
            "thresholds": model_data["thresholds"],
            "precision": model_data["precision_values"],
            "recall": model_data["recall_values"],
        }

        figures = build_classification_figures(
            result,
            roc,
            threshold_curve,
        )

        return {
            "result": result,
            "figures": figures,
        }

    context = cache.get_or_set(
        cache_key,
        calculate,
        timeout=3600,
    )

    return render(
        request,
        "demos/partials/classification_result.html",
        context,
    )