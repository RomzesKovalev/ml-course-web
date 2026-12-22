from django.conf import settings
from django.http import HttpResponse
from django.utils.http import content_disposition_header
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.http import FileResponse, Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_http_methods

from ml_core.csv_loader import CSVValidationError, load_csv
from ml_core.eda import summary
from ml_core.training import MODELS, TrainingError, suggest_task, train
from .charts import figures
from .forms import CSVUploadForm, TrainingForm
from .models import SandboxDataset, SandboxRun


def _dataset(request, dataset_id):
    return get_object_or_404(SandboxDataset, pk=dataset_id, owner=request.user)


def _read(dataset):
    with dataset.file.open("rb") as stream:
        return load_csv(stream, dataset.encoding, dataset.delimiter)


@login_required
@never_cache
@require_GET
def frequencies(request, dataset_id, position):
    dataset = _dataset(request, dataset_id)
    try:
        df = _read(dataset)
    except (OSError, CSVValidationError) as exc:
        raise Http404 from exc
    categories = df.select_dtypes(exclude="number")
    if position >= len(categories.columns):
        raise Http404
    series = categories.iloc[:, position]
    counts = series.value_counts()
    page = Paginator(list(counts.items()), 50).get_page(request.GET.get("page"))
    return render(request, "sandbox/frequencies.html", {
        "dataset": dataset, "column": series.name, "page": page,
    })


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def sandbox_home(request):
    form = CSVUploadForm()
    if request.method == "POST":
        form = CSVUploadForm(request.POST, request.FILES)
        if form.is_valid():
            upload = form.cleaned_data["file"]
            info = form.csv_result
            dataset = SandboxDataset.objects.create(
                owner=request.user, file=upload, original_name=upload.name,
                file_size=info["file_size"], row_count=info["row_count"],
                column_count=info["column_count"], encoding=info["encoding"],
                delimiter=info["delimiter"],
            )
            return redirect("sandbox_dataset", dataset_id=dataset.pk)
    return render(request, "sandbox/index.html", {
        "form": form,
        "datasets": SandboxDataset.objects.filter(owner=request.user),
        "runs": SandboxRun.objects.filter(dataset__owner=request.user).select_related("dataset"),
    })


@login_required
@never_cache
@require_GET
def download(request, dataset_id):
    dataset = _dataset(request, dataset_id)
    if settings.NGINX_MEDIA:
        response = HttpResponse(content_type="application/octet-stream")
        response["X-Accel-Redirect"] = dataset.file.url
        response["Content-Disposition"] = content_disposition_header(True, dataset.original_name)
        return response
    try:
        stream = dataset.file.open("rb")
    except FileNotFoundError as exc:
        raise Http404 from exc
    return FileResponse(stream, as_attachment=True, filename=dataset.original_name,
                        content_type="application/octet-stream")


@login_required
@never_cache
@require_http_methods(["GET", "POST"])
def dataset_detail(request, dataset_id):
    dataset = _dataset(request, dataset_id)
    try:
        df = _read(dataset)
    except (OSError, CSVValidationError):
        return render(request, "sandbox/dataset_detail.html", {
            "dataset": dataset, "missing": True,
        }, status=404)

    suggestions = {name: suggest_task(df[name]) for name in df}
    form = TrainingForm(suggestions, request.POST if request.method == "POST" else None)
    if request.method == "POST" and form.is_valid():
        values = form.cleaned_data
        try:
            output = train(df, values["target_column"], values["task_type"],
                           values["model_name"], values["test_size"])
        except TrainingError as exc:
            form.add_error(None, str(exc))
        else:
            run = SandboxRun.objects.create(dataset=dataset, **values, **output)
            return redirect("sandbox_run", run_id=run.pk)
    data = summary(df)
    charts = figures(data.pop("numeric"))
    return render(request, "sandbox/dataset_detail.html", {
        **data, "dataset": dataset, "form": form, "charts": charts,
        "choices": {"suggestions": suggestions, "models": {k: list(v) for k, v in MODELS.items()}},
    })


@login_required
@never_cache
@require_GET
def run_detail(request, run_id):
    run = get_object_or_404(SandboxRun.objects.select_related("dataset"),
                            pk=run_id, dataset__owner=request.user)
    scores = []
    order = ("Accuracy", "Precision", "Recall", "F1", "MAE", "RMSE", "MSE", "R²")
    for key in order:
        if key not in run.metrics:
            continue
        value = run.metrics[key]
        base = run.baseline_metrics[key]
        lower = key in ("MAE", "RMSE", "MSE")
        better = value < base if lower else value > base
        result = "Равно" if round(value, 4) == round(base, 4) else ("Лучше" if better else "Хуже")
        scores.append((key, value, base, lower, result))
    results = run.results
    matrices = []
    if "matrix" in results:
        for model, key in [(run.model_name, "matrix"), (results["baseline"], "baseline_matrix")]:
            matrices.append((model, list(zip(results["labels"], results[key]))))
    return render(request, "sandbox/run_detail.html", {
        "run": run, "scores": scores, "matrices": matrices,
        "percent": round(run.test_size * 100),
    })
