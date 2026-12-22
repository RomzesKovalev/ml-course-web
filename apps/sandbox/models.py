import uuid

from django.conf import settings
from django.db import models


def dataset_path(instance, filename):
    return f"sandbox/datasets/{uuid.uuid4().hex}.csv"


class SandboxDataset(models.Model):
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE,
                              related_name="sandbox_datasets")
    file = models.FileField(upload_to=dataset_path)
    original_name = models.CharField(max_length=255)
    file_size = models.PositiveIntegerField()
    row_count = models.PositiveIntegerField()
    column_count = models.PositiveIntegerField()
    encoding = models.CharField(max_length=20)
    delimiter = models.CharField(max_length=1)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-pk"]

    def __str__(self):
        return self.original_name


class SandboxRun(models.Model):
    class TaskType(models.TextChoices):
        CLASSIFICATION = "classification", "Классификация"
        REGRESSION = "regression", "Регрессия"

    dataset = models.ForeignKey(SandboxDataset, on_delete=models.CASCADE, related_name="runs")
    target_column = models.TextField()
    feature_columns = models.JSONField()
    task_type = models.CharField(max_length=20, choices=TaskType.choices)
    model_name = models.CharField(max_length=64)
    test_size = models.FloatField()
    random_state = models.IntegerField(default=42)
    parameters = models.JSONField(default=dict)
    metrics = models.JSONField(default=dict)
    baseline_metrics = models.JSONField(default=dict)
    results = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-pk"]
