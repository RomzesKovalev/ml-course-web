
from django.db import models


class Demo(models.Model):
    class DemoType(models.TextChoices):
        GRADIENT_DESCENT = (
            "gradient_descent",
            "Градиентный спуск",
        )
        CLASSIFICATION = (
            "classification",
            "Классификация",
        )
        KNN = "knn", "Метод k ближайших соседей"
        KMEANS = "kmeans", "Кластеризация k-means"

    lesson = models.ForeignKey(
        "courses.Lesson",
        on_delete=models.CASCADE,
        related_name="demos",
        verbose_name="Урок",
    )
    title = models.CharField(
        max_length=200,
        verbose_name="Название",
    )
    slug = models.SlugField(
        max_length=200,
        verbose_name="URL-идентификатор",
    )
    demo_type = models.CharField(
        max_length=50,
        choices=DemoType.choices,
        verbose_name="Тип демонстрации",
    )
    parameters = models.JSONField(
        default=dict,
        blank=True,
        verbose_name="Параметры",
    )

    class Meta:
        verbose_name = "Демонстрация"
        verbose_name_plural = "Демонстрации"
        constraints = [
            models.UniqueConstraint(
                fields=["lesson", "slug"],
                name="unique_demo_slug_per_lesson",
            )
        ]

    def __str__(self):
        return self.title
