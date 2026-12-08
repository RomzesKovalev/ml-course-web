
from django.db import models


class Course(models.Model):
    title = models.CharField(
        max_length=200,
        verbose_name="Название",
    )
    description = models.TextField(
        blank=True,
        verbose_name="Описание",
    )
    slug = models.SlugField(
        max_length=200,
        unique=True,
        verbose_name="URL-идентификатор",
    )
    is_published = models.BooleanField(
        default=False,
        verbose_name="Опубликован",
    )

    class Meta:
        verbose_name = "Курс"
        verbose_name_plural = "Курсы"

    def __str__(self):
        return self.title


class Module(models.Model):
    course = models.ForeignKey(
        Course,
        on_delete=models.CASCADE,
        related_name="modules",
        verbose_name="Курс",
    )
    title = models.CharField(
        max_length=200,
        verbose_name="Название",
    )
    description = models.TextField(
        blank=True,
        verbose_name="Описание",
    )
    slug = models.SlugField(
        max_length=200,
        verbose_name="URL-идентификатор",
    )
    order = models.PositiveIntegerField(
        default=1,
        verbose_name="Порядковый номер",
    )

    class Meta:
        verbose_name = "Модуль"
        verbose_name_plural = "Модули"
        ordering = ["order", "id"]
        constraints = [
            models.UniqueConstraint(
                fields=["course", "slug"],
                name="unique_module_slug_per_course",
            )
        ]

    def __str__(self):
        return self.title


class Lesson(models.Model):
    module = models.ForeignKey(
        Module,
        on_delete=models.CASCADE,
        related_name="lessons",
        verbose_name="Модуль",
    )
    title = models.CharField(
        max_length=200,
        verbose_name="Название",
    )
    slug = models.SlugField(
        max_length=200,
        verbose_name="URL-идентификатор",
    )
    content = models.TextField(
        verbose_name="Содержание урока",
    )
    order = models.PositiveIntegerField(
        default=1,
        verbose_name="Порядковый номер",
    )
    is_published = models.BooleanField(
        default=False,
        verbose_name="Опубликован",
    )

    class Meta:
        verbose_name = "Урок"
        verbose_name_plural = "Уроки"
        ordering = ["order", "id"]
        constraints = [
            models.UniqueConstraint(
                fields=["module", "slug"],
                name="unique_lesson_slug_per_module",
            )
        ]

    def __str__(self):
        return self.title
