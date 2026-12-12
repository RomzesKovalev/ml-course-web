from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from apps.courses.models import Lesson


LESSONS = {
    "eda": (
        "data_analysis.md",
        "data-and-eda",
        "data-analysis",
    ),
    "regression": (
        "linear_regression.md",
        "linear-regression",
        "gradient-descent",
    ),
    "classification": (
        "classification.md",
        "classification",
        "classification-basics",
    ),
    "knn": (
        "knn.md",
        "knn",
        "knn-algorithm",
    ),
}


class Command(BaseCommand):
    help = "Загрузка учебных материалов из Markdown-файлов"

    def add_arguments(self, parser):
        parser.add_argument(
            "--lesson",
            choices=["all", *LESSONS.keys()],
            default="regression",
            help="Выбор учебного материала для загрузки",
        )

    @transaction.atomic
    def handle(self, *args, **options):
        selected = options["lesson"]

        if selected == "all":
            lessons = LESSONS.values()
        else:
            lessons = [LESSONS[selected]]

        for filename, module_slug, lesson_slug in lessons:
            content_path = (
                settings.BASE_DIR
                / "content"
                / "lessons"
                / filename
            )

            if not content_path.exists():
                raise CommandError(
                    f"Файл не найден: {filename}"
                )

            content = content_path.read_text(
                encoding="utf-8-sig"
            )

            if len(content.strip()) < 3000:
                raise CommandError(
                    f"Материал {filename} содержит "
                    "менее 3000 символов."
                )

            try:
                lesson = Lesson.objects.get(
                    module__course__slug="machine-learning",
                    module__slug=module_slug,
                    slug=lesson_slug,
                )
            except Lesson.DoesNotExist:
                raise CommandError(
                    f"Урок {lesson_slug} не найден."
                )

            lesson.content = content
            lesson.is_published = True

            lesson.save(
                update_fields=[
                    "content",
                    "is_published",
                ]
            )

            self.stdout.write(
                self.style.SUCCESS(
                    f"Урок загружен: {lesson.title}"
                )
            )

            self.stdout.write(
                f"Количество символов: {len(content)}"
            )

        self.stdout.write(
            self.style.SUCCESS(
                "Загрузка учебных материалов завершена."
            )
        )