
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.courses.models import Lesson


class Command(BaseCommand):
    help = "Загрузка учебного материала по линейной регрессии"

    def handle(self, *args, **options):
        content_path = (
            settings.BASE_DIR
            / "content"
            / "lessons"
            / "linear_regression.md"
        )

        if not content_path.exists():
            raise CommandError(
                "Файл учебного материала не найден."
            )

        content = content_path.read_text(
            encoding="utf-8-sig"
        )

        if len(content) < 3000:
            raise CommandError(
                "Объём учебного материала меньше 3000 символов."
            )

        try:
            lesson = Lesson.objects.get(
                module__course__slug="machine-learning",
                module__slug="linear-regression",
                slug="gradient-descent",
            )
        except Lesson.DoesNotExist:
            raise CommandError(
                "Урок не найден. Сначала загрузите fixtures/course.json."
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
                "Учебный материал успешно загружен."
            )
        )

        self.stdout.write(
            f"Название урока: {lesson.title}"
        )

        self.stdout.write(
            f"Количество символов: {len(content)}"
        )
