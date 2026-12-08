
from django.core.management.base import BaseCommand
from django.contrib.auth.models import Group, Permission


class Command(BaseCommand):
    help = "Создание группы преподавателей и настройка прав"

    def handle(self, *args, **options):
        group, created = Group.objects.get_or_create(
            name="Преподаватели"
        )

        permissions = Permission.objects.filter(
            content_type__app_label="courses"
        )

        group.permissions.set(permissions)

        self.stdout.write(
            self.style.SUCCESS(
                "Группа преподавателей успешно настроена."
            )
        )
