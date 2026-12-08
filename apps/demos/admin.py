
from django.contrib import admin

from .models import Demo


@admin.register(Demo)
class DemoAdmin(admin.ModelAdmin):
    list_display = (
        "title",
        "lesson",
        "demo_type",
        "slug",
    )

    search_fields = (
        "title",
        "lesson__title",
    )

    list_filter = (
        "demo_type",
        "lesson__module",
    )

    prepopulated_fields = {
        "slug": ("title",),
    }
