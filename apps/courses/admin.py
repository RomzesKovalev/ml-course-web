
from django.contrib import admin

from .models import Course, Module, Lesson


class LessonInline(admin.TabularInline):
    model = Lesson
    extra = 0

    fields = (
        "title",
        "slug",
        "content",
        "order",
        "is_published",
    )

    prepopulated_fields = {
        "slug": ("title",),
    }

    ordering = ("order", "id")


@admin.register(Course)
class CourseAdmin(admin.ModelAdmin):
    list_display = (
        "title",
        "slug",
        "is_published",
    )

    search_fields = (
        "title",
        "description",
    )

    list_filter = ("is_published",)

    prepopulated_fields = {
        "slug": ("title",),
    }


@admin.register(Module)
class ModuleAdmin(admin.ModelAdmin):
    list_display = (
        "title",
        "course",
        "order",
        "slug",
    )

    search_fields = (
        "title",
        "description",
        "course__title",
    )

    list_filter = ("course",)

    prepopulated_fields = {
        "slug": ("title",),
    }

    ordering = ("course", "order", "id")

    inlines = [LessonInline]


@admin.register(Lesson)
class LessonAdmin(admin.ModelAdmin):
    list_display = (
        "title",
        "module",
        "order",
        "is_published",
    )

    search_fields = (
        "title",
        "content",
        "module__title",
    )

    list_filter = (
        "is_published",
        "module__course",
        "module",
    )

    prepopulated_fields = {
        "slug": ("title",),
    }

    ordering = ("module", "order", "id")
