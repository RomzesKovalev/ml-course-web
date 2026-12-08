
from django.db.models import Prefetch
from django.shortcuts import render, get_object_or_404

from .models import Course, Module, Lesson


def home(request):
    courses = Course.objects.filter(
        is_published=True
    ).prefetch_related("modules")

    return render(
        request,
        "home.html",
        {"courses": courses},
    )


def module_detail(request, course_slug, module_slug):
    module = get_object_or_404(
        Module.objects.select_related("course"),
        course__slug=course_slug,
        course__is_published=True,
        slug=module_slug,
    )

    lessons = module.lessons.filter(
        is_published=True
    )

    return render(
        request,
        "courses/module_detail.html",
        {
            "module": module,
            "lessons": lessons,
        },
    )


def lesson_detail(request, course_slug, module_slug, lesson_slug):
    lesson = get_object_or_404(
        Lesson.objects.select_related(
            "module",
            "module__course",
        ),
        module__course__slug=course_slug,
        module__course__is_published=True,
        module__slug=module_slug,
        slug=lesson_slug,
        is_published=True,
    )

    return render(
        request,
        "courses/lesson_detail.html",
        {"lesson": lesson},
    )
