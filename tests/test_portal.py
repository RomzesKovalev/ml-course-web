from urllib.parse import parse_qs, urlparse

import pytest
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management import call_command
from django.urls import reverse

from apps.courses.models import Lesson


User = get_user_model()

pytestmark = pytest.mark.django_db

PASSWORD = "TestPassword2026!"


@pytest.fixture
def course_data():
    call_command("loaddata", "fixtures/course.json")


@pytest.fixture
def student():
    return User.objects.create_user(
        username="test_student",
        email="student@example.com",
        password=PASSWORD,
    )


def test_home_page(client, course_data):
    response = client.get(reverse("home"))

    assert response.status_code == 200


def test_guest_can_read_published_lesson(client, course_data):
    url = reverse(
        "courses:lesson_detail",
        kwargs={
            "course_slug": "machine-learning",
            "module_slug": "linear-regression",
            "lesson_slug": "gradient-descent",
        },
    )

    response = client.get(url)

    assert response.status_code == 200


def test_guest_cannot_read_unpublished_lesson(client, course_data):
    lesson = Lesson.objects.filter(
        is_published=False
    ).first()

    assert lesson is not None

    url = reverse(
        "courses:lesson_detail",
        kwargs={
            "course_slug": lesson.module.course.slug,
            "module_slug": lesson.module.slug,
            "lesson_slug": lesson.slug,
        },
    )

    response = client.get(url)

    assert response.status_code == 404


def test_guest_demo_redirect(client):
    url = reverse("demos")

    response = client.get(url)

    assert response.status_code == 302

    redirect = urlparse(response.url)

    assert redirect.path == reverse("accounts:login")
    assert parse_qs(redirect.query)["next"] == [url]


def test_guest_sandbox_redirect(client):
    url = reverse("sandbox")

    response = client.get(url)

    assert response.status_code == 302

    redirect = urlparse(response.url)

    assert redirect.path == reverse("accounts:login")
    assert parse_qs(redirect.query)["next"] == [url]


def test_registration_creates_user(client):
    response = client.post(
        reverse("accounts:register"),
        {
            "username": "new_student",
            "email": "new@example.com",
            "password1": PASSWORD,
            "password2": PASSWORD,
        },
    )

    assert response.status_code == 302

    user = User.objects.get(username="new_student")

    assert user.email == "new@example.com"
    assert user.check_password(PASSWORD)


def test_registration_assigns_student_role(client):
    client.post(
        reverse("accounts:register"),
        {
            "username": "role_student",
            "email": "role@example.com",
            "password1": PASSWORD,
            "password2": PASSWORD,
        },
    )

    user = User.objects.get(username="role_student")

    assert user.role == User.Role.STUDENT
    assert user.is_staff is False
    assert user.is_superuser is False


def test_user_login(client, student):
    response = client.post(
        reverse("accounts:login"),
        {
            "username": student.username,
            "password": PASSWORD,
        },
    )

    assert response.status_code == 302
    assert client.session["_auth_user_id"] == str(student.pk)


def test_user_logout(client, student):
    client.force_login(student)

    response = client.post(
        reverse("accounts:logout")
    )

    assert response.status_code == 302
    assert "_auth_user_id" not in client.session


def test_student_cannot_access_admin(client, student):
    client.force_login(student)

    response = client.get(reverse("admin:index"))

    assert response.status_code == 302
    assert urlparse(response.url).path == reverse("admin:login")


def test_teacher_permissions():
    call_command("setup_roles")

    group = Group.objects.get(name="Преподаватели")

    teacher = User.objects.create_user(
        username="test_teacher",
        email="teacher@example.com",
        password=PASSWORD,
        role=User.Role.TEACHER,
        is_staff=True,
    )

    teacher.groups.add(group)

    for model in ("course", "module", "lesson"):
        for action in ("add", "change", "delete", "view"):
            permission = f"courses.{action}_{model}"

            assert teacher.has_perm(permission)

    assert not teacher.has_perm("accounts.change_user")
    assert not teacher.has_perm("accounts.delete_user")
    assert not teacher.has_perm("demos.change_demo")