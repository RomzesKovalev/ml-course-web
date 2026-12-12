
from django.contrib import admin
from django.urls import path, include

from apps.courses.views import home
from apps.demos.views import demo_list
from apps.sandbox.views import sandbox_home


admin.site.site_header = "Машинное обучение — управление ресурсом"
admin.site.site_title = "Машинное обучение"
admin.site.index_title = "Административная панель"


urlpatterns = [
    path("", home, name="home"),
    path("admin/", admin.site.urls),
    path("accounts/", include("apps.accounts.urls")),
    path("courses/", include("apps.courses.urls")),
    path("demos/", demo_list, name="demos"),
    path("demos/", include("apps.demos.urls")),
    path("sandbox/", sandbox_home, name="sandbox"),
]
