
from django.contrib import admin
from django.urls import path, include

from apps.courses.views import home
from apps.demos.views import demo_list
from apps.sandbox import views as sandbox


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
    path("sandbox/", sandbox.sandbox_home, name="sandbox"),
    path("sandbox/dataset/<int:dataset_id>/", sandbox.dataset_detail, name="sandbox_dataset"),
    path("sandbox/dataset/<int:dataset_id>/download/", sandbox.download, name="sandbox_download"),
    path("sandbox/dataset/<int:dataset_id>/categories/<int:position>/",
         sandbox.frequencies, name="sandbox_frequencies"),
    path("sandbox/run/<int:run_id>/", sandbox.run_detail, name="sandbox_run"),
]
