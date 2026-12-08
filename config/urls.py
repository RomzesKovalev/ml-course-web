
from django.contrib import admin
from django.urls import path


admin.site.site_header = "Машинное обучение — управление ресурсом"
admin.site.site_title = "Машинное обучение"
admin.site.index_title = "Административная панель"


urlpatterns = [
    path("admin/", admin.site.urls),
]
