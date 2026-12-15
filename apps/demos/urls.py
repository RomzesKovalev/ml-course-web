from django.urls import path

from . import views


app_name = "demos"

urlpatterns = [
    path(
        "gradient-descent/",
        views.gradient_descent_demo,
        name="gradient_descent",
    ),
    path(
        "gradient-descent/calculate/",
        views.gradient_descent_calculate,
        name="gradient_descent_calculate",
    ),
    path(
        "classification/",
        views.classification_demo,
        name="classification",
    ),
    path(
        "classification/calculate/",
        views.classification_calculate,
        name="classification_calculate",
    ),
]