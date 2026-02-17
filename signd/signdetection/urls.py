from django.urls import path

from . import views

app_name = "signdetection"

urlpatterns = [
    path("", views.index, name="index"),
    path("api/model/status/", views.api_model_status, name="api_model_status"),
    path("api/predict/", views.api_predict, name="api_predict"),
    path("api/collect/", views.api_collect, name="api_collect"),
]

