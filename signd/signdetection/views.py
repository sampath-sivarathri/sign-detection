import json

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST


def index(request):
    return render(request, "signdetection/index.html")


@require_GET
def api_model_status(request):
    from .ml.cnn_infer import get_model_status

    return JsonResponse(get_model_status())


@require_POST
@csrf_exempt
def api_predict(request):
    try:
        payload = json.loads(request.body.decode("utf-8") or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"ok": False, "error": "Invalid JSON"}, status=400)

    image_data_url = payload.get("image")
    if not image_data_url or not isinstance(image_data_url, str):
        return JsonResponse({"ok": False, "error": "Missing 'image' (data URL)"}, status=400)

    from .ml.cnn_infer import predict_from_data_url

    result = predict_from_data_url(image_data_url)
    # Never return 503 here; if the model is missing we still return 200 with `ok: false`
    # so the frontend doesn't treat it as a transport failure.
    return JsonResponse(result, status=200)


@require_POST
@csrf_exempt
def api_collect(request):
    """
    Save a labeled frame to disk for training.

    POST JSON:
      - image: data URL (jpeg/png)
      - label: class name (folder will be created under ./data/collected/<label>/)

    This is intentionally simple for local development.
    """
    try:
        payload = json.loads(request.body.decode("utf-8") or "{}")
    except json.JSONDecodeError:
        return JsonResponse({"ok": False, "error": "Invalid JSON"}, status=400)

    image_data_url = payload.get("image")
    label = payload.get("label")
    if not image_data_url or not isinstance(image_data_url, str):
        return JsonResponse({"ok": False, "error": "Missing 'image' (data URL)"}, status=400)
    if not label or not isinstance(label, str):
        return JsonResponse({"ok": False, "error": "Missing 'label' (string)"}, status=400)

    from .ml.collect import save_labeled_frame

    result = save_labeled_frame(image_data_url=image_data_url, label=label)
    status = 200 if result.get("ok") else int(result.get("status", 500))
    result.pop("status", None)
    return JsonResponse(result, status=status)
