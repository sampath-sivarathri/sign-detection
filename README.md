# Sign detection (hands)

This project serves a small Django web app that does **hand sign detection** using **OpenCV + CNN** on the backend:

- Webcam capture (HTML5 `getUserMedia`)
- Browser sends frames to Django
- Django decodes + preprocesses with OpenCV
- CNN predicts label (TensorFlow/Keras)

## Run

```bash
pip install -r requirements.txt
python signd/manage.py runserver
```

Then open `http://127.0.0.1:8000/` and click **Start camera**.

## Train the CNN

1. Run the server and open the page.
2. Use **Capture frame** to collect images into `data/collected/<LABEL>/`.
3. Train and export the model:

```bash
python train_cnn.py
```

This writes `models/sign_cnn.keras` which the server loads for `/api/predict/`.

## Where the logic lives

- Django view + route: `signd/signdetection/views.py`, `signd/signdetection/urls.py`
- UI: `signd/signdetection/templates/signdetection/index.html`
- JS webcam + API calls: `signd/signdetection/static/signdetection/app.js`
- OpenCV + CNN inference: `signd/signdetection/ml/cnn_infer.py`

## Extending to real sign language (ASL letters/words)

For ASL letters/words you typically:

1. Collect landmark data (often sequences over time)
2. Train a model (e.g. MLP/CNN/LSTM/Transformer on landmarks)
3. Run the trained model on the landmarks in real time

