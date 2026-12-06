from io import BytesIO
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import convolve
from sklearn.exceptions import InconsistentVersionWarning

FEATURES = ["Contrast", "Correlation", "Energy", "Homogeneity"]
LABELS = {
    "Papua_Asmat": "Papua Asmat",
    "Papua_Tifa": "Papua Tifa",
    "Papua_cendrawasih": "Papua Cendrawasih",
}
EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff", "jfif"]
LEVELS = 16
I, J = np.meshgrid(np.arange(LEVELS), np.arange(LEVELS), indexing="ij")
g = np.exp(-0.5 * np.arange(-1, 2)**2)
GAUSSIAN = np.outer(g, g) / g.sum()**2


def decode_image(data):
    if len(data) > 15 * 1024**2:
        raise ValueError("Ukuran file melebihi 15 MB.")
    with Image.open(BytesIO(data), formats=["JPEG", "PNG", "BMP", "WEBP", "TIFF"]) as img:
        if img.width * img.height > 24_000_000:
            raise ValueError("Resolusi gambar melebihi 24 megapiksel.")
        return ImageOps.exif_transpose(img).convert("RGB")


def extract_features(image):
    resized = image.resize((128, 128), Image.Resampling.BILINEAR)
    gray = np.asarray(resized, dtype=float) @ np.array([.299, .587, .114]) / 255
    smooth = convolve(gray, GAUSSIAN, mode="reflect")
    q = np.clip((smooth * LEVELS).astype(int), 0, LEVELS - 1)
    pairs = [(q[:, :-1], q[:, 1:]), (q[1:, :-1], q[:-1, 1:]),
             (q[1:, :], q[:-1, :]), (q[1:, 1:], q[:-1, :-1])]
    values = []
    for a, b in pairs:
        counts = np.bincount((a * LEVELS + b).ravel(), minlength=LEVELS**2)
        counts = counts.reshape(LEVELS, LEVELS)
        p = (counts + counts.T) / (2 * counts.sum())
        di, dj = I - (I * p).sum(), J - (J * p).sum()
        denom = np.sqrt((p * di**2).sum() * (p * dj**2).sum())
        corr = (p * di * dj).sum() / denom if denom > 1e-15 else 1.
        values.append([(p * (I - J)**2).sum(), corr,
                       (p**2).sum(), (p / (1 + abs(I - J))).sum()])
    return pd.DataFrame([np.mean(values, axis=0)], columns=FEATURES)


def load_models():
    folder = Path(__file__).resolve().parent / "models"
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        models = tuple(joblib.load(folder / f"model_{name}.joblib") for name in ("KNN", "SVM"))
    for model in models:
        if list(model.feature_names_in_) != FEATURES or set(model.classes_) != LABELS.keys():
            raise ValueError("Fitur atau kelas model tidak sesuai.")
    return models


def compare(models, features):
    knn, svm = models
    knn_label = knn.predict(features)[0]
    svm_label = svm.predict(features)[0]
    votes = dict(zip(knn.classes_, knn.predict_proba(features)[0]))
    scores = dict(zip(svm.classes_, svm.decision_function(features)[0]))
    return knn_label, svm_label, votes[knn_label], scores
