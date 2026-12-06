import base64
import logging
import math
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from inference import LABELS, compare, decode_image, extract_features, load_models

st.set_page_config(page_title="BatikLens", layout="wide")
st.html("""
<style>
[data-testid="stHeader"] {display:none}
.block-container {max-width:none;padding:0}
[data-testid="stVerticalBlock"] {gap:0}
iframe[title="batiklens"] {display:block}
</style>
""")
batiklens = components.declare_component(
    "batiklens", path=str(Path(__file__).resolve().parent / "frontend")
)
cached_models = st.cache_resource(load_models)


def predict(request):
    response = {"id": request["id"]}
    try:
        payload = request["image"]
        if len(payload) > 20 * 1024**2:
            raise ValueError("Ukuran gambar melebihi batas.")
        image = decode_image(base64.b64decode(payload, validate=True))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return {**response, "error": "Gambar tidak bisa dibaca. Batasnya 15 MB dan 24 megapiksel."}
    try:
        knn, svm, votes, scores = compare(cached_models(), extract_features(image))
        top = max(scores.values())
        relative = math.exp(scores[svm] - top) / sum(
            math.exp(score - top) for score in scores.values()
        )
        return {**response, "knn": [LABELS[knn], float(votes)],
                "svm": [LABELS[svm], relative]}
    except Exception:
        logging.exception("Gagal menjalankan inferensi")
        return {**response, "error": "Prediksi gagal. Periksa model dan dependensi aplikasi."}


response = st.session_state.get("prediction")
request = batiklens(result=response, key="batiklens", default=None)
if isinstance(request, dict) and request.get("id") != (response or {}).get("id"):
    st.session_state.prediction = predict(request)
    st.rerun()
