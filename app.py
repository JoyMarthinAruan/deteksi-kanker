"""
app.py
------
Aplikasi web Flask untuk klasifikasi tumor kanker payudara (jinak / ganas).

Lokal  : python app.py  -> buka http://127.0.0.1:5000
Server : gunicorn app:app  (atau lewat file WSGI di PythonAnywhere)
"""
import json
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "model_info.json")) as f:
    model_info = json.load(f)

# (nama fitur di dataset, nama input form, label, keterangan, min, max, step, default)
FIELDS = [
    ("worst radius", "radius", "Radius terbesar", "rata-rata jarak pusat ke tepi sel", 5, 40, 0.01, 14.97),
    ("worst texture", "texture", "Tekstur terbesar", "variasi warna abu-abu", 10, 50, 0.01, 25.41),
    ("worst smoothness", "smoothness", "Kehalusan terbesar", "variasi panjang radius", 0.05, 0.25, 0.0001, 0.1313),
    ("worst compactness", "compactness", "Kepadatan terbesar", "keliling² / luas − 1", 0, 1.2, 0.0001, 0.2119),
    ("worst concavity", "concavity", "Cekungan terbesar", "kedalaman bagian cekung kontur", 0, 1.3, 0.0001, 0.2267),
    ("worst concave points", "concave_points", "Titik cekung terbesar", "jumlah bagian cekung kontur", 0, 0.3, 0.0001, 0.0999),
]
FEATURES = [f[0] for f in FIELDS]
INPUT_NAMES = [f[1] for f in FIELDS]

# Contoh nilai (median data asli tiap kelas) untuk tombol "isi contoh"
CONTOH = {
    "jinak": [13.35, 22.82, 0.1254, 0.1698, 0.1412, 0.0743],
    "ganas": [20.59, 28.945, 0.1434, 0.3564, 0.4049, 0.182],
}


def prediksi(nilai):
    """nilai: list 6 angka sesuai urutan FEATURES -> (label, probabilitas ganas)."""
    df = pd.DataFrame([nilai], columns=FEATURES)
    proba = model.predict_proba(df)[0]
    kelas = list(model.classes_)
    p_ganas = float(proba[kelas.index(0)])
    label = "Ganas" if p_ganas >= 0.5 else "Jinak"
    return label, p_ganas


@app.route("/", methods=["GET", "POST"])
def index():
    hasil = None
    error = None
    nilai = {f[1]: f[7] for f in FIELDS}

    if request.method == "POST":
        try:
            nilai = {n: float(request.form[n]) for n in INPUT_NAMES}
            label, p_ganas = prediksi([nilai[n] for n in INPUT_NAMES])
            hasil = {
                "label": label,
                "p_ganas": round(p_ganas * 100, 1),
                "p_jinak": round((1 - p_ganas) * 100, 1),
            }
        except (KeyError, ValueError):
            error = "Semua kolom wajib diisi dengan angka."

    return render_template(
        "index.html", fields=FIELDS, nilai=nilai, hasil=hasil,
        error=error, info=model_info, contoh=CONTOH,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """REST API: kirim JSON berisi 6 fitur (nama input form), dapatkan hasil klasifikasi."""
    data = request.get_json(silent=True) or {}
    kurang = [n for n in INPUT_NAMES if n not in data]
    if kurang:
        return jsonify({"error": f"Fitur belum lengkap: {kurang}"}), 400
    try:
        label, p_ganas = prediksi([float(data[n]) for n in INPUT_NAMES])
    except (TypeError, ValueError):
        return jsonify({"error": "Semua nilai fitur harus berupa angka."}), 400
    return jsonify({
        "prediksi": label,
        "probabilitas_ganas": round(p_ganas, 3),
        "probabilitas_jinak": round(1 - p_ganas, 3),
    })


if __name__ == "__main__":
    app.run(debug=True)
