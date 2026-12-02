# Deploy Model: Klasifikasi Tumor Kanker Payudara

Tugas Minggu 13 (Deploy Model), mata kuliah Kecerdasan Buatan.

Aplikasi web Flask untuk mengklasifikasikan tumor payudara sebagai **jinak** atau **ganas** berdasarkan 6 hasil pengukuran sel dari citra biopsi.

- **Dataset:** Breast Cancer Wisconsin (Diagnostic), bawaan scikit-learn. Berisi 569 pasien (212 ganas, 357 jinak). Dari 30 fitur yang tersedia, dipakai 6 fitur "worst".
- **Model:** dari 4 algoritma yang dibandingkan (Logistic Regression, KNN, SVM, Random Forest), yang terpilih adalah **Logistic Regression**.
  - Akurasi data uji: **97,4%**
  - Recall kelas ganas: **97,6%** (41 dari 42 kasus ganas terdeteksi)
  - Presisi kelas ganas: **95,3%**
- **Deploy:** Flask di PythonAnywhere.

## Struktur folder

```
deploy-model-kanker/
├── train_model.py      # melatih & membandingkan model -> model.pkl + model_info.json
├── model.pkl           # model tersimpan (pickle)
├── model_info.json     # metrik model, ditampilkan di web
├── app.py              # aplikasi Flask (halaman web + REST API /api/predict)
├── templates/index.html
├── requirements.txt
├── Procfile            # untuk Heroku/Render (tidak dipakai di PythonAnywhere)
└── .python-version
```

## Langkah 1 – Environment (Anaconda + VS Code)

```bash
conda create --name deploy-model-kanker python=3.12
conda activate deploy-model-kanker
pip install -r requirements.txt
```

## Langkah 2 – Latih model

```bash
python train_model.py
```

## Langkah 3 – Tes di laptop

```bash
python app.py
```

Buka `http://127.0.0.1:5000`. Klik **Isi contoh tumor ganas** atau **Isi contoh tumor jinak**, lalu klik **Klasifikasi**. Hentikan server dengan `Ctrl+C`.

## Langkah 4 – Upload ke GitHub

Buat repository baru di GitHub bernama `deploy-model-kanker` (Public, tanpa README). Lalu jalankan:

```bash
git init
git add .
git commit -m "deployment pertama"
git branch -M main
git remote add origin https://github.com/ridokoo/deploy-model-kanker.git
git push -u origin main
```

## Langkah 5 – Deploy di PythonAnywhere

> Akun gratis hanya boleh punya **1 web app**. Karena `rido16` sudah dipakai untuk proyek diabetes, buat **akun PythonAnywhere kedua** dengan email lain.

1. Buka Bash console, lalu jalankan:
   ```bash
   git clone https://github.com/ridokoo/deploy-model-kanker.git
   cd deploy-model-kanker
   python3.12 train_model.py
   ```
2. Buka tab **Web**, pilih **Add a new web app**, lalu **Manual configuration**, lalu **Python 3.12**.
3. Buka file **WSGI configuration**, hapus semua isinya, dan ganti dengan kode di bawah (ganti `USERNAME` dengan username akun barumu):
   ```python
   import sys
   path = '/home/USERNAME/deploy-model-kanker'
   if path not in sys.path:
       sys.path.insert(0, path)

   from app import app as application
   ```
4. Klik **Save**, lalu **Reload**, dan buka `https://USERNAME.pythonanywhere.com`.

## Keterangan fitur

| Fitur | Arti |
|---|---|
| worst radius | Radius terbesar (rata-rata jarak pusat ke tepi sel) |
| worst texture | Tekstur terbesar (variasi warna abu-abu) |
| worst smoothness | Kehalusan terbesar (variasi panjang radius) |
| worst compactness | Kepadatan terbesar (keliling² / luas − 1) |
| worst concavity | Cekungan terbesar (kedalaman bagian cekung kontur) |
| worst concave points | Titik cekung terbesar (jumlah bagian cekung kontur) |

"Worst" berarti rata-rata dari tiga nilai terbesar di antara sel-sel yang diukur pada satu citra.

*Aplikasi ini dibuat untuk tugas kuliah, bukan alat diagnosis medis.*
