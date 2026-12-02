"""
train_model.py
--------------
Melatih model KLASIFIKASI tumor kanker payudara (jinak / ganas),
lalu menyimpannya ke model.pkl (slide 43: menyimpan model dengan pickle).

Dataset : Breast Cancer Wisconsin (Diagnostic), bawaan scikit-learn
          569 pasien, 30 fitur -> dipakai 6 fitur "worst"
Target  : 0 = ganas (malignant), 1 = jinak (benign)

Jalankan:  python train_model.py
"""
import json
import pickle

from sklearn.datasets import load_breast_cancer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42

# 6 fitur "worst" = nilai terbesar dari sel-sel tumor yang diukur pada citra biopsi
FEATURES = [
    "worst radius",
    "worst texture",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
]

# 1. Load data
data = load_breast_cancer(as_frame=True)
X = data.frame[FEATURES]
y = data.frame["target"]  # 0 = ganas, 1 = jinak
print(f"Jumlah data: {len(X)} pasien, {X.shape[1]} fitur")
print(f"Ganas: {(y == 0).sum()}  |  Jinak: {(y == 1).sum()}")

# 2. Bagi data latih dan uji (80:20), proporsi kelas dijaga (stratify)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# 3. Bandingkan beberapa algoritma klasifikasi dengan 5-fold cross validation
kandidat = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "Support Vector Machine": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(), ensemble=False)),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("\nHasil 5-fold cross validation (akurasi):")
skor_cv = {}
for nama, model in kandidat.items():
    skor = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    skor_cv[nama] = skor.mean()
    print(f"  {nama:<24} akurasi = {skor.mean():.3f} (+/- {skor.std():.3f})")

# 4. Pilih model terbaik dan latih dengan seluruh data latih
nama_terbaik = max(skor_cv, key=skor_cv.get)
model = kandidat[nama_terbaik]
model.fit(X_train, y_train)

# 5. Evaluasi pada data uji
pred = model.predict(X_test)
akurasi = accuracy_score(y_test, pred)
# Kelas positif = ganas (0), karena yang paling penting adalah tidak melewatkan kasus ganas
recall_ganas = recall_score(y_test, pred, pos_label=0)
presisi_ganas = precision_score(y_test, pred, pos_label=0)
cm = confusion_matrix(y_test, pred, labels=[0, 1])

print(f"\nModel terpilih: {nama_terbaik}")
print(f"  Akurasi data uji        = {akurasi:.3f}")
print(f"  Recall kelas ganas      = {recall_ganas:.3f}")
print(f"  Presisi kelas ganas     = {presisi_ganas:.3f}")
print("  Confusion matrix (baris = aktual, kolom = prediksi) [ganas, jinak]:")
print(f"    ganas : {cm[0].tolist()}")
print(f"    jinak : {cm[1].tolist()}")

# 6. Simpan model dan info model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

info = {
    "model": nama_terbaik,
    "accuracy": round(float(akurasi), 3),
    "recall_ganas": round(float(recall_ganas), 3),
    "precision_ganas": round(float(presisi_ganas), 3),
    "confusion_matrix": cm.tolist(),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "features": FEATURES,
}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=2)

print("\nModel disimpan ke model.pkl dan info ke model_info.json")
