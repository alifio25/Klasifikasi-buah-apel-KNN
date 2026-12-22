import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

from config import DATA_DIR, JENIS
from fitur import ekstrak_fitur


def muat(split):
    X, y = [], []
    for label in JENIS:
        for path in sorted((DATA_DIR / split / label).glob("*.jpg")):
            X.append(ekstrak_fitur(path))
            y.append(label)
    return np.array(X), np.array(y)


def jalankan(daftar_k=(1, 3, 5)):
    X_latih, y_latih = muat("latih")
    X_uji, y_uji = muat("uji")
    print(f"Data latih: {len(y_latih)}, data uji: {len(y_uji)}\n")

    # samakan rentang tiap fitur supaya jarak Euclidean adil
    skala = StandardScaler().fit(X_latih)
    X_latih, X_uji = skala.transform(X_latih), skala.transform(X_uji)

    terbaik = None
    for k in daftar_k:
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        knn.fit(X_latih, y_latih)
        pred = knn.predict(X_uji)
        akurasi = accuracy_score(y_uji, pred)
        print(f"k = {k}   akurasi = {akurasi * 100:.1f}%")
        if terbaik is None or akurasi > terbaik[1]:
            terbaik = (k, akurasi, pred)

    k, akurasi, pred = terbaik
    print(f"\nTerbaik: k = {k} ({akurasi * 100:.1f}%)")

    ConfusionMatrixDisplay.from_predictions(
        y_uji, pred, labels=list(JENIS), xticks_rotation=30)
    plt.title(f"Confusion matrix (k = {k})")
    plt.tight_layout()
    plt.savefig("hasil/confusion_matrix.png", dpi=150)
    plt.show()