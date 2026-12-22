import os
import subprocess
import sys

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from klasifikasi import muat

SEEDS = [42, 1, 7, 123, 2024]
KS = (1, 3, 5)

semua = []
for seed in SEEDS:
    subprocess.run([sys.executable, "src/siapkan_data.py"],
                   env={**os.environ, "SEED": str(seed)},
                   check=True, stdout=subprocess.DEVNULL)
    X_latih, y_latih = muat("latih")
    X_uji, y_uji = muat("uji")
    skala = StandardScaler().fit(X_latih)
    X_latih, X_uji = skala.transform(X_latih), skala.transform(X_uji)
    baris = []
    for k in KS:
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        pred = knn.fit(X_latih, y_latih).predict(X_uji)
        baris.append(accuracy_score(y_uji, pred) * 100)
    semua.append(baris)
    print(f"seed {seed:5}  " + "  ".join(f"k={k}: {a:5.1f}%" for k, a in zip(KS, baris)))

rata = np.mean(semua, axis=0)
print("\nRata-rata    " + "  ".join(f"k={k}: {a:5.1f}%" for k, a in zip(KS, rata)))