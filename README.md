# Klasifikasi Varietas Apel dengan K-Nearest Neighbor (KNN)

Tugas kuliah kelompok, Teknik Informatika, Universitas Muhammadiyah Bengkulu.

Program ini mengklasifikasikan **5 varietas apel** dari citra digital memakai algoritma **K-Nearest Neighbor (KNN)** dengan jarak **Euclidean**, ditulis dengan Python. Alur metodenya mengikuti jurnal acuan: *Klasifikasi Citra Buah Menggunakan Algoritma K-Nearest Neighbour (KNN) dan Metode Euclidean Distance* (RIGGS, Vol. 4 No. 3, 2025).

**Anggota kelompok:** (isi nama anggota)

## Dataset

- Sumber: [Fruits-360 (100x100)](https://github.com/fruits-360/fruits-360-100x100), gambar berukuran 100x100 piksel dengan latar putih.
- 5 varietas yang dipilih karena warnanya berbeda: **Golden, Granny Smith, Pink Lady, Red Delicious, Red Yellow**.
- Data yang dipakai: **100 gambar** (per varietas 14 gambar latih + 6 gambar uji, diambil acak dengan `SEED = 42`).
- Subset ini sudah disertakan di folder `data/`, jadi **dataset asli tidak perlu diunduh** hanya untuk menjalankan program.

## Alur Metode

1. **Preprocessing** (`src/preprocessing.py`): resize 100x100, grayscale, noise reduction (median filter), lalu binarisasi (threshold tetap 245, closing, dan pengisian kontur terbesar) untuk memisahkan apel dari latar putih.
2. **Ekstraksi fitur** (`src/fitur.py`): 10 fitur per gambar, dihitung dari area apel.
   - Rata-rata warna R, G, B (3 fitur)
   - Sebaran (standar deviasi) warna R, G, B (3 fitur)
   - Proporsi piksel merah, kuning, hijau dari ruang warna HSV (3 fitur)
   - Rasio lebar/tinggi apel (1 fitur)
3. **Klasifikasi** (`src/klasifikasi.py`): fitur distandarisasi (`StandardScaler`), lalu diklasifikasi dengan KNN (Euclidean) untuk k = 1, 3, 5. Hasil dievaluasi dengan akurasi dan confusion matrix.

![Tahap preprocessing](hasil/preprocessing.png)

## Hasil

Akurasi pada data uji (30 gambar), seed 42:

| k | Akurasi |
|---|---|
| 1 | 96,7% |
| 3 | 83,3% |
| 5 | 93,3% |

Uji kestabilan dengan 5 nilai seed berbeda (`uji_seed.py`):

| Seed | k = 1 | k = 3 | k = 5 |
|---|---|---|---|
| 42 | 96,7% | 83,3% | 93,3% |
| 1 | 100% | 100% | 100% |
| 7 | 100% | 90,0% | 86,7% |
| 123 | 100% | 93,3% | 96,7% |
| 2024 | 93,3% | 86,7% | 83,3% |
| **Rata-rata** | **98,0%** | **90,7%** | **92,0%** |

![Confusion matrix](hasil/confusion_matrix.png)

Sebagai pembanding, versi awal dengan 7 fitur saja (tanpa proporsi warna HSV) mencapai **80%** pada k = 1 (seed 42).

### Keterbatasan

- Data uji hanya 30 gambar, sehingga satu gambar salah menurunkan akurasi 3,3%.
- Fitur proporsi warna **hijau** bernilai 0 untuk semua varietas, karena warna Granny Smith jatuh di rentang hue "kuning" pada batas yang dipakai.
- Fitur proporsi warna dirancang setelah melihat hasil evaluasi awal, sehingga akurasi akhir cenderung optimistis.
- Gambar latih dan uji berasal dari apel yang sama dengan sudut putar berbeda, jadi hasil ini belum tentu berlaku untuk foto apel di kondisi nyata (pencahayaan dan latar berbeda).

## Struktur Folder

```
.
├── data/
│   ├── latih/            # 14 gambar per varietas
│   └── uji/              # 6 gambar per varietas
├── hasil/                # gambar hasil (preprocessing, confusion matrix)
├── src/
│   ├── config.py         # path, daftar varietas, jumlah data, seed
│   ├── siapkan_data.py   # memilih gambar acak dari dataset asli ke data/
│   ├── preprocessing.py  # tahap preprocessing
│   ├── fitur.py          # ekstraksi fitur
│   ├── klasifikasi.py    # KNN, akurasi, confusion matrix
│   └── cek_dataset.py    # melihat isi dataset asli
├── main.py               # menjalankan klasifikasi
├── uji_seed.py           # uji kestabilan dengan beberapa seed
└── requirements.txt
```

## Library dan Tools yang Dibutuhkan

### Tools yang perlu diinstal manual

| Tool | Keterangan |
|---|---|
| **Python 3** | Dikembangkan dengan Python 3.11. Saat instalasi di Windows, centang **"Add python.exe to PATH"**. Unduh di [python.org](https://www.python.org/downloads/). |
| **Git** | Untuk `git clone` repo ini. Unduh di [git-scm.com](https://git-scm.com/downloads). |
| **VS Code** (opsional) | Editor yang dipakai selama pengembangan, dengan ekstensi **Python** dari Microsoft. Bisa diganti editor lain. |

### Library Python (diinstal lewat pip)

| Library | Dipakai untuk |
|---|---|
| `opencv-python` | Membaca gambar, grayscale, median filter, binarisasi, kontur, konversi warna HSV |
| `numpy` | Perhitungan array dan statistik fitur |
| `scikit-learn` | KNN (`KNeighborsClassifier`), `StandardScaler`, akurasi, confusion matrix |
| `matplotlib` | Menampilkan dan menyimpan gambar hasil (preprocessing dan confusion matrix) |

Instal semuanya sekaligus dengan `pip install -r requirements.txt`, atau satu per satu:

```bash
pip install opencv-python numpy scikit-learn matplotlib
```

Catatan:

- `requirements.txt` dibuat dengan `pip freeze`, jadi berisi empat library di atas **beserta library pendukungnya** (misalnya `scipy` dan `joblib` yang dibutuhkan scikit-learn) lengkap dengan nomor versi.
- Jendela gambar `matplotlib` membutuhkan **Tkinter**, yang sudah ikut terpasang pada installer Python dari python.org di Windows.
- Modul bawaan Python yang dipakai (`pathlib`, `random`, `shutil`, `os`, `subprocess`, `sys`) tidak perlu diinstal.

## Cara Menjalankan di Laptop Lain

Prasyarat: Python dan Git sudah terpasang (lihat bagian di atas), serta koneksi internet untuk mengunduh library. Langkah berikut ditulis untuk Windows (Command Prompt).

```bash
git clone https://github.com/alifio25/Klasifikasi-buah-apel-KNN.git
cd Klasifikasi-buah-apel-KNN
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Hasil yang diharapkan: akurasi untuk k = 1, 3, 5 tercetak di terminal (**k = 1: 96,7%**), lalu jendela confusion matrix muncul dan gambarnya tersimpan di `hasil/confusion_matrix.png`. **Tutup jendela gambar** agar program selesai.

Jika `pip install -r requirements.txt` gagal karena versi library tidak cocok dengan versi Python, ganti isi `requirements.txt` dengan nama library saja tanpa nomor versi:

```
opencv-python
numpy
scikit-learn
matplotlib
```

### Menjalankan tiap tahap secara terpisah

```bash
python src\preprocessing.py   # menampilkan tahap preprocessing 5 varietas
python src\fitur.py           # mencetak nilai fitur satu contoh per varietas
python uji_seed.py            # uji 5 seed (lihat catatan di bawah)
```

### Membuat ulang data dari dataset asli (opsional)

1. Unduh dan ekstrak [Fruits-360 (100x100)](https://github.com/fruits-360/fruits-360-100x100).
2. Ubah `ROOT_DATASET` di `src/config.py` ke lokasi folder hasil ekstrak (yang berisi `Training` dan `Test`).
3. Jalankan `python src\siapkan_data.py`. Folder `data/latih` dan `data/uji` akan diisi ulang.

Catatan: `uji_seed.py` mengisi ulang folder `data/` dengan seed terakhir (2024). Setelah menjalankannya, kembalikan ke seed 42 dengan `python src\siapkan_data.py` agar hasilnya cocok dengan yang dilaporkan di atas.

## Lisensi dan Acuan

- Dataset: Fruits-360, lihat lisensi pada repositori aslinya.
- Jurnal acuan: Tristanti, N., Romadloni, N. T., & Sya'bani, N. H. (2025). Klasifikasi Citra Buah Menggunakan Algoritma K-Nearest Neighbour (KNN) dan Metode Euclidean Distance. *Journal of Artificial Intelligence and Digital Business (RIGGS)*, 4(3), 8306-8312.
