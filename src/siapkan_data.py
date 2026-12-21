import random
import shutil

from config import ROOT_DATASET, DATA_DIR, JENIS, JUMLAH_LATIH, JUMLAH_UJI, SEED


def salin(split_dataset, split_tujuan, jumlah):
    for label, folder in JENIS.items():
        gambar = sorted((ROOT_DATASET / split_dataset / folder).glob("*.jpg"))
        pilihan = random.sample(gambar, jumlah)
        tujuan = DATA_DIR / split_tujuan / label
        tujuan.mkdir(parents=True, exist_ok=True)
        for g in pilihan:
            shutil.copy(g, tujuan / g.name)
        print(f"{split_tujuan:6} {label:15} {len(pilihan)} gambar")


random.seed(SEED)
for split in ["latih", "uji"]:
    shutil.rmtree(DATA_DIR / split, ignore_errors=True)

salin("Training", "latih", JUMLAH_LATIH)
salin("Test", "uji", JUMLAH_UJI)