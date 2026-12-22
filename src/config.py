import os
from pathlib import Path

ROOT_DATASET = Path(r"C:\Users\User\Downloads\fruits-360-100x100-main\fruits-360-100x100-main")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# label : nama folder di dataset
JENIS = {
    "Golden": "Apple Golden 1",
    "Granny Smith": "Apple Granny Smith 1",
    "Pink Lady": "Apple Pink Lady 1",
    "Red Delicious": "Apple Red Delicious 1",
    "Red Yellow": "Apple Red Yellow 1",
}

JUMLAH_LATIH = 14
JUMLAH_UJI = 6
SEED = int(os.environ.get("SEED", 42))