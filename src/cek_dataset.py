from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.image import imread

root = Path(r"C:\Users\User\Downloads\fruits-360-100x100-main\fruits-360-100x100-main")
kandidat = ["Apple Golden 1", "Apple Granny Smith 1", "Apple Red 1", "Apple Red Delicious 1",
            "Apple Pink Lady 1", "Apple Crimson Snow 1", "Apple Braeburn 1", "Apple Red Yellow 1"]

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, nama in zip(axes.flat, kandidat):
    gambar = sorted((root / "Training" / nama).glob("*.jpg"))[0]
    ax.imshow(imread(gambar))
    ax.set_title(nama, fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.savefig("hasil/kandidat.png")
plt.show()