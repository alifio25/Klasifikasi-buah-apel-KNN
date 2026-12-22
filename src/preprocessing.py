import numpy as np
import cv2

UKURAN = (100, 100)


def preprocess(path):
    bgr = cv2.imread(str(path))
    bgr = cv2.resize(bgr, UKURAN)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 3)
    _, mask = cv2.threshold(blur, 245, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, [max(kontur, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return bgr, gray, blur, mask


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from config import DATA_DIR, JENIS

    judul = ["Asli", "Grayscale", "Noise reduction", "Binarisasi"]
    fig, axes = plt.subplots(len(JENIS), 4, figsize=(8, 10))
    for i, label in enumerate(JENIS):
        path = sorted((DATA_DIR / "latih" / label).glob("*.jpg"))[0]
        bgr, gray, blur, mask = preprocess(path)
        tampil = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), gray, blur, mask]
        for j in range(4):
            axes[i, j].imshow(tampil[j], cmap="gray")
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(judul[j], fontsize=9)
        axes[i, 0].text(-0.1, 0.5, label, transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=9)
    plt.subplots_adjust(left=0.2)
    plt.savefig("hasil/preprocessing.png", dpi=150)
    plt.show()