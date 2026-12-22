import cv2
import numpy as np

from preprocessing import preprocess


def ekstrak_fitur(path):
    bgr, gray, blur, mask = preprocess(path)
    inti = cv2.erode(mask, np.ones((3, 3), np.uint8))

    # fitur warna rata-rata dan sebaran (RGB)
    piksel = bgr[inti > 0].astype(float)  # tiap baris: B, G, R
    rata = piksel.mean(axis=0)[::-1]      # dibalik jadi R, G, B
    sebar = piksel.std(axis=0)[::-1]

    # fitur komposisi warna (HSV): proporsi piksel merah, kuning, hijau
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[inti > 0]
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    valid = (sat >= 40) & (val >= 40)  # abaikan piksel pucat/gelap (hue tidak andal)
    merah = valid & ((hue < 10) | (hue >= 170))
    kuning = valid & (hue >= 10) & (hue < 35)
    hijau = valid & (hue >= 35) & (hue < 85)
    proporsi = [merah.mean(), kuning.mean(), hijau.mean()]

    x, y, w, h = cv2.boundingRect(mask)
    return np.concatenate([rata, sebar, proporsi, [w / h]])


if __name__ == "__main__":
    from config import DATA_DIR, JENIS

    np.set_printoptions(precision=2, suppress=True)
    print("Fitur: R, G, B | sebar R, G, B | %merah, %kuning, %hijau | rasio w/h")
    for label in JENIS:
        path = sorted((DATA_DIR / "latih" / label).glob("*.jpg"))[0]
        print(f"{label:15}", ekstrak_fitur(path))