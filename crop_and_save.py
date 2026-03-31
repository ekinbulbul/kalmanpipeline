"""
crop_and_save.py

Kullanım:
    python crop_and_save.py --image resim.png --coords "100,200,50,80" "160,205,45,75"
    python crop_and_save.py --image resim.png --file koordinat_listesi.txt
    python crop_and_save.py --image resim.png --interactive

Koordinat formatı: x,y,w,h (sol üst köşe + genişlik + yükseklik)

Çıktı:
    output/crop_1.png, crop_2.png, ...
    output/koordinatlar.txt
"""

import cv2
import numpy as np
import argparse
import os
import sys
from pathlib import Path


def parse_coord(coord_str: str):
    """
    "100,200,50,80" → (100, 200, 50, 80)
    "100 200 50 80" → (100, 200, 50, 80)
    """
    parts = coord_str.replace(",", " ").split()
    if len(parts) != 4:
        raise ValueError(f"Geçersiz koordinat: {coord_str}  (beklenen: x,y,w,h)")
    return tuple(int(p) for p in parts)


def crop_and_save(
    image_path: str,
    coords: list,           # [(x,y,w,h), ...]
    output_dir: str = "output",
    prefix: str = "crop",
):
    """
    Görüntüyü verilen koordinatlardan cropla.
    Her crop'u kaydet, koordinatlar.txt oluştur.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"HATA: Görüntü okunamadı: {image_path}")
        sys.exit(1)

    h_img, w_img = img.shape[:2]
    print(f"Görüntü: {image_path}  ({w_img}×{h_img})")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    saved = []
    for i, (x, y, w, h) in enumerate(coords, start=1):
        # Görüntü sınırları içinde mi kontrol et
        x2 = x + w
        y2 = y + h
        if x < 0 or y < 0 or x2 > w_img or y2 > h_img:
            print(f"  UYARI: crop_{i} görüntü dışına taşıyor — kırpılıyor")
            x  = max(0, x)
            y  = max(0, y)
            x2 = min(w_img, x2)
            y2 = min(h_img, y2)
            w  = x2 - x
            h  = y2 - y

        crop = img[y:y2, x:x2]
        filename = f"{prefix}_{i}.png"
        out_path = os.path.join(output_dir, filename)
        cv2.imwrite(out_path, crop)
        saved.append((filename, x, y, w, h))
        print(f"  Kaydedildi: {filename}  ({x},{y}) {w}×{h}")

    # koordinatlar.txt yaz
    txt_path = os.path.join(output_dir, "koordinatlar.txt")
    with open(txt_path, "w") as f:
        f.write("# dosya_adi   x     y     w     h\n")
        for filename, x, y, w, h in saved:
            f.write(f"{filename:<20} {x:<6} {y:<6} {w:<6} {h}\n")

    print(f"\nKoordinat dosyası: {txt_path}")
    print(f"Toplam {len(saved)} crop kaydedildi → {output_dir}/")
    return saved


def interactive_mode(image_path: str, output_dir: str, prefix: str):
    """
    Mouse ile görüntü üzerinde ROI seç, her seçimde crop kaydet.
    Sol tık sürükle → ROI seç → Enter veya Space → kaydet
    ESC → çık
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"HATA: Görüntü okunamadı: {image_path}")
        sys.exit(1)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    coords = []
    crop_idx = [1]

    print("Interaktif mod:")
    print("  Mouse ile alan seç → Enter/Space → kaydet")
    print("  'u' tuşu → son crop'u geri al")
    print("  ESC veya 'q' → bitir ve txt kaydet")

    display = img.copy()

    while True:
        cv2.imshow("Crop Sec - ESC=bitir  Enter=kaydet", display)

        roi = cv2.selectROI(
            "Crop Sec - ESC=bitir  Enter=kaydet",
            display,
            fromCenter=False,
            showCrosshair=True,
        )

        x, y, w, h = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])

        if w == 0 or h == 0:
            # Boş seçim → çık
            break

        # Crop kaydet
        crop = img[y:y+h, x:x+w]
        filename = f"{prefix}_{crop_idx[0]}.png"
        out_path = os.path.join(output_dir, filename)
        cv2.imwrite(out_path, crop)
        coords.append((filename, x, y, w, h))
        print(f"  Kaydedildi: {filename}  ({x},{y}) {w}×{h}")

        # Seçilen alanı görüntü üzerine çiz
        cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 100), 2)
        cv2.putText(
            display, f"#{crop_idx[0]}",
            (x + 4, y + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 1
        )
        crop_idx[0] += 1

    cv2.destroyAllWindows()

    if not coords:
        print("Hiç crop seçilmedi.")
        return []

    # koordinatlar.txt yaz
    txt_path = os.path.join(output_dir, "koordinatlar.txt")
    with open(txt_path, "w") as f:
        f.write("# dosya_adi   x     y     w     h\n")
        for filename, x, y, w, h in coords:
            f.write(f"{filename:<20} {x:<6} {y:<6} {w:<6} {h}\n")

    print(f"\nKoordinat dosyası: {txt_path}")
    print(f"Toplam {len(coords)} crop kaydedildi → {output_dir}/")
    return coords


def main():
    parser = argparse.ArgumentParser(
        description="Görüntüyü koordinatlara göre cropla, koordinatlar.txt oluştur"
    )
    parser.add_argument(
        "--image", required=True,
        help="Kaynak görüntü"
    )
    parser.add_argument(
        "--coords", nargs="+", default=None,
        help='Koordinatlar: "x,y,w,h" formatında boşlukla ayırarak ver\n'
             'Örnek: --coords "100,200,50,80" "160,205,45,75"'
    )
    parser.add_argument(
        "--file", default=None,
        help="Koordinatları dosyadan oku — her satırda x,y,w,h"
    )
    parser.add_argument(
        "--interactive", action="store_true",
        help="Mouse ile interaktif seçim modu"
    )
    parser.add_argument(
        "--output", default="output",
        help="Çıktı klasörü (varsayılan: output)"
    )
    parser.add_argument(
        "--prefix", default="crop",
        help="Dosya adı öneki (varsayılan: crop)"
    )
    args = parser.parse_args()

    print("=" * 55)
    print("Crop & Koordinat Kaydedici")
    print("=" * 55)

    if args.interactive:
        interactive_mode(args.image, args.output, args.prefix)

    elif args.file:
        # Koordinat listesini dosyadan oku
        coords = []
        with open(args.file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    coords.append(parse_coord(line))
                except ValueError as e:
                    print(f"  UYARI: {e}")
        if not coords:
            print("HATA: Koordinat dosyasında geçerli satır bulunamadı.")
            sys.exit(1)
        crop_and_save(args.image, coords, args.output, args.prefix)

    elif args.coords:
        coords = []
        for c in args.coords:
            try:
                coords.append(parse_coord(c))
            except ValueError as e:
                print(f"  UYARI: {e}")
        if not coords:
            print("HATA: Geçerli koordinat bulunamadı.")
            sys.exit(1)
        crop_and_save(args.image, coords, args.output, args.prefix)

    else:
        parser.print_help()
        print("\nHATA: --coords, --file veya --interactive seçeneklerinden birini ver.")
        sys.exit(1)

    print("\nTamamlandı.")
    print("=" * 55)


if __name__ == "__main__":
    main()
