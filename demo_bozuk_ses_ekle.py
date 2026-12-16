"""
demo_bozuk_ses_ekle.py
Hocaya Sunum ve Canlı Demo Aracı
Veri setine kasıtlı olarak farklı türlerde bozuk/hatalı dosyalar ekler.
Böylece clean_and_validate.py modülünün bu dosyaları nasıl yakalayıp
dataset/corrupted_quarantine/ klasörüne izole ettiği hocaya canlı olarak gösterilebilir.
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REAL_DIR = BASE_DIR / "dataset" / "real_voices"
FAKE_DIR = BASE_DIR / "dataset" / "fake_voices"


def create_corrupted_demo_files():
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    FAKE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("      HOCAYA SUNUM İÇİN BOZUK SES DOSYALARI OLUŞTURULUYOR")
    print("=" * 65)

    # 1. Sıfır baytlık tamamen boş dosya
    f1 = REAL_DIR / "demo_bozuk_1_bos_dosya.wav"
    with open(f1, "wb") as f:
        pass  # 0 bayt
    print(f"[+] 1. Bozuk Dosya Eklendi : {f1.name} (0 baytlık boş dosya)")

    # 2. Header'ı bozuk, ses sinyali içermeyen dosya
    f2 = FAKE_DIR / "demo_bozuk_2_gecersiz_header.wav"
    with open(f2, "wb") as f:
        f.write(b"RIFF\x00\x00\x00\x00WAVEfmt \x00\x00\x00\x00BU BIR BOZUK SES DOSYASIDIR")
    print(f"[+] 2. Bozuk Dosya Eklendi : {f2.name} (Bozuk ses başlığı/header)")

    # 3. Yanlış formatta / metin tabanlı hatalı dosya
    f3 = REAL_DIR / "demo_bozuk_3_yanlis_format.txt"
    with open(f3, "w", encoding="utf-8") as f:
        f.write("Bu bir ses dosyası değil, metin dosyasıdır.")
    print(f"[+] 3. Bozuk Dosya Eklendi : {f3.name} (Standart dışı dosya formatı)")

    print("=" * 65)
    print("  [OK] 3 adet bozuk demo dosyası veri setine başarıyla yerleştirildi!")
    print("\n  >>> ŞİMDİ HOCAYA SUNUM İÇİN ŞU KOMUTU ÇALIŞTIRIN: <<<")
    print("      python src/clean_and_validate.py")
    print("      (veya doğrudan: python main.py)")
    print("=" * 65)


if __name__ == "__main__":
    create_corrupted_demo_files()
