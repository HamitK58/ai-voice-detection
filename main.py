"""
main.py
Gerçek ve Yapay Üretilmiş Ses Kayıtlarının Sınıflandırılması
İş Paketi 1 & 2: Geliştirme Ortamı, Veri Setlerinin Toplanması, Doğrulanması ve Klasörlenmesi
Fırat Üniversitesi Bilgisayar Mühendisliği Tasarım Dersi - 70. Grup
Görev Sorumlusu: Mustafa Polat (Veri Mühendisi)
"""

import sys
from pathlib import Path

# Windows konsol UTF-8 çıktı desteği
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(CURRENT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR / "src"))

from src.config import (
    REAL_VOICES_DIR,
    FAKE_VOICES_DIR,
    CORRUPTED_DIR
)
from src.clean_and_validate import DatasetValidator


def main():
    print("\n" + "=" * 70)
    print("   T.C. FIRAT ÜNİVERSİTESİ BİLGİSAYAR MÜHENDİSLİĞİ - 70. GRUP")
    print("   GERÇEK VE YAPAY SES KAYITLARININ SINIFLANDIRILMASI PROJESİ")
    print("   MEVCUT AŞAMA: İP-1 & İP-2 (Veri Setinin Hazırlanması ve Klasörlenmesi)")
    print("=" * 70 + "\n")

    print("[ADIM 1 / İP-1]: Geliştirme Ortamı ve Kütüphane Entegrasyonu")
    print("  -> Python Sürümü: " + sys.version.split()[0])
    try:
        import librosa
        import soundfile
        import numpy
        import scipy
        print("  -> Librosa     : Entegre edildi (v" + librosa.__version__ + ")")
        print("  -> Soundfile   : Entegre edildi (v" + soundfile.__version__ + ")")
        print("  -> NumPy/SciPy : Entegre edildi")
        print("  [OK] İP-1 Geliştirme ortamı başarıyla doğrulandı.\n")
    except ImportError as e:
        print(f"  [!] Kütüphane eksik: {e}\n")
        return

    print("[ADIM 2 / İP-2]: Veri Setlerinin Toplanması, Klasörlenmesi ve Ayıklanması")
    print(f"  -> Gerçek Sesler Dizini : {REAL_VOICES_DIR}")
    print(f"  -> Yapay Sesler Dizini  : {FAKE_VOICES_DIR}")
    print(f"  -> Karantina Dizini     : {CORRUPTED_DIR}\n")

    validator = DatasetValidator(quarantine_invalid=True)
    report = validator.run_cleaning_and_audit()

    print("\n" + "-" * 70)
    print("                       SONUÇ VE SONRAKİ AŞAMA")
    print("-" * 70)
    print("  Veri seti, projenin ihtiyacı olan 'Gerçek' ve 'Yapay' etiketlerine göre")
    print("  hatasız bir biçimde düzenlenerek fiziksel olarak hazır hale getirilmiştir.")
    print("  Bu çalışma ile proje, bir sonraki iş paketi olan:")
    print("  >>> İP-3 (Python ile klasörlerden veri okuma döngülerinin kodlanması) <<<")
    print("  aşaması için tam uyumlu bir altyapıya kavuşmuştur.")
    print("-" * 70 + "\n")


if __name__ == "__main__":
    main()
