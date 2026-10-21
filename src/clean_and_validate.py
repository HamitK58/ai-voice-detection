"""
src/clean_and_validate.py
İş Paketi 2 (İP-2): Veri Setlerinin Toplanması, İncelenmesi, Bozuk Dosyaların Ayıklanması ve Klasörlenmesi
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup
Görev Sorumlusu: Mustafa Polat (Veri Mühendisi)
"""

import sys
import shutil
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import soundfile as sf
import librosa

# Dizin yollarını sys.path'e ekle
_SRC_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SRC_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from src.config import (
    REAL_VOICES_DIR,
    FAKE_VOICES_DIR,
    CORRUPTED_DIR,
    SUPPORTED_EXTENSIONS
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DataCleaner")


class DatasetValidator:
    """
    Kaggle ve açık kaynaklardan temin edilen ses verilerini inceler,
    bozuk, okunamayan veya standart dışı sesleri ayıklar (karantinaya taşır),
    ve sınıfların homojen (dengeli) dağılımını denetler.
    """

    def __init__(self, quarantine_invalid: bool = True):
        self.quarantine_invalid = quarantine_invalid
        CORRUPTED_DIR.mkdir(parents=True, exist_ok=True)
        REAL_VOICES_DIR.mkdir(parents=True, exist_ok=True)
        FAKE_VOICES_DIR.mkdir(parents=True, exist_ok=True)

    def validate_file(self, file_path: Path) -> Tuple[bool, str]:
        """
        Tek bir ses dosyasının .wav/.mp3 standartlarına uygunluğunu ve okunabilirliğini test eder.
        Döndürür: (gecerli_mi, aciklama)
        """
        # 1. Uzantı kontrolü
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False, f"Desteklenmeyen dosya formatı: {file_path.suffix} (Yalnızca .wav ve .mp3 kabul edilir)"

        # 2. Boyut kontrolü (Sıfır baytlık veya aşırı küçük bozuk dosyalar)
        try:
            size_bytes = file_path.stat().st_size
            if size_bytes < 1024:  # 1 KB'tan küçükse header veya veri bozuktur
                return False, f"Geçersiz veya aşırı küçük dosya boyutu ({size_bytes} bayt)"
        except Exception as e:
            return False, f"Dosya boyutu okunamadı: {e}"

        # 3. Ses başlığı ve kod çözme (Decode) kontrolü
        try:
            info = sf.info(str(file_path))
            if info.frames == 0 or info.samplerate <= 0:
                return False, "Sıfır kare veya geçersiz örnekleme frekansı"
            if info.duration < 0.2:
                return False, f"Aşırı kısa ses kaydı ({info.duration:.2f} sn)"
        except Exception as sf_err:
            try:
                y, sr = librosa.load(str(file_path), sr=None, duration=0.5)
                if len(y) == 0:
                    return False, f"Ses verisi boş: {sf_err}"
            except Exception as lib_err:
                return False, f"Ses dosyası çözümlenemedi: {sf_err} | {lib_err}"

        return True, "Geçerli"

    def clean_category(self, category_dir: Path, category_name: str) -> Dict[str, any]:
        """Belirtilen kategorideki (real_voices veya fake_voices) tüm sesleri denetler."""
        valid_files: List[Path] = []
        corrupted_files: List[Tuple[Path, str]] = []

        if not category_dir.exists():
            return {"valid_count": 0, "corrupted_count": 0, "valid_files": [], "corrupted_files": []}

        all_files = [p for p in category_dir.rglob("*") if p.is_file()]

        for file_path in all_files:
            is_valid, reason = self.validate_file(file_path)
            if is_valid:
                valid_files.append(file_path)
            else:
                corrupted_files.append((file_path, reason))
                print(f"\n  [!] BOZUK DOSYA TESPİT EDİLDİ: {file_path.name}")
                print(f"      -> Hata Nedeni : {reason}")
                if self.quarantine_invalid:
                    target_quarantine = CORRUPTED_DIR / f"{category_name}_{file_path.name}"
                    try:
                        shutil.move(str(file_path), str(target_quarantine))
                        print(f"      -> İşlem       : Karantinaya taşındı -> dataset/corrupted_quarantine/{target_quarantine.name}")
                    except Exception as move_err:
                        print(f"      -> İşlem       : Karantinaya taşıma başarısız ({move_err})")

        return {
            "valid_count": len(valid_files),
            "corrupted_count": len(corrupted_files),
            "valid_files": valid_files,
            "corrupted_files": corrupted_files
        }

    def run_cleaning_and_audit(self) -> Dict[str, any]:
        """Tüm veri setini tarar, temizler ve haftalık ilerleme raporuna uygun döküm üretir."""
        print("=" * 65)
        print("   70. GRUP SES VERİ SETİ DOĞRULAMA VE TEMİZLEME MODÜLÜ (İP-2)")
        print("   Sorumlu: Mustafa Polat (Veri Mühendisi)")
        print("=" * 65)

        real_report = self.clean_category(REAL_VOICES_DIR, "real")
        fake_report = self.clean_category(FAKE_VOICES_DIR, "fake")

        total_valid = real_report["valid_count"] + fake_report["valid_count"]
        total_corrupted = real_report["corrupted_count"] + fake_report["corrupted_count"]

        # Homojenlik / Sınıf dengesi kontrolü
        balance_ratio = 0.0
        if total_valid > 0:
            min_count = min(real_report["valid_count"], fake_report["valid_count"])
            max_count = max(real_report["valid_count"], fake_report["valid_count"])
            balance_ratio = (min_count / max_count) * 100 if max_count > 0 else 0.0

        print(f"[+] Gerçek Sesler (Real Voices)  : {real_report['valid_count']} geçerli dosya")
        print(f"[+] Yapay Sesler (Fake Voices)   : {fake_report['valid_count']} geçerli dosya")
        print(f"[!] Karantinaya Alınan Bozuk Ses : {total_corrupted} dosya (Dizin: {CORRUPTED_DIR.name})")
        print(f"[*] Toplam Kullanılabilir Veri   : {total_valid} dosya")
        print(f"[*] Veri Seti Denge Oranı        : %{balance_ratio:.1f}")

        if balance_ratio >= 70.0 and total_valid > 0:
            print("[OK] Veri seti homojen dağılmış kabul edildi (Gerçek ve Yapay ses sayıları dengeli).")
        elif total_valid > 0:
            print("[!] UYARI: Veri setinde sınıf dengesizliği mevcut. Kaggle veri setiyle dengelenmeli.")
        else:
            print("[!] UYARI: Dizinlerde henüz geçerli ses dosyası bulunamadı.")

        print("=" * 65)

        return {
            "real_valid": real_report["valid_count"],
            "fake_valid": fake_report["valid_count"],
            "total_valid": total_valid,
            "total_corrupted": total_corrupted,
            "balance_ratio": balance_ratio,
            "is_balanced": balance_ratio >= 70.0
        }


if __name__ == "__main__":
    validator = DatasetValidator(quarantine_invalid=True)
    validator.run_cleaning_and_audit()
