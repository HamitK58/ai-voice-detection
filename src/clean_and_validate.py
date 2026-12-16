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
    REAL_ANIMALS_DIR,
    FAKE_ANIMALS_DIR,
    CORRUPTED_DIR,
    SUPPORTED_EXTENSIONS,
    SAMPLE_RATE
)
from src.feature_extractor import load_audio_any_format, compute_rms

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
        REAL_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)
        FAKE_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)

    def validate_file(self, file_path: Path) -> Tuple[bool, str]:
        """
        Tek bir ses dosyasının standartlara uygunluğunu ve okunabilirliğini test eder (.wav, .mp3, .m4a, .flac, .ogg vb.).
        Döndürür: (gecerli_mi, aciklama)
        """
        # 1. Uzantı kontrolü
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False, f"Desteklenmeyen dosya formatı: {file_path.suffix}"

        # 2. Boyut kontrolü (Sıfır baytlık veya aşırı küçük bozuk dosyalar)
        try:
            size_bytes = file_path.stat().st_size
            if size_bytes < 1024:  # 1 KB'tan küçükse header veya veri bozuktur
                return False, f"Geçersiz veya aşırı küçük dosya boyutu ({size_bytes} bayt)"
        except Exception as e:
            return False, f"Dosya boyutu okunamadı: {e}"

        # 3. Ses başlığı, kod çözme (Decode) ve sessizlik kontrolü
        try:
            info = sf.info(str(file_path))
            if info.frames == 0 or info.samplerate <= 0:
                return False, "Sıfır kare veya geçersiz örnekleme frekansı"
            if info.duration < 0.25:
                return False, f"Aşırı kısa ses kaydı ({info.duration:.2f} sn)"
            data, _ = sf.read(str(file_path), frames=min(info.frames, info.samplerate * 3), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            rms = float((data ** 2).mean() ** 0.5) if len(data) else 0.0
            if rms < 1e-4:
                return False, f"Tamamen sessiz / boş ses kaydı (RMS={rms:.6f})"
        except Exception as sf_err:
            try:
                y, sr = load_audio_any_format(file_path, sr=SAMPLE_RATE)
                if len(y) < int(sr * 0.25):
                    return False, f"Aşırı kısa veya boş ses verisi ({len(y)/sr:.2f} sn)"
                rms = compute_rms(y)
                if rms < 1e-4:
                    return False, f"Tamamen sessiz / boş ses kaydı (RMS={rms:.6f})"
            except Exception as dec_err:
                return False, f"Ses dosyası çözümlenemedi: {sf_err} | {dec_err}"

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

        real_report = self.clean_category(REAL_VOICES_DIR, "real_human")
        fake_report = self.clean_category(FAKE_VOICES_DIR, "fake_human")
        real_anim_report = self.clean_category(REAL_ANIMALS_DIR, "real_animal")
        fake_anim_report = self.clean_category(FAKE_ANIMALS_DIR, "fake_animal")

        total_real = real_report["valid_count"] + real_anim_report["valid_count"]
        total_fake = fake_report["valid_count"] + fake_anim_report["valid_count"]
        total_valid = total_real + total_fake
        total_corrupted = (
            real_report["corrupted_count"]
            + fake_report["corrupted_count"]
            + real_anim_report["corrupted_count"]
            + fake_anim_report["corrupted_count"]
        )

        # Homojenlik / Sınıf dengesi kontrolü
        balance_ratio = 0.0
        if total_valid > 0:
            min_count = min(total_real, total_fake)
            max_count = max(total_real, total_fake)
            balance_ratio = (min_count / max_count) * 100 if max_count > 0 else 0.0

        print(f"[+] Gerçek İnsan Sesleri (real_voices)   : {real_report['valid_count']} geçerli dosya")
        print(f"[+] Yapay İnsan Sesleri  (fake_voices)   : {fake_report['valid_count']} geçerli dosya")
        print(f"[+] Gerçek Hayvan Sesleri (real_animals) : {real_anim_report['valid_count']} geçerli dosya")
        print(f"[+] Yapay Hayvan Sesleri  (fake_animals) : {fake_anim_report['valid_count']} geçerli dosya")
        print(f"[!] Karantinaya Alınan Bozuk Ses         : {total_corrupted} dosya (Dizin: {CORRUPTED_DIR.name})")
        print(f"[*] Toplam Kullanılabilir Veri           : {total_valid} dosya (Gerçek: {total_real} | Yapay: {total_fake})")
        print(f"[*] Veri Seti Denge Oranı                : %{balance_ratio:.1f}")

        if balance_ratio >= 70.0 and total_valid > 0:
            print("[OK] Veri seti homojen dağılmış kabul edildi (Gerçek ve Yapay ses sayıları dengeli).")
        elif total_valid > 0:
            print("[!] UYARI: Veri setinde sınıf dengesizliği mevcut.")
        else:
            print("[!] UYARI: Dizinlerde henüz geçerli ses dosyası bulunamadı.")

        print("=" * 65)

        return {
            "real_valid": total_real,
            "fake_valid": total_fake,
            "real_human_valid": real_report["valid_count"],
            "fake_human_valid": fake_report["valid_count"],
            "real_animal_valid": real_anim_report["valid_count"],
            "fake_animal_valid": fake_anim_report["valid_count"],
            "corrupted_count": total_corrupted,
            "total_corrupted": total_corrupted,
            "total_valid": total_valid,
            "balance_ratio": round(balance_ratio, 2),
            "is_balanced": balance_ratio >= 70.0
        }


if __name__ == "__main__":
    validator = DatasetValidator(quarantine_invalid=True)
    validator.run_cleaning_and_audit()
