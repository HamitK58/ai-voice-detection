"""
src/config.py
Proje Yapılandırma ve Parametre Tanımları (İP-1 ve İP-2)
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup
Görev Sorumlusu: Mustafa Polat (Veri Mühendisi)
"""

from pathlib import Path

# Proje Kök Dizini
BASE_DIR = Path(__file__).resolve().parent.parent

# Veri Seti Dizinleri (İP-2 Standart Dosya Hiyerarşisi)
DATASET_DIR = BASE_DIR / "dataset"
REAL_VOICES_DIR = DATASET_DIR / "real_voices"
FAKE_VOICES_DIR = DATASET_DIR / "fake_voices"
CORRUPTED_DIR = DATASET_DIR / "corrupted_quarantine"

# Desteklenen Ses Formatları (Gereksinimler: .wav ve .mp3)
SUPPORTED_EXTENSIONS = [".wav", ".mp3"]

# Ses Standartları
SAMPLE_RATE = 22050        # Standart Librosa örnekleme hızı (Hz)
TARGET_DURATION = 3.0       # Sabit hedef süre (sn)

# Sınıf Etiketleri
LABEL_REAL = 0              # Gerçek İnsan Sesi
LABEL_FAKE = 1              # Yapay Zeka / Klonlanmış Ses
LABEL_MAP = {
    LABEL_REAL: "Gerçek Ses",
    LABEL_FAKE: "Yapay Ses"
}

# Bir Sonraki Aşama (İP-3) Hazırlık Parametreleri
BATCH_SIZE = 32             # RAM/CPU sınırları için batch okuma boyutu
