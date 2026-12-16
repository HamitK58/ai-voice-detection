"""
src/config.py
Proje Yapılandırma ve Parametre Tanımları
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup
"""

from pathlib import Path

# Proje Kök Dizini
BASE_DIR = Path(__file__).resolve().parent.parent

# Veri Seti Dizinleri
DATASET_DIR = BASE_DIR / "dataset"
REAL_VOICES_DIR = DATASET_DIR / "real_voices"       # Gerçek İnsan Sesleri (normal + tonu değişmiş + mikrofon)
FAKE_VOICES_DIR = DATASET_DIR / "fake_voices"       # Yapay İnsan Sesleri (TTS / Deepfake)
REAL_ANIMALS_DIR = DATASET_DIR / "real_animals"     # Gerçek Hayvan / Doğa Sesleri (kedi, köpek, kuş vb.)
FAKE_ANIMALS_DIR = DATASET_DIR / "fake_animals"     # Yapay Hayvan / Doğa Sesleri (AI üretimi)
CORRUPTED_DIR = DATASET_DIR / "corrupted_quarantine"
MODELS_DIR = BASE_DIR / "models"

# Desteklenen Ses Formatları (WAV, MP3, FLAC, OGG + FFmpeg ile M4A, AAC, OPUS, WEBM, MP4, WMA)
SUPPORTED_EXTENSIONS = [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm", ".mp4", ".wma"]

# Ses İşleme (Audio Processing) Parametreleri
SAMPLE_RATE = 22050         # Standart Librosa örnekleme hızı (Hz)
TARGET_DURATION = 3.0       # Saniye bazında analiz penceresi uzunluğu
TRIM_TOP_DB = 25            # Başlangıç/bitiş sessizlik kırpma eşiği (dB)
MIN_RMS_THRESHOLD = 0.0015  # Sessiz / boş mikrofon kaydı eşiği
N_MFCC = 20                 # Çıkarılacak MFCC katsayısı sayısı
N_FFT = 2048                # Hızlı Fourier Dönüşümü pencere boyutu
HOP_LENGTH = 512            # Çerçeveler arası kaydırma miktarı

# Donanım Sınırları ve Veri Okuma (Batch Processing - İP-3)
BATCH_SIZE = 32             # RAM/CPU sınırları gözetilerek batch okuma büyüklüğü
NUM_WORKERS = 4             # Paralel veri işleme iş parçacığı sayısı

# Sınıflandırma ve Model Parametreleri (İP-5, İP-6)
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 300          # Random Forest karar ağacı sayısı (geniş veri seti için güçlendirildi)
MAX_DEPTH = 25              # Overfitting engelleme amacıyla derinlik sınırı
MIN_SAMPLES_SPLIT = 3

# Sınıf Etiketleri
LABEL_REAL = 0              # Gerçek Ses
LABEL_FAKE = 1              # Yapay / Sentetik Ses
LABEL_MAP = {
    LABEL_REAL: "Gerçek Ses",
    LABEL_FAKE: "Yapay Ses"
}

# Ses Kaynağı Türü (İnsan Sesi vs Hayvan/Doğa Sesi)
SOURCE_HUMAN = 0
SOURCE_NON_HUMAN = 1
SOURCE_MAP = {
    SOURCE_HUMAN: "human",
    SOURCE_NON_HUMAN: "animal"
}

# Model Kayıt Yolları (3 Aşamalı Hiyerarşik Mimari: Kaynak + İnsan + Hayvan)
SAVED_MODEL_PATH = MODELS_DIR / "random_forest_voice_model.joblib"       # İnsan Sesi: Gerçek vs Yapay
SAVED_ANIMAL_MODEL_PATH = MODELS_DIR / "animal_voice_model.joblib"       # Hayvan Sesi: Gerçek vs Yapay
SAVED_ANIMAL_SCALER_PATH = MODELS_DIR / "animal_scaler.joblib"
SAVED_SOURCE_MODEL_PATH = MODELS_DIR / "audio_source_model.joblib"       # Kaynak: İnsan vs Hayvan
SAVED_SOURCE_SCALER_PATH = MODELS_DIR / "source_scaler.joblib"
SAVED_SCALER_PATH = MODELS_DIR / "scaler.joblib"
SAVED_META_PATH = MODELS_DIR / "model_meta.json"
