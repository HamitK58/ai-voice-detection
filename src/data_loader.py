"""
src/data_loader.py
İş Paketi 3 (İP-3): Python ile klasörlerden veri okuma (I/O) döngülerinin kodlanması.
Gereksinim: Donanım (CPU/RAM) sınırları gözetilerek batch bazlı bellek-dostu okuma işlemleri.
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup (Görev Sorumlusu: Mustafa Polat)
"""

import sys
import math
import random
from pathlib import Path
from typing import Generator, List, Tuple, Dict, Optional
import numpy as np
import soundfile as sf
import librosa
from sklearn.model_selection import train_test_split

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
    SAMPLE_RATE,
    TARGET_DURATION,
    BATCH_SIZE,
    LABEL_REAL,
    LABEL_FAKE,
    SOURCE_HUMAN,
    SOURCE_NON_HUMAN,
    SUPPORTED_EXTENSIONS,
    RANDOM_STATE
)
from src.feature_extractor import preprocess_audio, load_audio_any_format


class AudioSample:
    """Tek bir ses örneğinin metadata, gerçek/yapay etiketi ve insan/hayvan kaynak bilgisini tutar."""
    def __init__(self, file_path: Path, label: int, source_type: int = SOURCE_HUMAN):
        self.file_path = file_path
        self.label = label
        self.source_type = source_type
        if source_type == SOURCE_NON_HUMAN:
            self.label_name = "Gerçek Ses" if label == LABEL_REAL else "Yapay Ses"
        else:
            self.label_name = "Gerçek İnsan Sesi" if label == LABEL_REAL else "Yapay İnsan Sesi"

    def load_audio(self, sr: int = SAMPLE_RATE, duration: Optional[float] = TARGET_DURATION) -> Tuple[np.ndarray, int]:
        """
        Ses dosyasını (WAV, MP3, M4A, FLAC, OGG vb.) diskten okur.
        Sessizlik kırpma (trim), RMS normalizasyonu ve sabit süreye standardizasyon uygular.
        """
        audio, _ = load_audio_any_format(self.file_path, sr=sr)

        # Eğitim ve tahmin için birebir aynı standart ön-işleme (trim + RMS normalize + padding/cropping)
        audio = preprocess_audio(
            audio,
            sr=sr,
            trim_silence=True,
            normalize=True,
            target_duration=duration
        )
        return audio, sr


class VoiceDatasetLoader:
    """
    4 klasörden (real_voices, fake_voices, real_animals, fake_animals) ses verilerini tarar,
    etiketler ve donanım sınırları dahilinde batch bazlı (generator) okuma akışını sağlar.
    """

    def __init__(
        self,
        real_dir: Path = REAL_VOICES_DIR,
        fake_dir: Path = FAKE_VOICES_DIR,
        real_animals_dir: Path = REAL_ANIMALS_DIR,
        fake_animals_dir: Path = FAKE_ANIMALS_DIR
    ):
        self.real_dir = real_dir
        self.fake_dir = fake_dir
        self.real_animals_dir = real_animals_dir
        self.fake_animals_dir = fake_animals_dir
        self.samples: List[AudioSample] = []
        self._scan_directories()

    def _scan_directories(self) -> None:
        """Gerçek/yapay insan ve hayvan ses klasörlerini tarayıp ses listesini hazırlar."""
        self.samples.clear()

        folder_specs = [
            (self.real_dir, LABEL_REAL, SOURCE_HUMAN),
            (self.fake_dir, LABEL_FAKE, SOURCE_HUMAN),
            (self.real_animals_dir, LABEL_REAL, SOURCE_NON_HUMAN),
            (self.fake_animals_dir, LABEL_FAKE, SOURCE_NON_HUMAN),
        ]

        for folder, lbl, src_type in folder_specs:
            if folder.exists():
                for p in folder.rglob("*"):
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                        self.samples.append(AudioSample(p, lbl, src_type))

        # Veri sıralamasını karıştır (Shuffle)
        random.seed(RANDOM_STATE)
        random.shuffle(self.samples)

    def get_summary(self) -> Dict[str, int]:
        """Taranan verilerin özet sayılarını döndürür."""
        real_human = sum(1 for s in self.samples if s.label == LABEL_REAL and s.source_type == SOURCE_HUMAN)
        fake_human = sum(1 for s in self.samples if s.label == LABEL_FAKE and s.source_type == SOURCE_HUMAN)
        real_animal = sum(1 for s in self.samples if s.label == LABEL_REAL and s.source_type == SOURCE_NON_HUMAN)
        fake_animal = sum(1 for s in self.samples if s.label == LABEL_FAKE and s.source_type == SOURCE_NON_HUMAN)
        return {
            "total": len(self.samples),
            "real": real_human + real_animal,
            "fake": fake_human + fake_animal,
            "real_human": real_human,
            "fake_human": fake_human,
            "real_animal": real_animal,
            "fake_animal": fake_animal
        }

    def get_train_test_samples(self, test_size: float = 0.2, random_state: int = RANDOM_STATE) -> Tuple[List[AudioSample], List[AudioSample]]:
        """
        Veri setini eğitim ve test olarak hem gerçek/yapay hem insan/hayvan oranlarını koruyarak böler.
        Ayrıca gerçek hayvan (esc50_*) ile ondan sentezlenen yapay hayvan (ai_*) çiftlerini
        aynı split içinde tutarak veri sızıntısını (data leakage) %100 engeller!
        """
        if len(self.samples) < 2:
            return self.samples, []

        human_samples = [s for s in self.samples if s.source_type == SOURCE_HUMAN]
        animal_samples = [s for s in self.samples if s.source_type == SOURCE_NON_HUMAN]

        train_s: List[AudioSample] = []
        test_s: List[AudioSample] = []

        # 1. İnsan sesleri: Gerçek/Yapay oranını koruyarak stratified böl
        if len(human_samples) >= 2:
            h_labels = [s.label for s in human_samples]
            h_strat = h_labels if len(set(h_labels)) > 1 else None
            htr, hte = train_test_split(human_samples, test_size=test_size, random_state=random_state, stratify=h_strat)
            train_s.extend(htr)
            test_s.extend(hte)
        else:
            train_s.extend(human_samples)

        # 2. Hayvan sesleri: Kaynak ESC-50 kimliğine göre grup bazlı böl (sıfır veri sızıntısı!)
        if animal_samples:
            groups: Dict[str, List[AudioSample]] = {}
            for s in animal_samples:
                stem = s.file_path.stem
                for pref in ("esc50_", "ai_"):
                    if stem.startswith(pref):
                        stem = stem[len(pref):]
                        break
                groups.setdefault(stem, []).append(s)

            keys = sorted(groups.keys())
            rng = random.Random(random_state)
            rng.shuffle(keys)
            n_test_groups = max(1, int(round(len(keys) * test_size))) if len(keys) >= 2 else 0
            test_keys = set(keys[:n_test_groups])
            for k in keys:
                if k in test_keys:
                    test_s.extend(groups[k])
                else:
                    train_s.extend(groups[k])

        return train_s, test_s

    def batch_generator(self, samples_list: Optional[List[AudioSample]] = None,
                        batch_size: int = BATCH_SIZE) -> Generator[Tuple[List[np.ndarray], List[int], List[Path]], None, None]:
        """
        Bellek şişmesini (OOM - Out of Memory) önlemek için sesleri batch_size boyutunda
        parçalar halinde diskten okuyup döner (Generator I/O).
        """
        target_list = samples_list if samples_list is not None else self.samples
        total = len(target_list)

        for i in range(0, total, batch_size):
            batch_slice = target_list[i:i + batch_size]
            batch_audios: List[np.ndarray] = []
            batch_labels: List[int] = []
            batch_paths: List[Path] = []

            for sample in batch_slice:
                try:
                    audio, _ = sample.load_audio()
                    batch_audios.append(audio)
                    batch_labels.append(sample.label)
                    batch_paths.append(sample.file_path)
                except Exception as err:
                    print(f"[!] HATA: {sample.file_path.name} okunamadı: {err}")

            if batch_audios:
                yield batch_audios, batch_labels, batch_paths


if __name__ == "__main__":
    print("=" * 65)
    print("   70. GRUP BATCH BAZLI VERİ OKUMA (I/O) TESTİ (İP-3)")
    print("=" * 65)

    loader = VoiceDatasetLoader()
    summary = loader.get_summary()
    print(f"[*] Toplam Taranan Ses Sayısı : {summary['total']}")
    print(f"[*] Gerçek Ses Sayısı (Real) : {summary['real']}")
    print(f"[*] Yapay Ses Sayısı (Fake)  : {summary['fake']}")

    if summary['total'] > 0:
        batch_size = 4
        print(f"\n[*] Batch okuma döngüsü test ediliyor (Batch Size: {batch_size})...")
        for batch_idx, (audios, labels, paths) in enumerate(loader.batch_generator(batch_size=batch_size)):
            print(f"  -> Batch #{batch_idx + 1}: {len(audios)} ses okundu. "
                  f"Sinyal Boyutları: {audios[0].shape}, Etiketler: {labels}")
            if batch_idx >= 2:  # Test amaçlı ilk 3 batch'i göster
                print("  -> ... (Sonraki batch'ler başarıyla devam ediyor)")
                break
        print("[OK] Batch okuma (I/O) döngüleri başarıyla çalıştı.")
    else:
        print("[!] Henüz veri setinde dosya yok. Test sesleri oluşturmak için sample_generator.py çalıştırabilirsiniz.")
    print("=" * 65)
