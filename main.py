"""
main.py
Gerçek ve Yapay Üretilmiş Ses Kayıtlarının Sınıflandırılması (WavLM-Base+ + MFCC Hibrit Motor)
Fırat Üniversitesi Bilgisayar Mühendisliği Tasarım Dersi - 70. Grup
"""

import sys
import time
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from src.config import (
    TEST_SIZE,
    RANDOM_STATE,
    SAMPLE_RATE,
    TARGET_DURATION,
    SOURCE_HUMAN,
    SOURCE_NON_HUMAN
)
from src.clean_and_validate import DatasetValidator
from src.data_loader import VoiceDatasetLoader
from src.feature_extractor import MFCCFeatureExtractor, augment_mic_variation
from src.wavlm_encoder import extract_wavlm_batch, resample_windows_to_16k, get_wavlm_model
from src.model import VoiceClassifier


def _select_balanced_subset(samples, max_per_human_class: int = 800):
    """
    Her alt kaynaktan (YouTube, LibriSpeech, Minds14, Khan, CommonVoice TR, Parliament TR,
    Laptop Mic, ElevenLabs, Türkçe TTS, Tüm Hayvanlar) dengeli şekilde round-robin seçim yapar.
    """
    animals = [s for s in samples if s.source_type == SOURCE_NON_HUMAN]
    humans_real = [s for s in samples if s.source_type == SOURCE_HUMAN and s.label == 0]
    humans_fake = [s for s in samples if s.source_type == SOURCE_HUMAN and s.label == 1]

    def pick_diverse(lst, cap):
        if len(lst) <= cap:
            return lst
        buckets = defaultdict(list)
        for s in lst:
            pref = "_".join(s.file_path.stem.split("_")[:2])
            buckets[pref].append(s)
        keys = sorted(buckets.keys())
        out = []
        idx = 0
        while len(out) < cap:
            added = False
            for k in keys:
                if idx < len(buckets[k]):
                    out.append(buckets[k][idx])
                    added = True
                    if len(out) >= cap:
                        break
            if not added:
                break
            idx += 1
        return out

    return pick_diverse(humans_real, max_per_human_class) + pick_diverse(humans_fake, max_per_human_class) + animals


def extract_hybrid_features_batched(samples_list, desc="WavLM-Base+ & MFCC Çıkarılıyor", add_tone_aug: bool = False, batch_size: int = 16):
    """
    Her ses dosyası için 160 MFCC/Spektral + 4608 WavLM-Base+ = 4768 boyutlu birleşik
    öznitelik matrisi üretir (GPU gerektirmeden 16'lı batch halinde hızlı CPU işleme).
    """
    print(f"[*] {desc} ({len(samples_list)} dosya, tone_aug={add_tone_aug})...", flush=True)
    get_wavlm_model()  # Önbellekten hazırla
    extractor = MFCCFeatureExtractor()
    t0 = time.time()

    X_chunks, y_list, src_list = [], [], []
    buf_22k, buf_y, buf_src = [], [], []
    done = 0
    total = len(samples_list)

    def flush():
        if not buf_22k:
            return
        mfcc_mat = np.vstack([
            extractor.extract_from_audio(w, sr=SAMPLE_RATE, already_preprocessed=True)
            for w in buf_22k
        ])
        w16_list = resample_windows_to_16k(buf_22k, orig_sr=SAMPLE_RATE, target_sec=TARGET_DURATION)
        wavlm_mat = extract_wavlm_batch(w16_list)
        X_chunks.append(np.hstack([wavlm_mat, mfcc_mat]).astype(np.float32))
        y_list.extend(buf_y)
        src_list.extend(buf_src)
        buf_22k.clear()
        buf_y.clear()
        buf_src.clear()

    for i, sample in enumerate(samples_list):
        done += 1
        try:
            audio, sr = sample.load_audio()
            buf_22k.append(audio)
            buf_y.append(sample.label)
            buf_src.append(sample.source_type)

            # Eğitimdeki insan seslerinin %25'ine ekstra ton/mikrofon çeşitlendirmesi ekle
            if add_tone_aug and sample.source_type == SOURCE_HUMAN and (i % 4 == 0):
                rng = np.random.default_rng(RANDOM_STATE + i * 31)
                aug = augment_mic_variation(audio, sr, rng, allow_pitch_shift=True, mode="tone" if (i % 8 == 0) else "mic")
                buf_22k.append(aug)
                buf_y.append(sample.label)
                buf_src.append(sample.source_type)

            if len(buf_22k) >= batch_size:
                flush()
        except Exception:
            pass

        if done % 150 == 0 or done == total:
            flush()
            n_vecs = sum(len(c) for c in X_chunks)
            print(f"    -> {done}/{total} dosya işlendi ({n_vecs} vektör) - {time.time() - t0:.1f}s", flush=True)

    flush()
    return (
        np.vstack(X_chunks).astype(np.float32),
        np.array(y_list, dtype=np.int32),
        np.array(src_list, dtype=np.int32)
    )


def run_full_pipeline(augment_train: bool = True, max_per_human_class: int = 750):
    print("\n" + "=" * 70)
    print("   FIRAT ÜNİVERSİTESİ BİLGİSAYAR MÜHENDİSLİĞİ - 70. GRUP")
    print("   VOICEDETECTION — WAVLM-BASE+ & MFCC HİBRİT MODEL EĞİTİMİ")
    print("=" * 70 + "\n", flush=True)

    # Adım 1: Veri temizleme & doğrulama (İP-2)
    print(">>> [ADIM 1 / İP-2]: Veri Seti Doğrulama ve Bozuk Dosya Ayıklama", flush=True)
    validator = DatasetValidator(quarantine_invalid=True)
    validator.run_cleaning_and_audit()
    print()

    # Adım 2: Veri yükleme & sızıntısız stratified/grup bölünmesi (İP-3)
    print(">>> [ADIM 2 / İP-3]: Veri Yükleme ve Eğitim/Test Bölünmesi", flush=True)
    loader = VoiceDatasetLoader()
    summary = loader.get_summary()
    print(f"[*] Gerçek İnsan Sesleri (real_voices)   : {summary['real_human']}")
    print(f"[*] Yapay İnsan Sesleri  (fake_voices)   : {summary['fake_human']}")
    print(f"[*] Gerçek Hayvan Sesleri (real_animals) : {summary['real_animal']}")
    print(f"[*] Yapay Hayvan Sesleri  (fake_animals) : {summary['fake_animal']}")
    print(f"[*] Toplam İşlenebilir Ses Dosyası       : {summary['total']}")

    if summary["total"] < 10:
        print("[!] Yeterli eğitim verisi bulunamadı.")
        return None

    # Dengeli temsil seçimi (tüm alt kaynaklardan eşit kapsam)
    loader.samples = _select_balanced_subset(loader.samples, max_per_human_class=max_per_human_class)
    train_samples, test_samples = loader.get_train_test_samples(test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"[*] Dengeli Eğitim Seti: {len(train_samples)} dosya | Ham Test Seti: {len(test_samples)} dosya\n", flush=True)

    # Adım 3: WavLM-Base+ (4608) + MFCC (160) = 4768 boyutlu öznitelik çıkarımı (İP-4)
    print(">>> [ADIM 3 / İP-4]: WavLM-Base+ & MFCC Hibrit Öznitelik Çıkarımı", flush=True)
    X_train, y_train, y_src_train = extract_hybrid_features_batched(
        train_samples,
        desc="Eğitim Verisi (WavLM-Base+ + MFCC + Ton/Mikrofon Çeşitlendirme)",
        add_tone_aug=augment_train
    )
    X_test, y_test, y_src_test = extract_hybrid_features_batched(
        test_samples,
        desc="Test Verisi (Tamamen Ham / Görülmemiş)",
        add_tone_aug=False
    )

    print(f"[OK] Eğitim Özellik Matrisi: {X_train.shape}")
    print(f"[OK] Test Özellik Matrisi  : {X_test.shape}\n", flush=True)

    # Adım 4: 3 Aşamalı Hiyerarşik Model Eğitimi (İP-5, İP-6, İP-7)
    print(">>> [ADIM 4 / İP-5..İP-7]: 3 Aşamalı Hiyerarşik Eğitim (Kaynak + İnsan + Hayvan)", flush=True)
    clf = VoiceClassifier()
    t_fit = time.time()
    clf.fit(X_train, y_train, y_source_train=y_src_train)
    print(f"[OK] 3 uzman modelin eğitimi tamamlandı ({time.time() - t_fit:.2f} sn).", flush=True)

    metrics = clf.evaluate(X_test, y_test, y_source_test=y_src_test)
    src_metrics = clf.evaluate_source(X_test, y_src_test)
    print(f"[*] Genel Gerçek / Yapay Doğruluğu : %{metrics['accuracy_percent']:.2f}")
    if "human_accuracy_percent" in metrics:
        print(f"    -> İnsan Sesleri Doğruluğu     : %{metrics['human_accuracy_percent']:.2f}")
    if "animal_accuracy_percent" in metrics:
        print(f"    -> Hayvan Sesleri Doğruluğu    : %{metrics['animal_accuracy_percent']:.2f}")
    if src_metrics:
        print(f"[*] İnsan / Hayvan Ayrım Doğruluğu : %{src_metrics['accuracy_percent']:.2f}")

    cr = metrics["classification_report"]
    print("\n--- Sınıflandırma Metrikleri Raporu ---")
    for class_name in ["Gerçek Ses", "Yapay Ses"]:
        if class_name in cr:
            c_m = cr[class_name]
            print(f"  > {class_name:12}: Precision={c_m['precision']:.3f}, Recall={c_m['recall']:.3f}, F1-Score={c_m['f1-score']:.3f}")
    print("\n--- Karmaşıklık Matrisi (Confusion Matrix) ---")
    print(metrics["confusion_matrix"])
    print()

    meta = {
        "real_files": summary["real"],
        "fake_files": summary["fake"],
        "real_human_files": summary["real_human"],
        "fake_human_files": summary["fake_human"],
        "real_animal_files": summary["real_animal"],
        "fake_animal_files": summary["fake_animal"],
        "total_files": summary["total"],
        "train_vectors": int(len(X_train)),
        "test_vectors": int(len(X_test)),
        "accuracy_percent": round(float(metrics["accuracy_percent"]), 2),
        "human_accuracy_percent": metrics.get("human_accuracy_percent"),
        "animal_accuracy_percent": metrics.get("animal_accuracy_percent"),
        "source_accuracy_percent": src_metrics["accuracy_percent"] if src_metrics else None,
        "real_recall": round(float(cr["Gerçek Ses"]["recall"]) * 100, 2) if "Gerçek Ses" in cr else 0.0,
        "fake_recall": round(float(cr["Yapay Ses"]["recall"]) * 100, 2) if "Yapay Ses" in cr else 0.0,
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
        "backbone": "WavLM-Base+ + MFCC"
    }
    clf.save_model(meta=meta)

    print("\n" + "=" * 70)
    print("   [OK] WAVLM-BASE+ & MFCC HİBRİT MODEL EĞİTİMİ TAMAMLANDI")
    print("=" * 70 + "\n", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser(description="VOICEDETECTION - WavLM-Base+ & MFCC Hibrit Eğitim/Analiz")
    parser.add_argument("--clean", action="store_true", help="Yalnızca veri setini tara ve temizle")
    parser.add_argument("--predict", type=str, help="Tek ses dosyasını analiz et")
    args = parser.parse_args()

    if args.clean:
        DatasetValidator(quarantine_invalid=True).run_cleaning_and_audit()
    elif args.predict:
        clf = VoiceClassifier()
        res = clf.predict_audio_file(Path(args.predict))
        print(f"Dosya: {res['file_name']} -> {res['formatted_output']} (Gerçek: %{res['real_probability']*100:.1f} | Yapay: %{res['fake_probability']*100:.1f})")
    else:
        run_full_pipeline()


if __name__ == "__main__":
    main()
