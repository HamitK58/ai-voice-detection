"""
download_animal_dataset.py
ESC-50 açık kaynak veri setinden gerçek hayvan seslerini (kedi, köpek, kuş, horoz, inek,
koyun, kurbağa, karga, tavuk, domuz) indirip dataset/real_animals/ klasörüne yerleştirir.
Ayrıca eğitimde HİÇ kullanılmayan birkaç gerçek kedi/köpek sesini doğrulama için test_samples/ altına ayırır.
"""

import sys
import io
import csv
import shutil
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import soundfile as sf
import librosa

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
REAL_ANIMALS_DIR = ROOT / "dataset" / "real_animals"
FAKE_ANIMALS_DIR = ROOT / "dataset" / "fake_animals"
REAL_VOICES_DIR = ROOT / "dataset" / "real_voices"
USER_UPLOADS_DIR = ROOT / "dataset" / "user_uploads"
TEST_SAMPLES_DIR = ROOT / "test_samples"

TARGET_SR = 22050
CSV_URL = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
AUDIO_BASE = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
HEADERS = {"User-Agent": "Mozilla/5.0"}

# Eğitim için alınacak hayvan sınıfları ve maksimum adetleri (kedi/köpek/kuş ağırlıklı, dengeli)
ANIMAL_LIMITS = {
    "cat": 36,             # 4 tanesi eğitim dışı test için ayrılacak
    "dog": 36,             # 4 tanesi test için ayrılacak
    "chirping_birds": 35,
    "rooster": 30,
    "crow": 30,
    "cow": 30,
    "sheep": 30,
    "frog": 30,
    "hen": 30,
    "pig": 25,
}


def download_wav(filename: str, target_path: Path) -> bool:
    if target_path.exists() and target_path.stat().st_size > 2048:
        return True
    try:
        req = urllib.request.Request(AUDIO_BASE + filename, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read()
        audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
        if rms < 1e-4 or len(audio) < int(TARGET_SR * 0.5):
            return False
        sf.write(str(target_path), audio.astype(np.float32), TARGET_SR)
        return True
    except Exception:
        return False


def organize_clean_laptop_mics(max_count: int = 25) -> int:
    """
    user_uploads içindeki temiz, sessiz olmayan (RMS >= 0.012, süre >= 2.0 sn)
    mikrofon kayıtlarından en dengeli örnekleri dataset/real_voices içine kopyalar.
    """
    if not USER_UPLOADS_DIR.exists():
        return 0
    existing = list(REAL_VOICES_DIR.glob("laptop_mic_*.wav"))
    if len(existing) >= max_count:
        return len(existing)

    candidates = []
    for p in sorted(USER_UPLOADS_DIR.glob("mic_*.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            y, sr = sf.read(str(p), dtype="float32")
            if y.ndim > 1:
                y = np.mean(y, axis=1)
            dur = len(y) / sr if sr else 0.0
            rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
            if dur >= 2.0 and rms >= 0.012:
                candidates.append((p, dur, rms))
        except Exception:
            continue

    copied = len(existing)
    for p, dur, rms in candidates:
        if copied >= max_count:
            break
        dst = REAL_VOICES_DIR / f"laptop_{p.name}"
        if not dst.exists():
            shutil.copy2(str(p), str(dst))
            copied += 1
    return copied


def main():
    REAL_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)
    FAKE_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)
    REAL_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    TEST_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    print("[*] 1. Temiz dizüstü bilgisayar mikrofon kayıtları real_voices içine yerleştiriliyor...", flush=True)
    mic_cnt = organize_clean_laptop_mics(max_count=25)
    print(f"    -> {mic_cnt} adet temiz laptop mikrofon kaydı real_voices/ (laptop_mic_*.wav) klasöründe hazır.", flush=True)

    print("[*] 2. ESC-50 açık kaynak gerçek hayvan sesleri listesi alınıyor...", flush=True)
    req = urllib.request.Request(CSV_URL, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        rows = list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))

    train_tasks = []
    holdout_tasks = []
    counts = {k: 0 for k in ANIMAL_LIMITS}

    for row in rows:
        cat = row["category"]
        if cat not in ANIMAL_LIMITS:
            continue
        fname = row["filename"]
        fold = row.get("fold", "")
        # Fold 5'ten 2 kedi ve 2 köpek sesini eğitim dışı test klasörüne ayır
        if cat in ("cat", "dog") and fold == "5" and sum(1 for c, _, _ in holdout_tasks if c == cat) < 2:
            holdout_tasks.append((cat, fname, TEST_SAMPLES_DIR / f"test_real_{cat}_{fname}"))
            continue
        if counts[cat] < ANIMAL_LIMITS[cat]:
            counts[cat] += 1
            train_tasks.append((cat, fname, REAL_ANIMALS_DIR / f"esc50_{cat}_{fname}"))

    print(f"[*] {len(train_tasks)} gerçek hayvan sesi (dataset/real_animals/) ve {len(holdout_tasks)} test sesi (test_samples/) indiriliyor...", flush=True)

    ok_train = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(download_wav, fn, dst) for _, fn, dst in train_tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            if fut.result():
                ok_train += 1
            if i % 60 == 0 or i == len(futs):
                print(f"    -> {i}/{len(futs)} indirildi ({ok_train} başarılı)", flush=True)

    ok_test = 0
    for _, fn, dst in holdout_tasks:
        if download_wav(fn, dst):
            ok_test += 1

    print(f"\n[OK] İndirme ve yerleştirme tamamlandı!")
    print(f"     -> dataset/real_animals/ : {len(list(REAL_ANIMALS_DIR.glob('*.wav')))} gerçek hayvan sesi")
    print(f"     -> test_samples/         : {ok_test} eğitim dışı test hayvan sesi (kedi & köpek)")


if __name__ == "__main__":
    main()
