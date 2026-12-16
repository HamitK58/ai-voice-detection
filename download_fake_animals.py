"""
download_fake_animals.py
FakeSound2 (34data/fakesound2-fake — AudioLDM / AudioGen / Tango / Make-An-Audio)
açık kaynak yapay ses veri setinden 300 adet çeşitli yapay hayvan/doğa sesini
dataset/fake_animals/ klasörüne indirir, ayrıca 2 adet eğitim dışı test örneğini
test_samples/ altına ayırır ve kullanıcının Kayıt.m4a / Kayıt (3).m4a dosyalarını
real_voices içine temiz WAV olarak kopyalar (Kayıt (2).m4a test için korunur).
"""

import sys
import io
import json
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_extractor import load_audio_any_format

FAKE_ANIMALS_DIR = ROOT / "dataset" / "fake_animals"
REAL_VOICES_DIR = ROOT / "dataset" / "real_voices"
TEST_SAMPLES_DIR = ROOT / "test_samples"
USER_REC_DIR = Path(r"C:\Users\ASUS\Documents\Ses Kayıtları")

TARGET_SR = 22050
HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_json(url: str, timeout: int = 25):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_audio_url(src_url: str, target_wav: Path) -> bool:
    if target_wav.exists() and target_wav.stat().st_size > 2048:
        return True
    try:
        req = urllib.request.Request(src_url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read()
        if len(raw) < 512:
            return False
        try:
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            if sr != TARGET_SR:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        except Exception:
            tmp = target_wav.with_suffix(".tmp_dl")
            tmp.write_bytes(raw)
            try:
                audio, sr = load_audio_any_format(tmp, sr=TARGET_SR)
            finally:
                tmp.unlink(missing_ok=True)

        if len(audio) < int(TARGET_SR * 0.5):
            return False
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 1e-4:
            return False
        # En fazla 8 saniye tut
        max_len = int(TARGET_SR * 8.0)
        if len(audio) > max_len:
            audio = audio[:max_len]
        sf.write(str(target_wav), audio.astype(np.float32), TARGET_SR)
        return True
    except Exception:
        return False


def add_user_tone_recordings():
    """
    Documents\Ses Kayıtları içindeki Kayıt.m4a ve Kayıt (3).m4a dosyalarını
    dataset/real_voices içine temiz WAV olarak ekler.
    Kayıt (2).m4a eğitim dışı doğrulama testi için DOKUNULMADAN bırakılır!
    """
    added = []
    mapping = [
        ("Kayıt.m4a", "user_tone_kayit1.wav"),
        ("Kayıt (3).m4a", "user_tone_kayit3.wav"),
    ]
    for src_name, dst_name in mapping:
        src = USER_REC_DIR / src_name
        dst = REAL_VOICES_DIR / dst_name
        if src.exists() and not dst.exists():
            try:
                y, sr = load_audio_any_format(src, sr=TARGET_SR)
                rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
                if len(y) >= int(TARGET_SR * 0.5) and rms >= 1e-4:
                    sf.write(str(dst), y.astype(np.float32), TARGET_SR)
                    added.append(dst_name)
            except Exception as e:
                print(f"  [!] {src_name} eklenemedi: {e}", flush=True)
        elif dst.exists():
            added.append(dst_name)
    return added


def main():
    FAKE_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)
    REAL_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    TEST_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    print("[*] 1. Kendi ses tonu kayıtlarınız (Kayıt.m4a, Kayıt (3).m4a) real_voices/ içine ekleniyor...", flush=True)
    added_user = add_user_tone_recordings()
    print(f"    -> Hazır: {added_user} (Kayıt (2).m4a test için eğitim dışı bırakıldı!)", flush=True)

    print("[*] 2. FakeSound2 (34data/fakesound2-fake) yapay hayvan/doğa sesleri taranıyor...", flush=True)
    target_train = 300
    target_test = 2
    total_needed = target_train + target_test
    # 4589 satır boyunca dengeli dağılım (farklı AI üreticilerini kapsamak için)
    offsets = list(range(0, 4400, 140))  # ~32 sayfa x 10 örnek = 320 aday

    tasks = []
    for off in offsets:
        if len(tasks) >= total_needed + 15:
            break
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset=34data/fakesound2-fake&config=default&split=train&offset={off}&length=12"
        )
        try:
            data = fetch_json(url, timeout=20)
        except Exception as e:
            print(f"  [!] Sayfa atlandı (offset={off}): {e}", flush=True)
            continue
        for r in data.get("rows", []):
            row_idx = r.get("row_idx", off)
            af = r.get("row", {}).get("audio")
            src_url = None
            if isinstance(af, list) and af:
                src_url = af[0].get("src")
            elif isinstance(af, dict):
                src_url = af.get("src")
            if src_url:
                tasks.append((row_idx, src_url))

    print(f"[*] {len(tasks)} yapay ses bağlantısı bulundu; {target_train} eğitim + {target_test} test indiriliyor...", flush=True)

    train_jobs = [
        (src_url, FAKE_ANIMALS_DIR / f"fakesound2_ai_{row_idx:05d}.wav")
        for row_idx, src_url in tasks[:target_train]
    ]
    test_jobs = [
        (src_url, TEST_SAMPLES_DIR / f"test_fake_sound_{row_idx:05d}.wav")
        for row_idx, src_url in tasks[target_train:target_train + target_test]
    ]

    ok_train = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(download_audio_url, u, dst) for u, dst in train_jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            if fut.result():
                ok_train += 1
            if i % 60 == 0 or i == len(futs):
                print(f"    -> {i}/{len(futs)} indirildi ({ok_train} başarılı)", flush=True)

    ok_test = 0
    for u, dst in test_jobs:
        if download_audio_url(u, dst):
            ok_test += 1

    print(f"\n[OK] FakeSound2 yapay ses yerleşimi tamamlandı!")
    print(f"     -> dataset/fake_animals/ : {len(list(FAKE_ANIMALS_DIR.glob('*.wav')))} yapay hayvan/doğa sesi")
    print(f"     -> test_samples/         : +{ok_test} eğitim dışı yapay ses testi")


if __name__ == "__main__":
    main()
