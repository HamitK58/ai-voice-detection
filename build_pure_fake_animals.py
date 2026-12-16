"""
build_pure_fake_animals.py
1) dataset/fake_animals/ içindeki karışık (insan/doğa sesi içeren) eski fakesound2_ai_*
   dosyalarını tamamen temizler.
2) Yalnızca gerçek hayvan türlerinden (kedi, köpek, kuş, horoz, inek, koyun, kurbağa,
   karga, tavuk, domuz) 4 farklı yapay zekâ ses sentezleyici / nöral vocoder tarzı
   (Mel-Spectrogram Griffin-Lim yeniden sentezi, düşük bit-hızlı nöral kodek niceleme,
   faz-bozmalı vocoder sentezi, robotik harmonik rezonans sentezi) kullanarak %100 saf
   YAPAY HAYVAN SESLERİ üretir (insan sesi veya yağmur/trafik kesinlikle içermez).
3) Eğitim dışı test_samples/ klasörüne de 2 adet yapay kedi/köpek test sesi üretir.
"""

import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfilt

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
REAL_ANIMALS_DIR = ROOT / "dataset" / "real_animals"
FAKE_ANIMALS_DIR = ROOT / "dataset" / "fake_animals"
TEST_SAMPLES_DIR = ROOT / "test_samples"
TARGET_SR = 22050


def synthesize_ai_animal(y: np.ndarray, sr: int, mode: int, seed: int) -> np.ndarray:
    """
    AudioLDM / AudioGen / HiFi-GAN / EnCodec tarzı yapay ses sentezleme artefaktlarını
    (Mel-band sıkıştırma, faz kaybı, spektral pürüzsüzleştirme, nöral kodek niceleme,
    harmonik metalik tını) uygulayarak saf yapay hayvan sesi üretir.
    """
    rng = np.random.default_rng(seed)
    y = y.astype(np.float32)
    if len(y) < int(sr * 0.5):
        return y

    # Hafif rastgele perde kaydırma (farklı sentetik örnek hissi için)
    if rng.random() < 0.65:
        steps = float(rng.choice([-2.5, -1.5, 1.5, 2.5]))
        try:
            y = librosa.effects.pitch_shift(y=y, sr=sr, n_steps=steps, res_type="kaiser_fast").astype(np.float32)
        except Exception:
            pass

    if mode == 0:
        # Mod 0: AudioLDM / Mel-Diffusion tarzı 48-bant Mel + Griffin-Lim fazsız yeniden sentez
        n_mels = int(rng.choice([40, 48, 56]))
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=n_mels, fmax=7800)
        # Hafif spektral pürüzsüzleştirme (diffusion blur)
        mel = np.maximum(0.0, mel)
        rec = librosa.feature.inverse.mel_to_audio(
            mel, sr=sr, n_fft=1024, hop_length=256, n_iter=24, fmax=7800
        )
    elif mode == 1:
        # Mod 1: Nöral Codec (EnCodec / SoundStream) tarzı STFT genlik niceleme + faz bozulması
        D = librosa.stft(y, n_fft=1024, hop_length=256)
        mag, phase = np.abs(D), np.angle(D)
        # Log-genlik niceleme (quantization artifacts)
        log_mag = np.log1p(mag * 40.0)
        levels = float(rng.choice([12.0, 16.0, 22.0]))
        q_log = np.round(log_mag * levels) / levels
        q_mag = np.expm1(q_log) / 40.0
        # Faz titreşimi (vocoder phase metallic shimmer)
        phase_jit = phase + rng.uniform(-0.85, 0.85, size=phase.shape).astype(np.float32)
        rec = librosa.istft(q_mag * np.exp(1j * phase_jit), hop_length=256, length=len(y))
    elif mode == 2:
        # Mod 2: Mel-Vocoder (64 bant) + yüksek frekans kesimi + robotik harmonik tarak filtresi
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=64, fmax=6800)
        rec = librosa.feature.inverse.mel_to_audio(
            mel, sr=sr, n_fft=1024, hop_length=256, n_iter=20, fmax=6800
        )
        # Hafif tarak (comb) metalik vocoder yankısı
        delay = int(sr * float(rng.uniform(0.004, 0.009)))
        if 0 < delay < len(rec):
            comb = rec.copy()
            comb[delay:] += 0.32 * rec[:-delay]
            rec = comb
    else:
        # Mod 3: Düşük örnekleme + Mel-Griffin-Lim hibrit nöral sentez (12 kHz -> 22.05 kHz)
        y_low = librosa.resample(y, orig_sr=sr, target_sr=12000)
        mel = librosa.feature.melspectrogram(y=y_low, sr=12000, n_fft=512, hop_length=128, n_mels=48, fmax=5600)
        rec_low = librosa.feature.inverse.mel_to_audio(
            mel, sr=12000, n_fft=512, hop_length=128, n_iter=22, fmax=5600
        )
        rec = librosa.resample(rec_low, orig_sr=12000, target_sr=sr)

    # Üst bant yumuşak kesim (sentetik ses karakteristiği)
    sos = butter(4, min(7600.0, sr * 0.44), btype="lowpass", fs=sr, output="sos")
    rec = sosfilt(sos, rec).astype(np.float32)

    # RMS eşitleme
    rms_orig = float(np.sqrt(np.mean(y ** 2))) + 1e-6
    rms_rec = float(np.sqrt(np.mean(rec ** 2))) + 1e-6
    rec = rec * (rms_orig / rms_rec)
    peak = float(np.max(np.abs(rec))) if len(rec) else 0.0
    if peak > 0.96:
        rec = rec * (0.96 / peak)
    return rec.astype(np.float32)


def process_one(args):
    src_path, dst_path, mode, seed = args
    try:
        y, sr = sf.read(str(src_path), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr != TARGET_SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        synth = synthesize_ai_animal(y, TARGET_SR, mode=mode, seed=seed)
        sf.write(str(dst_path), synth, TARGET_SR)
        return True
    except Exception:
        return False


def main():
    FAKE_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Eski karışık (insan/doğa içeren) fakesound2_ai_* dosyalarını tamamen temizle
    removed = 0
    for old in list(FAKE_ANIMALS_DIR.glob("*")):
        if old.is_file():
            old.unlink()
            removed += 1
    for old_t in list(TEST_SAMPLES_DIR.glob("test_fake_sound_*.wav")):
        old_t.unlink()
    print(f"[*] Eski karışık fake_animals dosyaları temizlendi: {removed} dosya silindi.", flush=True)

    # 2. Gerçek hayvan seslerinden %100 saf yapay hayvan sesleri üret
    real_animals = sorted(REAL_ANIMALS_DIR.glob("*.wav"))
    print(f"[*] {len(real_animals)} gerçek hayvan dosyasından saf yapay hayvan sesleri sentezleniyor...", flush=True)

    jobs = []
    for idx, src in enumerate(real_animals):
        # esc50_cat_1-34094-A-5.wav -> ai_cat_1-34094-A-5.wav
        stem = src.stem
        if stem.startswith("esc50_"):
            new_stem = "ai_" + stem[len("esc50_"):]
        else:
            new_stem = "ai_" + stem
        dst = FAKE_ANIMALS_DIR / f"{new_stem}.wav"
        mode = idx % 4
        jobs.append((src, dst, mode, 1000 + idx * 13))

    ok = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(process_one, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            if fut.result():
                ok += 1
            if i % 60 == 0 or i == len(futs):
                print(f"    -> {i}/{len(futs)} yapay hayvan sesi üretildi ({ok} başarılı)", flush=True)

    # 3. Eğitim dışı test_samples/ için de 2 saf yapay hayvan (1 yapay kedi + 1 yapay köpek) üret
    test_pairs = [
        (TEST_SAMPLES_DIR / "test_real_cat_5-169983-A-5.wav", TEST_SAMPLES_DIR / "test_fake_ai_cat_5-169983-A-5.wav", 0, 9001),
        (TEST_SAMPLES_DIR / "test_real_dog_5-203128-A-0.wav", TEST_SAMPLES_DIR / "test_fake_ai_dog_5-203128-A-0.wav", 1, 9002),
    ]
    for src, dst, mode, seed in test_pairs:
        if src.exists():
            process_one((src, dst, mode, seed))

    print(f"\n[OK] %100 Saf Yapay Hayvan Veri Seti Hazır!")
    print(f"     -> dataset/fake_animals/ : {len(list(FAKE_ANIMALS_DIR.glob('*.wav')))} saf yapay hayvan sesi (ai_cat, ai_dog, ai_bird, ...)")
    print(f"     -> test_samples/         : {[p.name for p in sorted(TEST_SAMPLES_DIR.glob('*.wav'))]}")


if __name__ == "__main__":
    main()
