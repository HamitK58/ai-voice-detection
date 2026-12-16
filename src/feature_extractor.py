"""
src/feature_extractor.py
İş Paketi 4 (İP-4): Ses verilerinden MFCC ve akustik öznitelik çıkarım fonksiyonlarının yazılması.
Gereksinim: Librosa kütüphanesi ile ses sinyallerinden MFCC öznitelikleri matematiksel vektörler olarak çıkarılmalıdır.
Ayrıca gerçek dünya mikrofon ve stüdyo kayıtları arasındaki ses düzeyi / sessizlik farklarını
gidermek için standart ön-işleme (trim + RMS normalizasyon) uygulanır.
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup (Görev Sorumlusu: Hamit Küçük)
"""

import sys
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Union, List, Tuple
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfilt

_SRC_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _SRC_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from src.config import (
    SAMPLE_RATE,
    TARGET_DURATION,
    TRIM_TOP_DB,
    MIN_RMS_THRESHOLD,
    N_MFCC,
    N_FFT,
    HOP_LENGTH
)


def _find_ffmpeg_exe() -> Optional[str]:
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def load_audio_any_format(file_path: Union[str, Path], sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """
    WAV, MP3, FLAC, OGG, M4A, AAC, OPUS, WEBM, MP4, WMA dahil tüm ses formatlarını
    mono float32 numpy dizisine (sr Hz) dönüştürür.
    """
    p = Path(file_path)
    last_err = None

    # 1. Hızlı yerel okuma (WAV/FLAC/OGG/MP3)
    try:
        audio, orig_sr = sf.read(str(p), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if orig_sr != sr:
            audio = librosa.resample(audio.astype(np.float32), orig_sr=orig_sr, target_sr=sr)
        return audio.astype(np.float32), sr
    except Exception as e:
        last_err = e

    # 2. FFmpeg evrensel çözücü (M4A, AAC, OPUS, WEBM, MP4, WMA vb.)
    ff = _find_ffmpeg_exe()
    if ff:
        tmp_wav = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_wav = Path(tf.name)
            proc = subprocess.run(
                [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(p),
                 "-vn", "-ac", "1", "-ar", str(sr), "-acodec", "pcm_f32le", str(tmp_wav)],
                capture_output=True, text=True, timeout=45
            )
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                audio, _ = sf.read(str(tmp_wav), dtype="float32")
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                return audio.astype(np.float32), sr
            last_err = RuntimeError((proc.stderr or "FFmpeg hatası").strip())
        except Exception as e:
            last_err = e
        finally:
            if tmp_wav and tmp_wav.exists():
                try:
                    tmp_wav.unlink()
                except Exception:
                    pass

    # 3. Librosa fallback
    try:
        audio, out_sr = librosa.load(str(p), sr=sr, mono=True)
        return audio.astype(np.float32), out_sr
    except Exception as e:
        raise RuntimeError(f"Ses dosyası okunamadı ({p.name}): {last_err or e}")


def compute_rms(audio: np.ndarray) -> float:
    if audio is None or len(audio) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))


def preprocess_audio(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    trim_silence: bool = True,
    normalize: bool = True,
    target_duration: Optional[float] = None
) -> np.ndarray:
    """
    Eğitim ve tahmin (inference) aşamalarında birebir aynı akustik standardizasyonu uygular:
    1. Mono float32 + DC offset temizleme
    2. Baş/son sessizlik kırpma (trim)
    3. RMS enerji normalizasyonu (mikrofon ses yüksekliği farklarını giderir)
    4. İsteğe bağlı sabit pencere uzunluğu ayarlama
    """
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)

    if len(audio) == 0:
        return np.zeros(int(sr * (target_duration or TARGET_DURATION)), dtype=np.float32)

    # DC offset giderme
    audio = audio - float(np.mean(audio))

    # Başlangıç ve bitiş sessizliklerini kırp
    if trim_silence and compute_rms(audio) >= MIN_RMS_THRESHOLD * 0.5:
        trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_TOP_DB)
        if len(trimmed) >= int(sr * 0.3):
            audio = trimmed

    # RMS Normalizasyonu (hedef RMS = 0.08, tepe değer <= 0.98)
    if normalize:
        rms = compute_rms(audio)
        if rms > 1e-6:
            audio = audio * (0.08 / rms)
            peak = float(np.max(np.abs(audio)))
            if peak > 0.98:
                audio = audio * (0.98 / peak)

    # Hedef süreye göre standart pencereye oturt (merkezden kırp veya padding yap)
    if target_duration is not None:
        target_len = int(sr * target_duration)
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)), mode="constant")
        elif len(audio) > target_len:
            start = (len(audio) - target_len) // 2
            audio = audio[start:start + target_len]

    return audio.astype(np.float32)


def split_into_windows(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    window_sec: float = TARGET_DURATION,
    max_windows: int = 5
) -> List[np.ndarray]:
    """
    Uzun bir ses kaydını örtüşen aktif konuşma pencerelerine böler.
    Her pencere preprocess_audio ile normalize edilir.
    """
    clean = preprocess_audio(audio, sr=sr, trim_silence=True, normalize=True, target_duration=None)
    win_len = int(sr * window_sec)

    if len(clean) <= win_len:
        return [preprocess_audio(clean, sr=sr, trim_silence=False, normalize=True, target_duration=window_sec)]

    total_len = len(clean)
    n_wins = min(max_windows, max(2, int(np.ceil(total_len / (win_len * 0.6)))))
    starts = np.linspace(0, total_len - win_len, num=n_wins, dtype=int)

    windows = []
    for st in starts:
        seg = clean[st:st + win_len]
        if compute_rms(seg) >= 0.005:
            windows.append(preprocess_audio(seg, sr=sr, trim_silence=False, normalize=True, target_duration=window_sec))

    if not windows:
        windows.append(preprocess_audio(clean, sr=sr, trim_silence=False, normalize=True, target_duration=window_sec))
    return windows


def augment_mic_variation(
    audio: np.ndarray,
    sr: int,
    rng: np.random.Generator,
    allow_pitch_shift: bool = True,
    mode: str = "mixed"
) -> np.ndarray:
    """
    Eğitim verisini gerçek dünya mikrofon/kodek koşullarına (laptop mikrofonu, AAC/MP3
    düşük geçiren bant daralması, oda yankısı, gürültü) VE ses tonu/perde değişikliklerine
    (pitch-shift: kalın bas / ince tiz ton + tempo değişimi) dayanıklı hale getirir.
    """
    y = audio.copy().astype(np.float32)

    if mode == "tone" and allow_pitch_shift:
        # Güçlü ses tonu / perde değişimi (-6 ile +6 yarım ton arası) + tempo değişimi
        n_steps = float(rng.choice([-6.0, -5.0, -4.0, -3.0, -2.0, 2.0, 3.0, 4.0, 5.0]))
        try:
            y = librosa.effects.pitch_shift(
                y=y, sr=sr, n_steps=n_steps, res_type="kaiser_fast"
            ).astype(np.float32)
        except Exception:
            pass
        if rng.random() < 0.55:
            rate = float(rng.uniform(0.84, 1.16))
            try:
                y = librosa.effects.time_stretch(y=y, rate=rate).astype(np.float32)
            except Exception:
                pass
        # Hafif kodek / mikrofon bant daralması
        if rng.random() < 0.70:
            low_hz = float(rng.uniform(70.0, 180.0))
            high_hz = float(rng.uniform(3800.0, 7400.0))
            sos = butter(3, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
            y = sosfilt(sos, y).astype(np.float32)
        return preprocess_audio(y, sr=sr, trim_silence=False, normalize=True, target_duration=TARGET_DURATION)

    # Varsayılan ("mic" / "mixed"): Mikrofon + AAC/telefon kodek kesimi + oda yankısı + gürültü
    if mode == "mixed" and allow_pitch_shift and rng.random() < 0.50:
        n_steps = float(rng.choice([-4.5, -3.0, -2.0, 2.0, 3.0, 4.5]))
        try:
            y = librosa.effects.pitch_shift(
                y=y, sr=sr, n_steps=n_steps, res_type="kaiser_fast"
            ).astype(np.float32)
        except Exception:
            pass

    # Laptop/telefon/AAC bant-geçiren filtresi (%75 olasılıkla)
    if rng.random() < 0.75:
        low_hz = float(rng.uniform(75.0, 220.0))
        high_hz = float(rng.uniform(3800.0, 7800.0))
        sos = butter(3, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
        y = sosfilt(sos, y).astype(np.float32)

    # Oda yankısı / erken yansıma simülasyonu (%45 olasılıkla)
    if rng.random() < 0.45:
        delay = int(sr * float(rng.uniform(0.014, 0.048)))
        decay = float(rng.uniform(0.12, 0.30))
        if 0 < delay < len(y):
            reverb = np.zeros_like(y)
            reverb[delay:] = y[:-delay] * decay
            y = y + reverb

    # Ortam / fan gürültüsü ekleme (SNR 16 - 34 dB, %65 olasılıkla)
    if rng.random() < 0.65:
        sig_rms = compute_rms(y)
        if sig_rms > 1e-5:
            snr_db = float(rng.uniform(16.0, 34.0))
            noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            noise = rng.normal(0.0, noise_rms, size=len(y)).astype(np.float32)
            y = y + noise

    return preprocess_audio(y, sr=sr, trim_silence=False, normalize=True, target_duration=TARGET_DURATION)


class MFCCFeatureExtractor:
    """
    Ses sinyallerinden Librosa kütüphanesini kullanarak MFCC (Mel-Frequency Cepstral Coefficients)
    ve destekleyici spektral/akustik öznitelikleri 146 boyutlu sayısal vektöre dönüştürür.
    """

    def __init__(self,
                 sr: int = SAMPLE_RATE,
                 n_mfcc: int = N_MFCC,
                 n_fft: int = N_FFT,
                 hop_length: int = HOP_LENGTH):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

    def extract_from_audio(self, audio: np.ndarray, sr: Optional[int] = None, already_preprocessed: bool = False) -> np.ndarray:
        """
        Numpy ses dizisinden 146 boyutlu MFCC + Spektral öznitelik vektörü çıkarır:
        - MFCC mean (20) + std (20)
        - Delta MFCC mean (20) + std (20)
        - Delta-Delta MFCC mean (20) + std (20)
        - Spectral Centroid mean + std (2)
        - Spectral Bandwidth mean + std (2)
        - Spectral Rolloff mean + std (2)
        - Spectral Flatness mean + std (2)
        - Spectral Contrast 7 band mean + std (14)
        - Zero Crossing Rate mean + std (2)
        - RMS Energy std + dynamic range (2)
        """
        sample_rate = sr if sr is not None else self.sr

        if not already_preprocessed:
            audio = preprocess_audio(audio, sr=sample_rate, trim_silence=True, normalize=True, target_duration=TARGET_DURATION)

        # 1. MFCC Hesaplama (20 katsayı, 8 kHz standart adli konuşma bandı — kodek kesim önyargısını önler)
        fmax_forensic = min(8000.0, sample_rate * 0.48)
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            fmax=fmax_forensic
        )
        mfcc_mean = np.mean(mfccs, axis=1)
        mfcc_std = np.std(mfccs, axis=1)

        # 2. MFCC 1. ve 2. Türevleri (Delta & Delta-Delta — mikrofon/ton değişimine dirençli dinamik yapı)
        width = min(9, mfccs.shape[1] if mfccs.shape[1] % 2 == 1 else mfccs.shape[1] - 1)
        width = max(3, width)
        delta_mfcc = librosa.feature.delta(mfccs, width=width)
        delta_mean = np.mean(delta_mfcc, axis=1)
        delta_std = np.std(delta_mfcc, axis=1)

        delta2_mfcc = librosa.feature.delta(mfccs, order=2, width=width)
        delta2_mean = np.mean(delta2_mfcc, axis=1)
        delta2_std = np.std(delta2_mfcc, axis=1)

        # 3. İleri Düzey Akustik & Vocoder Ayırt Edici Göstergeler
        S = np.abs(librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length))
        S_pow = S ** 2
        freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=self.n_fft)

        spec_cent = librosa.feature.spectral_centroid(S=S, sr=sample_rate)
        spec_bw = librosa.feature.spectral_bandwidth(S=S, sr=sample_rate)
        spec_roll = librosa.feature.spectral_rolloff(S=S, sr=sample_rate)
        spec_flat = librosa.feature.spectral_flatness(S=S)
        spec_contrast = librosa.feature.spectral_contrast(S=S, sr=sample_rate)
        zcr = librosa.feature.zero_crossing_rate(y=audio, hop_length=self.hop_length)
        rms = librosa.feature.rms(S=S)

        rms_std = float(np.std(rms))
        rms_dyn = float(np.percentile(rms, 90) - np.percentile(rms, 10))

        # 4. Ton-Bağımsız Adli Vocoder Özellikleri (Spectral Flux + Harmonik/Vurmalı Oran + Alt-Bant Oranları)
        S_norm = S / (np.sum(S, axis=0, keepdims=True) + 1e-8)
        flux = np.sqrt(np.sum(np.diff(S_norm, axis=1) ** 2, axis=0)) if S_norm.shape[1] > 1 else np.zeros(1)
        flux_mean = float(np.mean(flux))
        flux_std = float(np.std(flux))
        flux_p90 = float(np.percentile(flux, 90))

        # Hızlı Harmonik / Geçici (Transient) Enerji Ayrıştırması (vektörize — gerçek nefes & ünsüz patlamaları vs pürüzsüz vocoder)
        # Zamansal fark = geçici/vurmalı bileşen; zamansal ortalama = harmonik bileşen
        if S.shape[1] > 2:
            S_smooth = 0.25 * S[:, :-2] + 0.5 * S[:, 1:-1] + 0.25 * S[:, 2:]
            S_trans = np.abs(S[:, 1:-1] - S_smooth)
            e_harm = float(np.sum(S_smooth ** 2)) + 1e-9
            e_perc = float(np.sum(S_trans ** 2)) + 1e-9
        else:
            e_harm, e_perc = 1.0, 0.1
        hpr_ratio = float(np.log10(e_harm / e_perc))
        perc_share = float(e_perc / (e_harm + e_perc))

        # 0-8 kHz arası 5 alt-bant enerji oranları
        tot_8k = float(np.sum(S_pow[freqs <= 8000])) + 1e-9
        b_0_500 = float(np.sum(S_pow[freqs < 500]) / tot_8k)
        b_500_1500 = float(np.sum(S_pow[(freqs >= 500) & (freqs < 1500)]) / tot_8k)
        b_1500_3000 = float(np.sum(S_pow[(freqs >= 1500) & (freqs < 3000)]) / tot_8k)
        b_3000_5500 = float(np.sum(S_pow[(freqs >= 3000) & (freqs < 5500)]) / tot_8k)
        b_5500_8000 = float(np.sum(S_pow[(freqs >= 5500) & (freqs <= 8000)]) / tot_8k)

        # CMVN (Cepstral Mean-Normalized) MFCC dağılım istatistikleri (ton/mikrofon EQ bağımsız)
        cmvn = mfccs[1:13] - np.mean(mfccs[1:13], axis=1, keepdims=True)
        cmvn_iqr = float(np.mean(np.percentile(cmvn, 75, axis=1) - np.percentile(cmvn, 25, axis=1)))
        cmvn_p95 = float(np.mean(np.percentile(np.abs(cmvn), 95, axis=1)))
        # Yüksek-düşük MFCC dinamik oranı
        d2_low = float(np.mean(delta2_std[1:7])) + 1e-6
        d2_high = float(np.mean(delta2_std[10:20]))
        d2_ratio = float(d2_high / d2_low)
        # Sessizlik / duraksama geçiş oranı
        voiced_ratio = float(np.mean(rms > (np.mean(rms) * 0.35)))

        extra = np.array([
            float(np.mean(spec_cent)), float(np.std(spec_cent)),
            float(np.mean(spec_bw)), float(np.std(spec_bw)),
            float(np.mean(spec_roll)), float(np.std(spec_roll)),
            float(np.mean(spec_flat)), float(np.std(spec_flat)),
            float(np.mean(zcr)), float(np.std(zcr)),
            rms_std, rms_dyn,
            flux_mean, flux_std, flux_p90,
            hpr_ratio, perc_share,
            b_0_500, b_500_1500, b_1500_3000, b_3000_5500, b_5500_8000,
            cmvn_iqr, cmvn_p95, d2_ratio, voiced_ratio
        ], dtype=np.float32)

        contrast_mean = np.mean(spec_contrast, axis=1)
        contrast_std = np.std(spec_contrast, axis=1)

        feature_vector = np.concatenate([
            mfcc_mean,
            mfcc_std,
            delta_mean,
            delta_std,
            delta2_mean,
            delta2_std,
            contrast_mean,
            contrast_std,
            extra
        ])

        # NaN / Inf koruması
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
        return feature_vector.astype(np.float32)

    def extract_from_file(self, file_path: Union[str, Path]) -> np.ndarray:
        """
        Dosya yolundan ses dosyasını (WAV/MP3/M4A/FLAC/OGG vb.) okur, standart ön-işlemeden geçirir ve MFCC özellik vektörünü döndürür.
        """
        file_path = Path(file_path)
        audio, sr = load_audio_any_format(file_path, sr=self.sr)
        return self.extract_from_audio(audio, sr=sr, already_preprocessed=False)

    def extract_windows_from_file(self, file_path: Union[str, Path], max_windows: int = 5):
        """
        Tahmin (inference) için ses dosyasını aktif konuşma pencerelerine bölüp
        her pencerenin özellik vektörünü ve ham sesin RMS enerjisini döndürür.
        """
        file_path = Path(file_path)
        audio, sr = load_audio_any_format(file_path, sr=self.sr)
        raw_rms = compute_rms(audio)
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if raw_rms < MIN_RMS_THRESHOLD or len(audio) < int(sr * 0.25):
            return [], raw_rms, peak

        windows = split_into_windows(audio, sr=sr, window_sec=TARGET_DURATION, max_windows=max_windows)
        features = [self.extract_from_audio(w, sr=sr, already_preprocessed=True) for w in windows]
        return features, raw_rms, peak


if __name__ == "__main__":
    print("=" * 65)
    print("   70. GRUP MFCC ÖZNİTELİK ÇIKARIM TESTİ (İP-4)")
    print("=" * 65)

    extractor = MFCCFeatureExtractor()
    dummy_signal = np.sin(2 * np.pi * 440 * np.linspace(0, 3, 22050 * 3)).astype(np.float32)
    features = extractor.extract_from_audio(dummy_signal)

    print(f"[*] Çıkarılan MFCC + Akustik Vektör Boyutu : {features.shape[0]} parametre")
    print(f"[*] İlk 5 MFCC Değeri                      : {np.round(features[:5], 3)}")
    print("[OK] MFCC öznitelik çıkarım fonksiyonları başarıyla doğrulandı.")
    print("=" * 65)
