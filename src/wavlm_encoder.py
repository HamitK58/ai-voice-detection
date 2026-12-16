"""
src/wavlm_encoder.py
94.000 saat gerçek gürültülü ve çoklu mikrofon konuşma verisiyle önceden eğitilmiş
Microsoft WavLM-Base+ (torchaudio.pipelines.WAVLM_BASE_PLUS) derin akustik omurgası.
- Mikrofon donanımı, oda yankısı, ASUS/Realtek gürültü filtresi ve ses tonu değişimlerinden
  etkilenmeden gerçek insan ses teli fiziği ile yapay vocoder izlerini ayırır.
- Katman 3, 6 ve 9 gizli temsillerinden ortalama + standart sapma (4608 boyut) çıkarır.
"""

import threading
from typing import List
import numpy as np
import torch
import torchaudio
import librosa

_MODEL_LOCK = threading.Lock()
_WAVLM_MODEL = None
_WAVLM_SR = 16000


def get_wavlm_model():
    """WavLM-Base+ modelini tekil (singleton) olarak önbellekten yükler."""
    global _WAVLM_MODEL
    if _WAVLM_MODEL is None:
        with _MODEL_LOCK:
            if _WAVLM_MODEL is None:
                bundle = torchaudio.pipelines.WAVLM_BASE_PLUS
                _WAVLM_MODEL = bundle.get_model().eval()
    return _WAVLM_MODEL


@torch.no_grad()
def extract_wavlm_batch(wavs_16k: List[np.ndarray]) -> np.ndarray:
    """
    16 kHz sabit uzunluklu (örn. 3.0 sn = 48000 örnek) float32 numpy ses listesi için
    4608 boyutlu WavLM-Base+ gömme matrisi (N, 4608) döndürür.
    """
    if not wavs_16k:
        return np.zeros((0, 4608), dtype=np.float32)

    model = get_wavlm_model()
    target_len = max(len(w) for w in wavs_16k)
    padded = []
    for w in wavs_16k:
        w = np.asarray(w, dtype=np.float32)
        if len(w) < target_len:
            w = np.pad(w, (0, target_len - len(w)), mode="constant")
        elif len(w) > target_len:
            w = w[:target_len]
        padded.append(w)

    x = torch.from_numpy(np.stack(padded)).float()
    feats, _ = model.extract_features(x, num_layers=10)
    # Katman 3, 6, 9 (0-indeksli: 2, 5, 8) -> erken akustik + orta prozodik/vocoder katmanları
    pooled = []
    for li in (2, 5, 8):
        h = feats[li]  # (B, T, 768)
        m = h.mean(dim=1)
        s = h.std(dim=1, unbiased=False)
        pooled.append(torch.cat([m, s], dim=1))
    out = torch.cat(pooled, dim=1).cpu().numpy().astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def resample_windows_to_16k(windows: List[np.ndarray], orig_sr: int, target_sec: float = 3.0) -> List[np.ndarray]:
    """22.05 kHz (veya herhangi bir sr) pencere listesini WavLM için 16 kHz sabit uzunluğa çevirir."""
    target_len = int(_WAVLM_SR * target_sec)
    out = []
    for w in windows:
        w = np.asarray(w, dtype=np.float32)
        if orig_sr != _WAVLM_SR:
            w = librosa.resample(w, orig_sr=orig_sr, target_sr=_WAVLM_SR).astype(np.float32)
        if len(w) < target_len:
            w = np.pad(w, (0, target_len - len(w)), mode="constant")
        elif len(w) > target_len:
            st = (len(w) - target_len) // 2
            w = w[st:st + target_len]
        out.append(w)
    return out
