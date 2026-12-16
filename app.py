"""
app.py
VOICEGUARD AI // Gerçek ve Yapay Zeka (Deepfake) Ses Analiz ve Tespit Platformu
Gelişmiş Akustik Biyometri, Canlı Mikrofon Kaydı (MediaRecorder + WAV), MFCC Spektrogramı ve Karar Motoru

Çalıştırma:
    python app.py
Tarayıcıda otomatik olarak açılır: http://127.0.0.1:8000
"""

import os
import sys
import io
import json
import time
import base64
import shutil
import subprocess
import webbrowser
import uuid
from pathlib import Path
from typing import Optional, Dict, List

# Windows konsol UTF-8 desteği
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Matplotlib headless backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
import soundfile as sf
import librosa
import librosa.display

import uvicorn
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# Proje iç modülleri
from src.config import (
    REAL_VOICES_DIR,
    FAKE_VOICES_DIR,
    REAL_ANIMALS_DIR,
    FAKE_ANIMALS_DIR,
    CORRUPTED_DIR,
    SAMPLE_RATE,
    N_MFCC,
    MIN_RMS_THRESHOLD,
    SAVED_MODEL_PATH,
    SAVED_META_PATH
)
from src.clean_and_validate import DatasetValidator
from src.feature_extractor import MFCCFeatureExtractor, preprocess_audio, compute_rms
from src.model import VoiceClassifier
from src.native_audio import NativeAudioEngine

app = FastAPI(
    title="VOICEDETECTION - Canlı Ses Tespit ve Analiz Platformu",
    description="Gelişmiş Akustik Biyometri ve Makine Öğrenmesi ile Sentetik Ses Dedektörü"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Klasörleri güvenceye al
REAL_VOICES_DIR.mkdir(parents=True, exist_ok=True)
FAKE_VOICES_DIR.mkdir(parents=True, exist_ok=True)
REAL_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)
FAKE_ANIMALS_DIR.mkdir(parents=True, exist_ok=True)
CORRUPTED_DIR.mkdir(parents=True, exist_ok=True)
TEMP_UPLOADS_DIR = CURRENT_DIR / "dataset" / "user_uploads"
TEMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

# Başlangıçta tamamen sessiz kalmış eski geçici kayıtları temizle
for _old in TEMP_UPLOADS_DIR.glob("*.wav"):
    try:
        _y, _ = sf.read(str(_old), dtype="float32")
        if len(_y) == 0 or compute_rms(_y) < 1e-4:
            _old.unlink()
    except Exception:
        pass

extractor = MFCCFeatureExtractor()
classifier = VoiceClassifier()
classifier.load_model()
if getattr(classifier, "uses_wavlm", False):
    try:
        from src.wavlm_encoder import get_wavlm_model
        get_wavlm_model()
    except Exception:
        pass
native_audio = NativeAudioEngine(target_sr=SAMPLE_RATE)


# ============================================================================
# GÖRSELLEŞTİRME VE AKUSTİK HESAPLAMA MOTORU
# ============================================================================

def generate_spectrogram_plot(audio: np.ndarray, sr: int, n_mfcc: int = 20) -> str:
    """VoiceGuard Lab (Pro Audio) mat antrasit & sinyal turuncusu yüksek çözünürlüklü Mel spektrogramı üretir."""
    from matplotlib.colors import LinearSegmentedColormap

    lab_cmap = LinearSegmentedColormap.from_list(
        "voiceguard_lab",
        ["#0F1115", "#171C24", "#2B2624", "#6B321C", "#C84F1E", "#FF7235", "#FFC08A"],
        N=256
    )

    fig = plt.figure(figsize=(9.5, 2.0), dpi=120)
    fig.patch.set_facecolor('#101215')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor('#101215')

    mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=2048, hop_length=256, n_mels=96, fmax=sr // 2)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    librosa.display.specshow(mel_db, sr=sr, hop_length=256, x_axis=None, y_axis='mel', ax=ax, cmap=lab_cmap, vmin=-72, vmax=0)

    ax.axis('off')
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='#101215', edgecolor='none')
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def process_audio_metrics(audio: np.ndarray, sr: int, file_path_for_model: Optional[Path] = None) -> Dict[str, any]:
    """Herhangi bir ses sinyalinden MFCC ve akustik parmak izi metriklerini çıkarır."""
    duration = len(audio) / sr if sr > 0 else 0.0
    raw_rms = compute_rms(audio)
    raw_peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    is_silent = (raw_rms < MIN_RMS_THRESHOLD) or (duration < 0.25)

    # Görselleştirme için normalize edilmiş aktif ses
    vis_audio = preprocess_audio(audio, sr=sr, trim_silence=True, normalize=True, target_duration=None) if not is_silent else audio

    # 1. 20 MFCC katsayısı
    mfccs = librosa.feature.mfcc(y=vis_audio, sr=sr, n_mfcc=N_MFCC, n_fft=2048, hop_length=512)
    mfcc_means = [float(x) for x in np.mean(mfccs, axis=1)]
    mfcc_stds = [float(x) for x in np.std(mfccs, axis=1)]

    # 2. Akustik İleri Düzey Göstergeler
    spec_cent = float(np.mean(librosa.feature.spectral_centroid(y=vis_audio, sr=sr)))
    spec_bw = float(np.mean(librosa.feature.spectral_bandwidth(y=vis_audio, sr=sr)))
    spec_rolloff = float(np.mean(librosa.feature.spectral_rolloff(y=vis_audio, sr=sr, roll_percent=0.85)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y=vis_audio)))
    rms_energy = float(np.mean(librosa.feature.rms(y=vis_audio)))

    # 3. Model Tahmini
    if is_silent:
        pred_info = {
            "is_silent": True,
            "raw_rms": round(raw_rms, 6),
            "raw_peak": round(raw_peak, 6),
            "predicted_label": "Ses Algılanamadı (Sessiz Kayıt)",
            "predicted_class": -1,
            "confidence_percentage": 0.0,
            "real_probability": 0.0,
            "fake_probability": 0.0,
            "formatted_output": "Ses Algılanamadı",
            "error": "Mikrofondan veya dosyadan yeterli ses sinyali gelmedi. Lütfen yukarıdaki listeden doğru mikrofonu seçip konuşun."
        }
    else:
        pred_info = {
            "is_silent": False,
            "predicted_label": "Model Hazır Değil",
            "predicted_class": -1,
            "confidence_percentage": 0.0,
            "real_probability": 0.5,
            "fake_probability": 0.5,
            "formatted_output": "Model Eğitilmemiş"
        }
        if file_path_for_model and file_path_for_model.exists():
            if not classifier.is_trained:
                classifier.load_model()
            if classifier.is_trained:
                try:
                    pred_info = classifier.predict_audio_file(file_path_for_model)
                except Exception as e:
                    pred_info["error"] = str(e)

    # 4. Spektrogram görseli
    spectrogram_b64 = generate_spectrogram_plot(vis_audio, sr, n_mfcc=N_MFCC)

    # 5. Radar Grafiği için Normalize Edilmiş Akustik Parmak İzi (0-100 ölçeği)
    norm_centroid = min(100.0, max(5.0, (spec_cent / 4000.0) * 100))
    norm_bandwidth = min(100.0, max(5.0, (spec_bw / 3500.0) * 100))
    norm_rolloff = min(100.0, max(5.0, (spec_rolloff / 8000.0) * 100))
    norm_zcr = min(100.0, max(5.0, (zcr / 0.15) * 100))
    norm_energy = min(100.0, max(5.0, (rms_energy / 0.25) * 100))
    norm_mfcc1 = min(100.0, max(5.0, ((abs(mfcc_means[0])) / 400.0) * 100))

    radar_scores = [
        round(norm_centroid, 1),
        round(norm_bandwidth, 1),
        round(norm_rolloff, 1),
        round(norm_zcr, 1),
        round(norm_energy, 1),
        round(norm_mfcc1, 1)
    ]

    feature_dim = int(classifier.scaler.n_features_in_) if (classifier.is_trained and hasattr(classifier.scaler, "n_features_in_")) else 146

    return {
        "duration_seconds": round(duration, 2),
        "sample_rate": sr,
        "is_silent": is_silent,
        "raw_rms": round(raw_rms, 5),
        "mfcc_means": [round(m, 2) for m in mfcc_means],
        "mfcc_stds": [round(s, 2) for s in mfcc_stds],
        "acoustic_stats": {
            "spectral_centroid": round(spec_cent, 1),
            "spectral_bandwidth": round(spec_bw, 1),
            "spectral_rolloff": round(spec_rolloff, 1),
            "zero_crossing_rate": round(zcr, 4),
            "rms_energy": round(rms_energy, 4),
            "total_feature_vector_size": feature_dim
        },
        "radar_scores": radar_scores,
        "spectrogram_b64": spectrogram_b64,
        "prediction": pred_info
    }


def _select_diverse_preview(files: List[str], max_items: int = 40) -> List[str]:
    """2500+ dosya olduğunda açılır menüde her kaynaktan dengeli örnekler gösterir."""
    if len(files) <= max_items:
        return files
    buckets: Dict[str, List[str]] = {}
    for f in files:
        prefix = "_".join(f.split("_")[:3])
        buckets.setdefault(prefix, []).append(f)
    selected = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < max_items:
        added = False
        for k in keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                added = True
                if len(selected) >= max_items:
                    break
        if not added:
            break
        idx += 1
    return selected


# ============================================================================
# API ENDPOINT'LERİ
# ============================================================================

@app.get("/api/system/status")
def get_system_status():
    """Sistem ve eğitilmiş model durumunu döner."""
    meta = {}
    if SAVED_META_PATH.exists():
        try:
            meta = json.loads(SAVED_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    return {
        "status": "online",
        "python_version": sys.version.split()[0],
        "model_loaded": classifier.is_trained or SAVED_MODEL_PATH.exists(),
        "n_estimators": int(getattr(classifier.model, "n_estimators", 300)) if classifier.is_trained else 300,
        "feature_dim": int(classifier.scaler.n_features_in_) if (classifier.is_trained and hasattr(classifier.scaler, "n_features_in_")) else 160,
        "meta": meta
    }


def _resolve_audio_dir(category: str) -> Path:
    cat = (category or "").strip().lower()
    if cat == "real":
        return REAL_VOICES_DIR
    elif cat == "fake":
        return FAKE_VOICES_DIR
    elif cat == "real_animal":
        return REAL_ANIMALS_DIR
    elif cat == "fake_animal":
        return FAKE_ANIMALS_DIR
    elif cat == "upload":
        return TEMP_UPLOADS_DIR
    elif cat == "quarantine":
        return CORRUPTED_DIR
    raise HTTPException(status_code=400, detail=f"Geçersiz ses kategorisi: {category}")


def _resolve_audio_path(category: str, filename: str) -> Path:
    base_dir = _resolve_audio_dir(category).resolve()
    safe_name = Path(filename).name
    if not safe_name or safe_name in (".", ".."):
        raise HTTPException(status_code=400, detail="Geçersiz dosya adı.")
    target = (base_dir / safe_name).resolve()
    if target.parent != base_dir:
        raise HTTPException(status_code=400, detail="Geçersiz dosya yolu.")
    return target


@app.get("/api/dataset/list")
def list_dataset_samples():
    """Mevcut hazır seslerin sayılarını ve dengeli önizleme listesini döndürür."""
    real_files = sorted([p.name for p in REAL_VOICES_DIR.glob("*") if p.is_file()])
    fake_files = sorted([p.name for p in FAKE_VOICES_DIR.glob("*") if p.is_file()])
    real_animal_files = sorted([p.name for p in REAL_ANIMALS_DIR.glob("*") if p.is_file()])
    fake_animal_files = sorted([p.name for p in FAKE_ANIMALS_DIR.glob("*") if p.is_file()])
    upload_files = sorted([p.name for p in TEMP_UPLOADS_DIR.glob("*") if p.is_file()])
    corrupted_files = sorted([p.name for p in CORRUPTED_DIR.glob("*") if p.is_file()])

    # Özel eklenen sesleri en üstte göster
    custom_real = [f for f in real_files if f.startswith(("custom_", "laptop_"))]
    other_real = [f for f in real_files if not f.startswith(("custom_", "laptop_"))]
    custom_fake = [f for f in fake_files if f.startswith("custom_")]
    other_fake = [f for f in fake_files if not f.startswith("custom_")]

    real_preview = custom_real[:20] + _select_diverse_preview(other_real, max_items=35)
    fake_preview = custom_fake[:20] + _select_diverse_preview(other_fake, max_items=35)

    # Kedi/köpek örneklerini gerçek ve yapay hayvan listelerinin en üstünde göster
    priority_animals = [f for f in real_animal_files if f.startswith(("esc50_cat_", "esc50_dog_"))]
    other_animals = [f for f in real_animal_files if not f.startswith(("esc50_cat_", "esc50_dog_"))]
    animal_preview = _select_diverse_preview(priority_animals, max_items=12) + _select_diverse_preview(other_animals, max_items=16)

    priority_fake_animals = [f for f in fake_animal_files if f.startswith(("ai_cat_", "ai_dog_"))]
    other_fake_animals = [f for f in fake_animal_files if not f.startswith(("ai_cat_", "ai_dog_"))]
    fake_animal_preview = _select_diverse_preview(priority_fake_animals, max_items=12) + _select_diverse_preview(other_fake_animals, max_items=16)

    return {
        "real_count": len(real_files),
        "fake_count": len(fake_files),
        "real_animal_count": len(real_animal_files),
        "fake_animal_count": len(fake_animal_files),
        "upload_count": len(upload_files),
        "corrupted_count": len(corrupted_files),
        "real_samples": real_preview,
        "fake_samples": fake_preview,
        "real_animal_samples": animal_preview,
        "fake_animal_samples": fake_animal_preview,
        "corrupted_samples": corrupted_files[:50]
    }


@app.get("/api/dataset/browse")
def browse_audio_files(category: str = "upload", q: str = "", limit: int = 80):
    """Sistemdeki tüm ses dosyalarını (kayıtlarım, gerçek, yapay, karantina) arama ve silme için listeler."""
    cat = (category or "upload").strip().lower()
    query = (q or "").strip().lower()
    limit = max(10, min(limit, 250))

    cats = ["upload", "real", "fake", "quarantine"] if cat == "all" else [cat]
    items = []
    total_matched = 0

    for c in cats:
        folder = _resolve_audio_dir(c)
        if not folder.exists():
            continue
        entries = []
        for p in folder.iterdir():
            if not p.is_file():
                continue
            if query and query not in p.name.lower():
                continue
            try:
                st = p.stat()
                entries.append((p, st.st_mtime, st.st_size))
            except Exception:
                continue

        # Özel eklenenler (custom_) ve en yeni kayıtlar en üstte
        entries.sort(key=lambda x: (0 if x[0].name.startswith(("custom_", "mic_", "user_")) else 1, -x[1]))
        total_matched += len(entries)

        for p, mtime, size_bytes in entries[:limit]:
            items.append({
                "category": c,
                "filename": p.name,
                "size_kb": round(size_bytes / 1024.0, 1),
                "modified": time.strftime("%d.%m.%Y %H:%M", time.localtime(mtime)),
                "is_custom": p.name.startswith(("custom_", "mic_", "user_")),
                "audio_url": f"/api/audio/{c}/{p.name}"
            })

    return {
        "category": cat,
        "query": query,
        "total_matched": total_matched,
        "returned": len(items[:limit]),
        "items": items[:limit]
    }


@app.delete("/api/audio/{category}/{filename}")
def delete_audio_file(category: str, filename: str):
    """İstenen herhangi bir ses dosyasını (kendi kaydınız veya veri setindeki ses) diskten kalıcı olarak siler."""
    target = _resolve_audio_path(category, filename)
    if not target.exists():
        return {
            "status": "not_found",
            "deleted": False,
            "category": category,
            "filename": target.name,
            "message": f"'{target.name}' dosyası zaten diskte bulunmuyor."
        }
    try:
        target.unlink()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dosya silinemedi: {e}")

    return {
        "status": "deleted",
        "deleted": True,
        "category": category,
        "filename": target.name,
        "message": f"'{target.name}' diskten kalıcı olarak silindi."
    }


@app.post("/api/audio/delete")
def delete_audio_file_post(category: str = Form(...), filename: str = Form(...)):
    """POST uyumlu kalıcı ses dosyası silme uç noktası."""
    return delete_audio_file(category=category, filename=filename)


@app.get("/api/audio/{category}/{filename}")
def stream_audio_file(category: str, filename: str):
    """Tarayıcıda ses oynatımı için stream sağlar."""
    p = _resolve_audio_path(category, filename)
    if not p.exists():
        raise HTTPException(status_code=404, detail="Ses dosyası bulunamadı")

    media_type = "audio/wav" if p.suffix.lower() == ".wav" else "audio/mpeg"
    return FileResponse(path=p, media_type=media_type, filename=p.name)


@app.post("/api/analyze/sample")
def analyze_existing_sample(category: str = Form(...), filename: str = Form(...)):
    """Veri setindeki kayıtlı bir sesi analiz eder."""
    target = _resolve_audio_path(category, filename)

    if not target.exists():
        raise HTTPException(status_code=404, detail="Dosya bulunamadı")

    try:
        audio, sr = decode_audio_universal(target, target_sr=SAMPLE_RATE)
    except Exception:
        raise HTTPException(status_code=400, detail="Bu dosya bozuk veya okunamıyor. Veri Havuzu -> 'Doğrula & Bozukları Ayıkla' işlemini çalıştırın.")
    res = process_audio_metrics(audio, sr, file_path_for_model=target)
    res["filename"] = target.name
    res["category"] = category
    res["audio_url"] = f"/api/audio/{category}/{target.name}"
    return res


def _get_ffmpeg_exe() -> Optional[str]:
    """Önce paketle gelen imageio-ffmpeg binary'sini, yoksa sistem PATH'indeki ffmpeg'i bulur."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def decode_audio_universal(raw_path: Path, target_sr: int = SAMPLE_RATE):
    """
    WAV, MP3, FLAC, OGG, M4A, AAC, OPUS, WEBM, MP4, WMA, AMR, 3GP dahil tüm ses
    formatlarını mono float32 numpy dizisine (target_sr Hz) dönüştürür.
    """
    last_err = None

    # 1. Hızlı yerel okuma (WAV, FLAC, OGG, MP3)
    try:
        audio, orig_sr = sf.read(str(raw_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if orig_sr != target_sr:
            audio = librosa.resample(audio.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr)
        return audio.astype(np.float32), target_sr
    except Exception as e:
        last_err = e

    # 2. FFmpeg evrensel dönüştürücü (M4A, AAC, MP4, OPUS, WEBM, WMA, AMR, 3GP vb.)
    ffmpeg_exe = _get_ffmpeg_exe()
    if ffmpeg_exe:
        tmp_wav = raw_path.with_name(f"{raw_path.stem}_ffdec.wav")
        try:
            cmd = [
                ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(raw_path),
                "-vn", "-ac", "1", "-ar", str(target_sr),
                "-acodec", "pcm_f32le", str(tmp_wav)
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                audio, _ = sf.read(str(tmp_wav), dtype="float32")
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                return audio.astype(np.float32), target_sr
            else:
                last_err = RuntimeError((proc.stderr or "FFmpeg dönüştürme hatası").strip())
        except Exception as e:
            last_err = e
        finally:
            if tmp_wav.exists():
                try:
                    tmp_wav.unlink()
                except Exception:
                    pass

    # 3. Son çare: librosa fallback
    try:
        audio, sr = librosa.load(str(raw_path), sr=target_sr, mono=True)
        return audio.astype(np.float32), sr
    except Exception as e:
        raise RuntimeError(f"Desteklenmeyen veya bozuk ses dosyası ({raw_path.suffix}): {last_err or e}")


@app.post("/api/analyze/upload")
async def upload_and_analyze(file: UploadFile = File(...)):
    """
    Kullanıcının bilgisayarından/telefonundan yüklediği (WAV, MP3, M4A, AAC, FLAC, OGG, OPUS, WEBM, MP4 vb.)
    ses dosyasını standart WAV'a çevirir ve analiz eder.
    """
    ext = Path(file.filename).suffix.lower() if file.filename else ".wav"
    if not ext or len(ext) > 8:
        ext = ".bin"

    uid = uuid.uuid4().hex[:8]
    raw_path = TEMP_UPLOADS_DIR / f"raw_{uid}{ext}"
    wav_filename = f"user_{uid}.wav"
    wav_path = TEMP_UPLOADS_DIR / wav_filename

    contents = await file.read()
    if len(contents) < 256:
        raise HTTPException(status_code=400, detail="Gönderilen ses verisi boş.")

    with open(raw_path, "wb") as f:
        f.write(contents)

    try:
        audio, sr = decode_audio_universal(raw_path, target_sr=SAMPLE_RATE)
    except Exception as e:
        if raw_path.exists():
            raw_path.unlink()
        raise HTTPException(status_code=400, detail=f"Ses formatı çözümlenemedi: {e}")

    # Standart WAV olarak kaydet (tarayıcı WaveSurfer oynatımı ve model için)
    sf.write(str(wav_path), audio.astype(np.float32), sr)
    if raw_path.exists() and raw_path != wav_path:
        raw_path.unlink()

    res = process_audio_metrics(audio, sr, file_path_for_model=wav_path)
    res["filename"] = wav_filename
    res["original_name"] = file.filename or wav_filename
    res["category"] = "upload"
    res["audio_url"] = f"/api/audio/upload/{wav_filename}"
    return res


@app.post("/api/dataset/save-uploaded")
def save_uploaded_to_dataset(filename: str = Form(...), target_category: str = Form(...)):
    """Kullanıcının yüklediği veya kaydettiği sesi kalıcı olarak veri setine dahil eder."""
    src = TEMP_UPLOADS_DIR / filename
    if not src.exists():
        raise HTTPException(status_code=404, detail="Yüklenen dosya bulunamadı.")

    audio, sr = librosa.load(str(src), sr=SAMPLE_RATE, mono=True)
    if compute_rms(audio) < MIN_RMS_THRESHOLD:
        raise HTTPException(status_code=400, detail="Bu kayıt tamamen sessiz! Sessiz kayıt veri setine eklenemez.")

    target_dir = REAL_VOICES_DIR if target_category == "real" else FAKE_VOICES_DIR
    new_name = f"custom_{target_category}_{int(time.time())}.wav"
    dest = target_dir / new_name

    sf.write(str(dest), audio.astype(np.float32), SAMPLE_RATE)

    return {
        "status": "success",
        "message": f"Ses '{target_dir.name}' klasörüne '{new_name}' adıyla eklendi! Modelin bu yeni sesi öğrenmesi için 'Veri Havuzu -> Modeli Yeniden Eğit' butonuna basabilirsiniz.",
        "new_filename": new_name,
        "new_category": target_category
    }


@app.post("/api/model/retrain")
def retrain_model_live():
    """Veri setindeki tüm seslerle (kullanıcının ekledikleri dahil) modeli yeniden eğitir ve belleğe yükler."""
    from main import run_full_pipeline
    meta = run_full_pipeline(augment_train=True)
    if not meta:
        raise HTTPException(status_code=400, detail="Yeterli eğitim verisi bulunamadı.")
    classifier.load_model()
    return {"status": "success", "meta": meta}


@app.post("/api/dataset/clean")
def run_dataset_cleaner():
    """Bozuk/sessiz dosyaları ayıklayan karantina motorunu çalıştırır."""
    validator = DatasetValidator(quarantine_invalid=True)
    report = validator.run_cleaning_and_audit()
    return {"status": "success", "report": report}


@app.post("/api/dataset/inject-corrupted")
def inject_corrupted():
    """Test için yapay bozuk dosyalar ekler."""
    f1 = REAL_VOICES_DIR / "demo_bozuk_bos_dosya.wav"
    with open(f1, "wb") as f:
        pass

    f2 = FAKE_VOICES_DIR / "demo_bozuk_gecersiz_header.wav"
    with open(f2, "wb") as f:
        f.write(b"RIFF\x00\x00\x00\x00WAVEfmt \x00\x00\x00\x00BAD_DATA")

    return {"status": "success", "message": "2 adet bozuk test dosyası eklendi."}


# ============================================================================
# WINDOWS DONANIM SES MOTORU API'LERİ (CİHAZ TARA, DİREKT MONİTÖR, CANLI KAYIT)
# ============================================================================

@app.get("/api/audio/devices")
def get_native_audio_devices(rescan: bool = True):
    """Bilgisayardaki tüm Windows mikrofon & kulaklık girişlerini ve mute durumunu döndürür."""
    try:
        return native_audio.list_input_devices(rescan=rescan)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ses cihazları taranamadı: {e}")


@app.post("/api/audio/monitor/start")
def start_native_monitor(device_id: Optional[int] = Form(None)):
    """Mikrofon Testi: Kullanıcının kendi sesini kulaklık/hoparlörden canlı duymasını sağlar."""
    try:
        return native_audio.start_monitor(device_id=device_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Mikrofon testi başlatılamadı: {e}")


@app.post("/api/audio/monitor/stop")
def stop_native_monitor():
    """Mikrofon testini durdurur."""
    native_audio.stop()
    return {"status": "stopped"}


@app.post("/api/audio/record/start")
def start_native_record(device_id: Optional[int] = Form(None)):
    """Seçili Windows mikrofonundan doğrudan donanım ses kaydı başlatır."""
    try:
        return native_audio.start_recording(device_id=device_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Kayıt başlatılamadı: {e}")


@app.post("/api/audio/record/stop")
def stop_native_record():
    """Donanım ses kaydını durdurur, WAV'a kaydeder ve doğrudan yapay zeka analizini döndürür."""
    uid = uuid.uuid4().hex[:8]
    wav_filename = f"mic_{uid}.wav"
    wav_path = TEMP_UPLOADS_DIR / wav_filename

    rec = native_audio.stop_recording_and_save(wav_path)
    if not rec.get("ok"):
        raise HTTPException(status_code=400, detail=rec.get("error", "Kayıt alınamadı."))

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    res = process_audio_metrics(audio, sr, file_path_for_model=wav_path)
    res["filename"] = wav_filename
    res["original_name"] = f"Mikrofon ({rec.get('device_name', 'PC')})"
    res["category"] = "upload"
    res["audio_url"] = f"/api/audio/upload/{wav_filename}"
    return res


@app.get("/api/audio/live")
def get_live_audio_frame():
    """Adobe Audition canlı kayıt ekranı için anlık tepe noktaları, dB VU ve 64-bant FFT döner."""
    return native_audio.get_live_frame()


# ============================================================================
# ANDROID PWA DESTEĞİ (manifest.json, Service Worker, Uygulama İkonu)
# ============================================================================

@app.get("/manifest.json")
def pwa_manifest():
    return JSONResponse({
        "name": "VOICEDETECTION - Akustik Ses Analiz Konsolu",
        "short_name": "VOICEDETECTION",
        "description": "Gerçek ve Yapay Zeka (Deepfake) Ses Analiz ve Tespit Platformu",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#111215",
        "theme_color": "#111215",
        "orientation": "portrait-primary",
        "icons": [
            {"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any maskable"}
        ]
    })


@app.get("/icon.svg")
def pwa_icon():
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
    <defs>
      <linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#06b6d4"/>
        <stop offset="50%" stop-color="#2563eb"/>
        <stop offset="100%" stop-color="#9333ea"/>
      </linearGradient>
    </defs>
    <rect width="512" height="512" rx="112" fill="#060911"/>
    <rect x="36" y="36" width="440" height="440" rx="88" fill="url(#g)" opacity="0.18"/>
    <g fill="none" stroke="url(#g)" stroke-width="24" stroke-linecap="round">
      <line x1="116" y1="220" x2="116" y2="292"/>
      <line x1="172" y1="168" x2="172" y2="344"/>
      <line x1="228" y1="116" x2="228" y2="396"/>
      <line x1="284" y1="148" x2="284" y2="364"/>
      <line x1="340" y1="188" x2="340" y2="324"/>
      <line x1="396" y1="224" x2="396" y2="288"/>
    </g>
    </svg>"""
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/sw.js")
def pwa_service_worker():
    js = """self.addEventListener('install', (e) => { self.skipWaiting(); });
self.addEventListener('activate', (e) => { e.waitUntil(self.clients.claim()); });
self.addEventListener('fetch', (e) => { e.respondWith(fetch(e.request)); });
"""
    return Response(content=js, media_type="application/javascript")


# ============================================================================
# MODERN VE CANLI KULLANICI ARAYÜZÜ (HTML5 + TAILWIND + CHART.JS + WAVESURFER)
# ============================================================================

@app.get("/", response_class=HTMLResponse)
def index_page():
    ui_path = CURRENT_DIR / "web_ui.html"
    if ui_path.exists():
        return HTMLResponse(content=ui_path.read_text(encoding="utf-8"))
    return MODERN_HTML


MODERN_HTML = """<!DOCTYPE html>
<html lang="tr" class="dark">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <meta name="theme-color" content="#060911">
    <meta name="mobile-web-app-capable" content="yes">
    <meta name="apple-mobile-web-app-capable" content="yes">
    <link rel="manifest" href="/manifest.json">
    <link rel="icon" type="image/svg+xml" href="/icon.svg">
    <title>VOICEGUARD AI // Akustik Biyometri & Sentetik Ses Dedektörü</title>

    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">

    <script src="https://cdn.tailwindcss.com"></script>
    <script>
        tailwind.config = {
            darkMode: 'class',
            theme: {
                extend: {
                    fontFamily: {
                        sans: ['Plus Jakarta Sans', 'sans-serif'],
                        mono: ['JetBrains Mono', 'monospace'],
                    },
                    animation: {
                        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
                        'glow': 'glow 2s ease-in-out infinite alternate',
                    },
                    keyframes: {
                        glow: {
                            '0%': { boxShadow: '0 0 15px rgba(34, 211, 238, 0.3)' },
                            '100%': { boxShadow: '0 0 30px rgba(168, 85, 247, 0.6)' },
                        }
                    }
                }
            }
        }
    </script>

    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://unpkg.com/wavesurfer.js@7/dist/wavesurfer.min.js"></script>

    <style>
        body {
            background-color: #060911;
            background-image:
                radial-gradient(at 0% 0%, rgba(14, 165, 233, 0.12) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(168, 85, 247, 0.10) 0px, transparent 50%);
            background-attachment: fixed;
        }
        .glass-card {
            background: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(51, 65, 85, 0.5);
        }
        .glass-card-glow {
            background: rgba(15, 23, 42, 0.82);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(56, 189, 248, 0.3);
            box-shadow: 0 0 25px -5px rgba(56, 189, 248, 0.15);
        }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: #0b0f19; }
        ::-webkit-scrollbar-thumb { background: #1e293b; border-radius: 4px; }
        ::-webkit-scrollbar-thumb:hover { background: #38bdf8; }
    </style>
</head>
<body class="text-slate-100 min-h-screen flex flex-col font-sans selection:bg-cyan-500 selection:text-black">

    <!-- ÜST NAVBAR -->
    <header class="sticky top-0 z-50 glass-card border-b border-slate-800/80 px-4 sm:px-8 py-3.5">
        <div class="max-w-7xl mx-auto flex flex-wrap justify-between items-center gap-4">
            <div class="flex items-center space-x-3.5">
                <div class="w-10 h-10 rounded-xl bg-gradient-to-tr from-cyan-500 via-blue-600 to-purple-600 flex items-center justify-center shadow-lg shadow-cyan-500/20 animate-glow">
                    <i class="fa-solid fa-fingerprint text-white text-xl"></i>
                </div>
                <div>
                    <div class="flex items-center space-x-2">
                        <span class="text-xs font-black uppercase tracking-widest text-cyan-400 font-mono">VOICEGUARD AI</span>
                        <span class="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping"></span>
                        <span class="text-[11px] text-emerald-400 font-mono">LIVE CLASSIFIER</span>
                    </div>
                    <h1 class="text-base sm:text-lg font-extrabold text-white tracking-tight">Gerçek & Sentetik Ses Dedektörü</h1>
                </div>
            </div>

            <div class="flex items-center space-x-3">
                <div class="hidden md:flex items-center space-x-3 text-xs font-mono bg-slate-900/90 border border-slate-800 rounded-lg px-3 py-1.5">
                    <span class="flex items-center text-emerald-400">
                        <i class="fa-solid fa-shield-halved mr-1.5"></i> <span id="hdr-model-trees">RF-300</span>
                    </span>
                    <span class="text-slate-600">|</span>
                    <span class="flex items-center text-cyan-400">
                        <i class="fa-solid fa-wave-square mr-1.5"></i> <span id="hdr-feature-dim">146 Dim</span>
                    </span>
                    <span class="text-slate-600">|</span>
                    <span class="flex items-center text-amber-400">
                        <i class="fa-solid fa-bullseye mr-1.5"></i> Doğruluk: <span id="hdr-accuracy" class="ml-1 font-bold">%--</span>
                    </span>
                </div>

                <button onclick="toggleDatasetModal()" class="px-3.5 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 rounded-lg text-xs font-semibold transition flex items-center space-x-1.5 shadow">
                    <i class="fa-solid fa-database text-cyan-400"></i>
                    <span>Veri Havuzu (<span id="total-samples-count">...</span>)</span>
                </button>
            </div>
        </div>
    </header>

    <!-- ANA GÖVDE -->
    <main class="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 lg:p-8 space-y-6">

        <!-- BÖLÜM 1: SES GİRİŞ SEÇİCİSİ -->
        <div class="grid grid-cols-1 lg:grid-cols-3 gap-6">

            <!-- 1. KART: CANLI MİKROFON -->
            <div class="glass-card rounded-2xl p-5 flex flex-col justify-between border-t-2 border-t-rose-500/80 hover:border-slate-600 transition">
                <div>
                    <div class="flex items-center justify-between mb-2">
                        <span class="text-xs font-bold uppercase tracking-wider text-rose-400 font-mono flex items-center">
                            <i class="fa-solid fa-microphone-lines mr-1.5"></i> Canlı Mikrofon
                        </span>
                        <span id="recording-badge" class="hidden px-2 py-0.5 rounded-full text-[10px] font-bold bg-rose-500/20 text-rose-400 border border-rose-500/40 animate-pulse">
                            KAYDEDİLİYOR
                        </span>
                    </div>
                    <h3 class="text-sm font-bold text-white">Kendi Sesini Kaydet ve Test Et</h3>

                    <!-- Mikrofon Cihazı Seçici -->
                    <div class="mt-2.5 flex items-center space-x-1.5">
                        <select id="mic-device-select" class="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-[11px] text-slate-200 font-mono focus:outline-none focus:border-rose-400 truncate">
                            <option value="">Varsayılan Mikrofon</option>
                        </select>
                        <button onclick="refreshMicDevices()" title="Mikrofonları Yenile" class="px-2 py-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-700 rounded-lg text-[11px] text-slate-300">
                            <i class="fa-solid fa-rotate"></i>
                        </button>
                    </div>
                </div>

                <!-- Canlı Dalga Canvas + Ses Seviyesi Göstergesi -->
                <div class="my-3 space-y-1.5">
                    <div class="h-16 bg-slate-950/90 rounded-xl border border-slate-800/80 overflow-hidden flex items-center justify-center relative">
                        <canvas id="mic-canvas" class="w-full h-full block"></canvas>
                        <div id="mic-placeholder" class="absolute text-[11px] text-slate-500 font-mono">Mikrofon Beklemede</div>
                    </div>
                    <!-- Canlı Ses Seviyesi Barı -->
                    <div class="flex items-center space-x-2 text-[10px] font-mono">
                        <span class="text-slate-400">Seviye:</span>
                        <div class="flex-1 h-2 bg-slate-950 rounded-full overflow-hidden border border-slate-800">
                            <div id="mic-level-bar" class="h-full w-0 bg-gradient-to-r from-emerald-400 via-amber-400 to-rose-500 transition-all duration-75"></div>
                        </div>
                        <span id="mic-level-text" class="text-slate-400 w-16 text-right">Sessiz</span>
                    </div>
                </div>

                <!-- Hata / Uyarı Kutusu -->
                <div id="mic-warning" class="hidden mb-2 p-2 rounded-lg bg-amber-950/50 border border-amber-700/60 text-[11px] text-amber-300"></div>

                <div class="flex items-center space-x-2">
                    <button id="btn-record-toggle" onclick="toggleRecording()" class="flex-1 py-2.5 px-4 bg-gradient-to-r from-rose-600 to-pink-600 hover:from-rose-500 hover:to-pink-500 text-white rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 shadow-lg shadow-rose-900/30">
                        <i id="record-icon" class="fa-solid fa-microphone"></i>
                        <span id="record-text">Kayıt Başlat</span>
                    </button>
                    <span id="record-timer" class="text-xs font-mono font-bold text-slate-400 px-2.5 py-2 bg-slate-950 rounded-lg border border-slate-800">00:00</span>
                </div>
            </div>

            <!-- 2. KART: BİLGİSAYARDAN SES YÜKLE -->
            <div class="glass-card rounded-2xl p-5 flex flex-col justify-between border-t-2 border-t-cyan-500/80 hover:border-slate-600 transition">
                <div>
                    <div class="flex items-center justify-between mb-2">
                        <span class="text-xs font-bold uppercase tracking-wider text-cyan-400 font-mono flex items-center">
                            <i class="fa-solid fa-cloud-arrow-up mr-1.5"></i> Kendi Ses Dosyanı Yükle
                        </span>
                        <span class="text-[10px] text-slate-500 font-mono">WAV, MP3, FLAC</span>
                    </div>
                    <h3 class="text-sm font-bold text-white">Sürükle-Bırak veya Dosya Seç</h3>
                    <p class="text-xs text-slate-400 mt-1">Bilgisayarınızdaki herhangi bir ses kaydını analiz motoruna yükleyin.</p>
                </div>

                <div id="drop-zone" onclick="document.getElementById('file-input').click()" class="my-4 h-24 border-2 border-dashed border-slate-700/80 hover:border-cyan-400/60 rounded-xl bg-slate-950/40 flex flex-col items-center justify-center cursor-pointer transition group">
                    <i class="fa-solid fa-file-audio text-2xl text-slate-500 group-hover:text-cyan-400 transition mb-1"></i>
                    <span class="text-xs text-slate-300 font-medium">Ses dosyasını buraya bırakın</span>
                    <span class="text-[10px] text-slate-500">veya gözatmak için tıklayın</span>
                    <input type="file" id="file-input" accept=".wav,.mp3,.ogg,.flac,.m4a,.webm" class="hidden" onchange="handleFileSelect(event)">
                </div>

                <button onclick="document.getElementById('file-input').click()" class="w-full py-2.5 px-4 bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2">
                    <i class="fa-solid fa-folder-open text-cyan-400"></i>
                    <span>Bilgisayardan Dosya Seç</span>
                </button>
            </div>

            <!-- 3. KART: VERİ SETİNDEN HAZIR ÖRNEK SEÇ -->
            <div class="glass-card rounded-2xl p-5 flex flex-col justify-between border-t-2 border-t-purple-500/80 hover:border-slate-600 transition">
                <div>
                    <div class="flex items-center justify-between mb-2">
                        <span class="text-xs font-bold uppercase tracking-wider text-purple-400 font-mono flex items-center">
                            <i class="fa-solid fa-compact-disc mr-1.5"></i> Hazır Veri Seti
                        </span>
                        <span id="card-dataset-badge" class="text-[10px] text-emerald-400 font-mono">... Kayıt</span>
                    </div>
                    <h3 class="text-sm font-bold text-white">Gerçek ve Klon Ses Havuzundan Dene</h3>
                    <p class="text-xs text-slate-400 mt-1">Türkçe/İngilizce gerçek insan sesleri ve ElevenLabs/TTS yapay zeka seslerinden seçin.</p>
                </div>

                <div class="my-4 space-y-2">
                    <select id="sample-select" class="w-full bg-slate-950 border border-slate-700 rounded-xl p-2.5 text-xs text-slate-200 focus:outline-none focus:border-purple-400 font-mono">
                        <option value="">Ses Örneği Seçiniz...</option>
                    </select>
                </div>

                <button onclick="analyzeSelectedSample()" class="w-full py-2.5 px-4 bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 shadow-lg shadow-purple-900/30">
                    <i class="fa-solid fa-bolt"></i>
                    <span>Seçili Örneği Analiz Et</span>
                </button>
            </div>
        </div>

        <!-- BÖLÜM 2: CANLI ANALİZ SONUÇLARI VE TESPİT GÖSTERGESİ -->
        <div id="results-panel" class="space-y-6">
            <div class="glass-card-glow rounded-3xl p-6 relative overflow-hidden">
                <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">

                    <!-- SOL: NEON TAHMİN ROZETİ VE GAUGE -->
                    <div class="lg:col-span-5 flex flex-col items-center justify-center p-6 rounded-2xl bg-slate-950/70 border border-slate-800 text-center relative">
                        <div class="text-[11px] font-mono uppercase tracking-widest text-slate-400 mb-2">Yapay Zeka Karar Çıktısı</div>

                        <div class="relative w-36 h-36 flex items-center justify-center my-2">
                            <svg class="w-full h-full transform -rotate-90" viewBox="0 0 100 100">
                                <circle cx="50" cy="50" r="42" stroke="currentColor" stroke-width="8" class="text-slate-800" fill="transparent"></circle>
                                <circle id="gauge-circle" cx="50" cy="50" r="42" stroke="currentColor" stroke-width="8" stroke-dasharray="264" stroke-dashoffset="264" stroke-linecap="round" class="text-cyan-400 transition-all duration-1000 ease-out" fill="transparent"></circle>
                            </svg>
                            <div class="absolute flex flex-col items-center">
                                <span id="gauge-percent" class="text-3xl font-extrabold text-white tracking-tight">%--</span>
                                <span class="text-[10px] font-mono text-slate-400">GÜVEN</span>
                            </div>
                        </div>

                        <div id="decision-title" class="text-lg font-black mt-2 text-cyan-400">Ses Yükleyin veya Kaydedin</div>
                        <div id="decision-desc" class="text-xs text-slate-400 mt-1 max-w-xs">
                            Ses dosyasından çıkarılan MFCC ve spektral öznitelikler değerlendirilmeyi bekliyor.
                        </div>

                        <!-- Detaylı Olasılık Çubukları (Gerçek vs Yapay) -->
                        <div id="prob-breakdown" class="mt-4 w-full space-y-2 text-[11px] font-mono hidden">
                            <div>
                                <div class="flex justify-between text-emerald-400 mb-0.5">
                                    <span>Gerçek İnsan Sesi</span>
                                    <span id="prob-real-val">%0.0</span>
                                </div>
                                <div class="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                                    <div id="prob-real-bar" class="h-full bg-emerald-400 transition-all duration-700" style="width: 0%"></div>
                                </div>
                            </div>
                            <div>
                                <div class="flex justify-between text-rose-400 mb-0.5">
                                    <span>Yapay Zeka (Deepfake/TTS)</span>
                                    <span id="prob-fake-val">%0.0</span>
                                </div>
                                <div class="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                                    <div id="prob-fake-bar" class="h-full bg-rose-500 transition-all duration-700" style="width: 0%"></div>
                                </div>
                            </div>
                        </div>

                        <!-- Bu Sesi Veri Setine Ekle -->
                        <div id="add-to-dataset-group" class="mt-4 pt-3 border-t border-slate-800/80 w-full flex items-center justify-center space-x-2 hidden">
                            <span class="text-[10px] text-slate-400">Havuza ekle:</span>
                            <button onclick="saveCurrentToDataset('real')" class="px-2.5 py-1 bg-emerald-950 hover:bg-emerald-900 border border-emerald-700 text-emerald-300 rounded text-[11px] font-semibold transition">
                                + Gerçek Ses
                            </button>
                            <button onclick="saveCurrentToDataset('fake')" class="px-2.5 py-1 bg-rose-950 hover:bg-rose-900 border border-rose-700 text-rose-300 rounded text-[11px] font-semibold transition">
                                + Yapay Ses
                            </button>
                        </div>
                    </div>

                    <!-- SAĞ: CANLI WAVESURFER SES OYNATICI VE KONTROLLER -->
                    <div class="lg:col-span-7 flex flex-col justify-between space-y-4">
                        <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
                            <div class="flex items-center space-x-2.5">
                                <span id="active-file-badge" class="px-2.5 py-1 rounded-md text-[11px] font-mono font-bold bg-slate-800 text-slate-300 border border-slate-700">
                                    Hazır
                                </span>
                                <span id="active-file-name" class="text-xs font-mono text-slate-200 truncate max-w-[260px]">
                                    Henüz ses yüklenmedi
                                </span>
                            </div>
                            <div class="text-xs font-mono text-slate-400 flex items-center space-x-3">
                                <span>Süre: <strong id="active-duration" class="text-white">0.00 sn</strong></span>
                                <span>Örnekleme: <strong class="text-cyan-400">22.05 kHz</strong></span>
                            </div>
                        </div>

                        <div class="bg-slate-950/90 rounded-2xl p-4 border border-slate-800">
                            <div id="waveform-loading" class="text-center py-6 text-xs text-slate-500 font-mono">
                                <i class="fa-solid fa-wave-square text-2xl mb-2 text-slate-700 block"></i>
                                Ses sinyali yüklendiğinde interaktif dalga formu burada belirecektir.
                            </div>
                            <div id="waveform" class="w-full"></div>

                            <div class="flex items-center justify-between mt-3 pt-3 border-t border-slate-800/80 text-xs">
                                <div class="flex items-center space-x-2">
                                    <button id="btn-play-pause" onclick="togglePlayPause()" disabled class="w-9 h-9 rounded-full bg-cyan-500 hover:bg-cyan-400 disabled:opacity-30 disabled:pointer-events-none text-slate-950 flex items-center justify-center font-bold transition shadow-md shadow-cyan-500/20">
                                        <i class="fa-solid fa-play ml-0.5"></i>
                                    </button>
                                    <button onclick="stopAudio()" class="w-9 h-9 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 flex items-center justify-center transition">
                                        <i class="fa-solid fa-stop"></i>
                                    </button>
                                </div>
                                <div class="text-xs font-mono text-slate-400">
                                    <span id="current-time">00:00</span> / <span id="total-time">00:00</span>
                                </div>
                            </div>
                        </div>

                        <div class="grid grid-cols-3 gap-3 text-xs font-mono">
                            <div class="p-2.5 rounded-xl bg-slate-950 border border-slate-800">
                                <div class="text-[10px] text-slate-500">SPEKTRAL MERKEZ</div>
                                <div id="stat-centroid" class="text-sm font-bold text-cyan-400 mt-0.5">- Hz</div>
                            </div>
                            <div class="p-2.5 rounded-xl bg-slate-950 border border-slate-800">
                                <div class="text-[10px] text-slate-500">BANT GENİŞLİĞİ</div>
                                <div id="stat-bandwidth" class="text-sm font-bold text-purple-400 mt-0.5">- Hz</div>
                            </div>
                            <div class="p-2.5 rounded-xl bg-slate-950 border border-slate-800">
                                <div class="text-[10px] text-slate-500">SIFIR GEÇİŞ (ZCR)</div>
                                <div id="stat-zcr" class="text-sm font-bold text-amber-400 mt-0.5">-</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- BÖLÜM 3: ŞEKİLLİ ŞUKULLU ÖZNİTELİK GRAFİKLERİ -->
            <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <div class="lg:col-span-7 glass-card rounded-2xl p-5 flex flex-col justify-between">
                    <div class="flex items-center justify-between mb-3 border-b border-slate-800 pb-3">
                        <div class="flex items-center space-x-2">
                            <span class="w-2.5 h-2.5 rounded-full bg-cyan-400"></span>
                            <h3 class="text-xs sm:text-sm font-bold text-white uppercase tracking-wider font-mono">
                                20 MFCC Katsayısı Enerji Spektrumu
                            </h3>
                        </div>
                        <span class="text-[10px] font-mono text-cyan-400 bg-cyan-950/60 px-2 py-0.5 rounded border border-cyan-800/80">
                            Mel Frekans Ölçeği
                        </span>
                    </div>
                    <p class="text-xs text-slate-400 mb-3 leading-relaxed">
                        İnsan gırtlağının doğal tınısı ile ses klonlama algoritmalarının harmonik farkları bu 20 katsayıda kodlanır.
                    </p>
                    <div class="h-64 w-full">
                        <canvas id="mfcc-bar-chart"></canvas>
                    </div>
                </div>

                <div class="lg:col-span-5 glass-card rounded-2xl p-5 flex flex-col justify-between">
                    <div class="flex items-center justify-between mb-3 border-b border-slate-800 pb-3">
                        <div class="flex items-center space-x-2">
                            <span class="w-2.5 h-2.5 rounded-full bg-purple-400"></span>
                            <h3 class="text-xs sm:text-sm font-bold text-white uppercase tracking-wider font-mono">
                                Akustik Biyometri Radarı
                            </h3>
                        </div>
                        <span class="text-[10px] font-mono text-purple-400 bg-purple-950/60 px-2 py-0.5 rounded border border-purple-800/80">
                            Parmak İzi
                        </span>
                    </div>
                    <div class="h-64 w-full flex items-center justify-center">
                        <canvas id="acoustic-radar-chart"></canvas>
                    </div>
                </div>
            </div>

            <!-- BÖLÜM 4: MFCC TERMAL SPEKTROGRAM HARİTASI -->
            <div class="glass-card rounded-2xl p-5">
                <div class="flex items-center justify-between mb-3 border-b border-slate-800 pb-3">
                    <div class="flex items-center space-x-2">
                        <span class="w-2.5 h-2.5 rounded-full bg-amber-400"></span>
                        <h3 class="text-xs sm:text-sm font-bold text-white uppercase tracking-wider font-mono">
                            Zaman x Mel Frekans Spektrogramı (Termal Isı Haritası)
                        </h3>
                    </div>
                    <span class="text-[10px] font-mono text-slate-500">Librosa FFT Engine</span>
                </div>
                <div id="spectrogram-container" class="h-52 bg-slate-950 rounded-xl border border-slate-800 flex items-center justify-center overflow-hidden">
                    <span class="text-xs text-slate-600 font-mono">Ses analiz edildiğinde spektrogram burada render edilecektir.</span>
                </div>
            </div>
        </div>
    </main>

    <!-- VERİ SETİ & MODEL YÖNETİM MODALI -->
    <div id="dataset-modal" class="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4 hidden">
        <div class="glass-card-glow rounded-3xl max-w-3xl w-full p-6 space-y-4 max-h-[90vh] overflow-y-auto">
            <div class="flex items-center justify-between border-b border-slate-800 pb-4">
                <div class="flex items-center space-x-2.5">
                    <i class="fa-solid fa-database text-cyan-400 text-lg"></i>
                    <h2 class="text-base font-bold text-white">Veri Seti Havuzu, Karantina ve Model Eğitimi</h2>
                </div>
                <button onclick="toggleDatasetModal()" class="w-8 h-8 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 flex items-center justify-center">
                    <i class="fa-solid fa-xmark"></i>
                </button>
            </div>

            <div class="flex flex-wrap gap-2">
                <button id="btn-retrain" onclick="retrainModel()" class="px-3.5 py-2 bg-cyan-600 hover:bg-cyan-500 text-white rounded-xl text-xs font-bold transition flex items-center space-x-1.5 shadow">
                    <i class="fa-solid fa-brain"></i>
                    <span>Modeli Tüm Veri Setiyle Yeniden Eğit</span>
                </button>
                <button onclick="runCleaningMotor()" class="px-3.5 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-xl text-xs font-bold transition flex items-center space-x-1.5 shadow">
                    <i class="fa-solid fa-broom"></i>
                    <span>Doğrula & Bozuk/Sessizleri Ayıkla</span>
                </button>
                <button onclick="injectDemoBozuk()" class="px-3 py-2 bg-rose-900/40 hover:bg-rose-900/70 border border-rose-700 text-rose-300 rounded-xl text-xs font-bold transition flex items-center space-x-1.5">
                    <i class="fa-solid fa-bug"></i>
                    <span>Test Bozuk Dosya Ekle</span>
                </button>
            </div>

            <div id="modal-retrain-status" class="hidden p-3 rounded-xl bg-slate-950 border border-cyan-800 text-xs text-cyan-300 font-mono"></div>

            <div class="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
                <div class="bg-slate-950 p-4 rounded-xl border border-slate-800">
                    <h4 class="font-bold text-emerald-400 mb-2 flex items-center justify-between">
                        <span>Gerçek Sesler (Real Voices)</span>
                        <span id="modal-real-count" class="text-slate-400">-</span>
                    </h4>
                    <div id="modal-real-list" class="space-y-1 max-h-48 overflow-y-auto text-[11px] text-slate-400"></div>
                </div>

                <div class="bg-slate-950 p-4 rounded-xl border border-slate-800">
                    <h4 class="font-bold text-purple-400 mb-2 flex items-center justify-between">
                        <span>Yapay Klon Sesler (Fake Voices)</span>
                        <span id="modal-fake-count" class="text-slate-400">-</span>
                    </h4>
                    <div id="modal-fake-list" class="space-y-1 max-h-48 overflow-y-auto text-[11px] text-slate-400"></div>
                </div>
            </div>

            <div class="bg-slate-950 p-4 rounded-xl border border-rose-900/40 text-xs font-mono">
                <h4 class="font-bold text-rose-400 mb-2">Karantinadaki Bozuk/Sessiz Dosyalar:</h4>
                <div id="modal-quarantine-list" class="text-[11px] text-slate-400">Temiz (Bozuk dosya yok)</div>
            </div>
        </div>
    </div>

    <!-- JAVASCRIPT MOTORU -->
    <script>
        let waveSurfer = null;
        let mfccBarChart = null;
        let acousticRadarChart = null;
        let currentAnalyzedFilename = null;

        // Mikrofon Kayıt Değişkenleri (MediaRecorder + Web Audio Analizör + Yedek PCM)
        let mediaStream = null;
        let mediaRecorder = null;
        let recordedChunks = [];
        let audioContext = null;
        let micSource = null;
        let silentGain = null;
        let fallbackProcessor = null;
        let fallbackPcmChunks = [];
        let isRecording = false;
        let recordTimerInterval = null;
        let recordSeconds = 0;
        let animationFrameId = null;
        let maxMicPeakSeen = 0;

        window.addEventListener('DOMContentLoaded', () => {
            if ('serviceWorker' in navigator) {
                navigator.serviceWorker.register('/sw.js').catch(() => {});
            }
            initWaveSurfer();
            initCharts();
            loadSystemStatus();
            loadDatasetOptions();
            refreshMicDevices();
        });

        async function loadSystemStatus() {
            try {
                const res = await fetch('/api/system/status');
                const data = await res.json();
                document.getElementById('hdr-model-trees').innerText = `RF-${data.n_estimators || 300}`;
                document.getElementById('hdr-feature-dim').innerText = `${data.feature_dim || 146} Dim`;
                if (data.meta && data.meta.accuracy_percent) {
                    document.getElementById('hdr-accuracy').innerText = `%${data.meta.accuracy_percent}`;
                }
            } catch (e) {}
        }

        async function refreshMicDevices() {
            if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
            try {
                const devices = await navigator.mediaDevices.enumerateDevices();
                const inputs = devices.filter(d => d.kind === 'audioinput');
                const sel = document.getElementById('mic-device-select');
                const prevVal = sel.value;
                sel.innerHTML = '<option value="">Varsayılan Sistem Mikrofonu</option>';
                inputs.forEach((dev, idx) => {
                    const opt = document.createElement('option');
                    opt.value = dev.deviceId;
                    opt.innerText = dev.label || `Mikrofon #${idx + 1}`;
                    sel.appendChild(opt);
                });
                if (prevVal) sel.value = prevVal;
            } catch (e) {
                console.warn('Mikrofon listelenemedi:', e);
            }
        }

        function initWaveSurfer() {
            waveSurfer = WaveSurfer.create({
                container: '#waveform',
                waveColor: '#1e293b',
                progressColor: '#38bdf8',
                cursorColor: '#f43f5e',
                barWidth: 2,
                barGap: 2,
                barRadius: 2,
                height: 70,
                responsive: true
            });

            waveSurfer.on('ready', () => {
                document.getElementById('waveform-loading').classList.add('hidden');
                document.getElementById('btn-play-pause').disabled = false;
                document.getElementById('total-time').innerText = formatTime(waveSurfer.getDuration());
            });

            waveSurfer.on('audioprocess', () => {
                document.getElementById('current-time').innerText = formatTime(waveSurfer.getCurrentTime());
            });

            waveSurfer.on('finish', () => {
                document.getElementById('btn-play-pause').innerHTML = '<i class="fa-solid fa-play ml-0.5"></i>';
            });
        }

        function togglePlayPause() {
            if (!waveSurfer) return;
            waveSurfer.playPause();
            const isPlaying = waveSurfer.isPlaying();
            document.getElementById('btn-play-pause').innerHTML = isPlaying
                ? '<i class="fa-solid fa-pause"></i>'
                : '<i class="fa-solid fa-play ml-0.5"></i>';
        }

        function stopAudio() {
            if (!waveSurfer) return;
            waveSurfer.stop();
            document.getElementById('btn-play-pause').innerHTML = '<i class="fa-solid fa-play ml-0.5"></i>';
        }

        function formatTime(seconds) {
            const m = Math.floor(seconds / 60);
            const s = Math.floor(seconds % 60);
            return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
        }

        function initCharts() {
            const ctxBar = document.getElementById('mfcc-bar-chart').getContext('2d');
            mfccBarChart = new Chart(ctxBar, {
                type: 'bar',
                data: {
                    labels: Array.from({length: 20}, (_, i) => `MFCC-${i+1}`),
                    datasets: [{
                        label: 'Katsayı Enerjisi (dB)',
                        data: Array(20).fill(0),
                        backgroundColor: ctx => (ctx.raw || 0) >= 0 ? 'rgba(34, 211, 238, 0.72)' : 'rgba(236, 72, 153, 0.72)',
                        borderColor: ctx => (ctx.raw || 0) >= 0 ? '#22d3ee' : '#ec4899',
                        borderWidth: 1.5,
                        borderRadius: 4
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: { duration: 700 },
                    scales: {
                        y: {
                            grid: { color: 'rgba(51, 65, 85, 0.3)' },
                            ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 10 } }
                        },
                        x: {
                            grid: { display: false },
                            ticks: { color: '#94a3b8', font: { family: 'JetBrains Mono', size: 9 } }
                        }
                    },
                    plugins: { legend: { display: false } }
                }
            });

            const ctxRadar = document.getElementById('acoustic-radar-chart').getContext('2d');
            acousticRadarChart = new Chart(ctxRadar, {
                type: 'radar',
                data: {
                    labels: ['Spektral Merkez', 'Bant Genişliği', 'Rolloff', 'Sıfır Geçiş (ZCR)', 'RMS Enerji', 'Mel Tını (MFCC-1)'],
                    datasets: [{
                        label: 'Akustik Parmak İzi',
                        data: [0, 0, 0, 0, 0, 0],
                        backgroundColor: 'rgba(168, 85, 247, 0.25)',
                        borderColor: '#a855f7',
                        borderWidth: 2,
                        pointBackgroundColor: '#38bdf8',
                        pointBorderColor: '#ffffff',
                        pointHoverRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: { duration: 700 },
                    scales: {
                        r: {
                            angleLines: { color: 'rgba(51, 65, 85, 0.4)' },
                            grid: { color: 'rgba(51, 65, 85, 0.4)' },
                            pointLabels: { color: '#cbd5e1', font: { family: 'Plus Jakarta Sans', size: 10, weight: 'bold' } },
                            ticks: { display: false, max: 100, min: 0 }
                        }
                    },
                    plugins: { legend: { display: false } }
                }
            });
        }

        async function loadDatasetOptions() {
            try {
                const res = await fetch('/api/dataset/list');
                const data = await res.json();
                const total = data.real_count + data.fake_count;

                document.getElementById('total-samples-count').innerText = total;
                document.getElementById('card-dataset-badge').innerText = `${total} Kayıt`;

                const select = document.getElementById('sample-select');
                select.innerHTML = '<option value="">Ses Örneği Seçiniz...</option>';

                const gReal = document.createElement('optgroup');
                gReal.label = `👤 Gerçek İnsan Sesleri (${data.real_count} Toplam)`;
                data.real_samples.forEach(f => {
                    const opt = document.createElement('option');
                    opt.value = `real|${f}`;
                    opt.innerText = `👤 ${f}`;
                    gReal.appendChild(opt);
                });
                select.appendChild(gReal);

                const gFake = document.createElement('optgroup');
                gFake.label = `🤖 Yapay Zeka Sesleri (${data.fake_count} Toplam)`;
                data.fake_samples.forEach(f => {
                    const opt = document.createElement('option');
                    opt.value = `fake|${f}`;
                    opt.innerText = `🤖 ${f}`;
                    gFake.appendChild(opt);
                });
                select.appendChild(gFake);

                document.getElementById('modal-real-count').innerText = `${data.real_count} dosya`;
                document.getElementById('modal-fake-count').innerText = `${data.fake_count} dosya`;
                document.getElementById('modal-real-list').innerHTML = data.real_samples.map(f => `<div>• ${f}</div>`).join('') || 'Yok';
                document.getElementById('modal-fake-list').innerHTML = data.fake_samples.map(f => `<div>• ${f}</div>`).join('') || 'Yok';
                document.getElementById('modal-quarantine-list').innerHTML = data.corrupted_samples.map(f => `<div class="text-rose-400">⚠️ ${f}</div>`).join('') || 'Temiz (Bozuk dosya yok)';
            } catch (err) {
                console.error("Veri seti yüklenemedi:", err);
            }
        }

        async function analyzeSelectedSample() {
            const val = document.getElementById('sample-select').value;
            if (!val) {
                alert("Lütfen açılır listeden bir ses dosyası seçin.");
                return;
            }
            const [category, filename] = val.split('|');
            const fd = new FormData();
            fd.append('category', category);
            fd.append('filename', filename);

            document.getElementById('add-to-dataset-group').classList.add('hidden');
            renderLoadingState();
            try {
                const res = await fetch('/api/analyze/sample', { method: 'POST', body: fd });
                const data = await res.json();
                renderAnalysisResults(data);
            } catch (err) {
                alert("Analiz hatası: " + err);
            }
        }

        function handleFileSelect(evt) {
            const file = evt.target.files[0];
            if (file) uploadAndAnalyzeFile(file);
        }

        const dropZone = document.getElementById('drop-zone');
        dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('border-cyan-400'); });
        dropZone.addEventListener('dragleave', () => dropZone.classList.remove('border-cyan-400'));
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('border-cyan-400');
            if (e.dataTransfer.files.length > 0) {
                uploadAndAnalyzeFile(e.dataTransfer.files[0]);
            }
        });

        async function uploadAndAnalyzeFile(file) {
            renderLoadingState();
            const fd = new FormData();
            fd.append('file', file);

            try {
                const res = await fetch('/api/analyze/upload', { method: 'POST', body: fd });
                if (!res.ok) {
                    const errData = await res.json().catch(() => ({}));
                    throw new Error(errData.detail || `HTTP ${res.status}`);
                }
                const data = await res.json();
                renderAnalysisResults(data);
                if (!data.is_silent) {
                    document.getElementById('add-to-dataset-group').classList.remove('hidden');
                }
            } catch (err) {
                alert("Yükleme/Analiz hatası: " + err.message);
            }
        }

        // ============================================================
        // GELİŞMİŞ CANLI MİKROFON KAYDI (MediaRecorder + WAV Decoder)
        // ============================================================
        function showMicWarning(msg) {
            const box = document.getElementById('mic-warning');
            if (!msg) {
                box.classList.add('hidden');
                box.innerText = '';
            } else {
                box.classList.remove('hidden');
                box.innerHTML = `<i class="fa-solid fa-triangle-exclamation mr-1"></i> ${msg}`;
            }
        }

        function toggleRecording() {
            if (!isRecording) {
                startRecording();
            } else {
                stopRecording();
            }
        }

        async function startRecording() {
            showMicWarning(null);
            const selectedDeviceId = document.getElementById('mic-device-select').value;

            // NOT: noiseSuppression=false ve echoCancellation=false tutularak insan sesinin
            // tarayıcı tarafından robotlaştırılması engellenir!
            const audioConstraints = {
                echoCancellation: false,
                noiseSuppression: false,
                autoGainControl: true
            };
            if (selectedDeviceId) {
                audioConstraints.deviceId = { exact: selectedDeviceId };
            }

            try {
                mediaStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
                // İzin alındıktan sonra mikrofon isimlerini listeye doldur
                refreshMicDevices();
            } catch (err) {
                showMicWarning("Mikrofon açılamadı: " + err.message + ". Tarayıcı adres çubuğundan mikrofon izni verin.");
                return;
            }

            // 1. Web Audio API (Canlı Osiloskop + Ses Seviyesi + Yedek PCM)
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
            if (audioContext.state === 'suspended') {
                await audioContext.resume();
            }
            micSource = audioContext.createMediaStreamSource(mediaStream);

            const analyser = audioContext.createAnalyser();
            analyser.fftSize = 256;
            analyser.smoothingTimeConstant = 0.75;
            micSource.connect(analyser);

            // Sessiz GainNode (hoparlöre yankı vermeden ses grafiğini canlı tutar)
            silentGain = audioContext.createGain();
            silentGain.gain.value = 0;

            fallbackPcmChunks = [];
            try {
                fallbackProcessor = audioContext.createScriptProcessor(4096, 1, 1);
                fallbackProcessor.onaudioprocess = (e) => {
                    if (!isRecording) return;
                    const ch = e.inputBuffer.getChannelData(0);
                    fallbackPcmChunks.push(new Float32Array(ch));
                };
                micSource.connect(fallbackProcessor);
                fallbackProcessor.connect(silentGain);
                silentGain.connect(audioContext.destination);
            } catch (e) {
                console.warn("Fallback processor atlandı:", e);
            }

            // 2. Standart MediaRecorder (Tüm modern tarayıcılarda kesin çalışır)
            recordedChunks = [];
            let mimeType = '';
            const candidates = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];
            for (const c of candidates) {
                if (window.MediaRecorder && MediaRecorder.isTypeSupported(c)) {
                    mimeType = c;
                    break;
                }
            }
            mediaRecorder = mimeType ? new MediaRecorder(mediaStream, { mimeType }) : new MediaRecorder(mediaStream);
            mediaRecorder.ondataavailable = (ev) => {
                if (ev.data && ev.data.size > 0) recordedChunks.push(ev.data);
            };
            mediaRecorder.start(200);

            // 3. Canlı Görselleştirici & Ses Seviyesi Barı
            const canvas = document.getElementById('mic-canvas');
            canvas.width = canvas.clientWidth || 320;
            canvas.height = canvas.clientHeight || 64;
            const ctx = canvas.getContext('2d');
            document.getElementById('mic-placeholder').classList.add('hidden');

            const freqData = new Uint8Array(analyser.frequencyBinCount);
            const timeData = new Float32Array(analyser.fftSize);
            maxMicPeakSeen = 0;

            function drawLiveMic() {
                animationFrameId = requestAnimationFrame(drawLiveMic);
                analyser.getByteFrequencyData(freqData);
                analyser.getFloatTimeDomainData(timeData);

                // Gerçek zamanlı RMS / Tepe ölçümü
                let peak = 0;
                for (let i = 0; i < timeData.length; i++) {
                    const a = Math.abs(timeData[i]);
                    if (a > peak) peak = a;
                }
                if (peak > maxMicPeakSeen) maxMicPeakSeen = peak;

                const levelPct = Math.min(100, Math.round(peak * 220));
                document.getElementById('mic-level-bar').style.width = `${levelPct}%`;
                document.getElementById('mic-level-text').innerText = levelPct > 3 ? `%${levelPct} Aktif` : 'Sessiz';
                document.getElementById('mic-level-text').className = levelPct > 3 ? 'text-emerald-400 w-16 text-right font-bold' : 'text-slate-500 w-16 text-right';

                // Arka plan
                ctx.fillStyle = '#020617';
                ctx.fillRect(0, 0, canvas.width, canvas.height);

                // Frekans barları
                const barCount = 40;
                const step = Math.max(1, Math.floor(freqData.length / barCount));
                const barW = canvas.width / barCount;
                for (let i = 0; i < barCount; i++) {
                    const val = freqData[i * step] / 255.0;
                    const h = Math.max(2, val * canvas.height * 0.9);
                    const grad = ctx.createLinearGradient(0, canvas.height - h, 0, canvas.height);
                    grad.addColorStop(0, '#ec4899');
                    grad.addColorStop(1, '#22d3ee');
                    ctx.fillStyle = grad;
                    ctx.fillRect(i * barW + 1, canvas.height - h, barW - 2, h);
                }

                // Parlayan Osiloskop Çizgisi
                ctx.beginPath();
                ctx.lineWidth = 1.5;
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.75)';
                const sliceW = canvas.width / timeData.length;
                let x = 0;
                for (let i = 0; i < timeData.length; i++) {
                    const y = (0.5 + timeData[i] * 1.4) * canvas.height;
                    if (i === 0) ctx.moveTo(x, y);
                    else ctx.lineTo(x, y);
                    x += sliceW;
                }
                ctx.stroke();
            }

            isRecording = true;
            drawLiveMic();

            document.getElementById('recording-badge').classList.remove('hidden');
            document.getElementById('record-text').innerText = "Kaydı Bitir & Analiz Et";
            document.getElementById('record-icon').className = "fa-solid fa-stop";
            document.getElementById('btn-record-toggle').className = "flex-1 py-2.5 px-4 bg-rose-600 hover:bg-rose-500 text-white rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 animate-pulse";

            recordSeconds = 0;
            document.getElementById('record-timer').innerText = "00:00";
            recordTimerInterval = setInterval(() => {
                recordSeconds++;
                const m = Math.floor(recordSeconds / 60);
                const s = recordSeconds % 60;
                document.getElementById('record-timer').innerText = `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
            }, 1000);
        }

        async function stopRecording() {
            if (!isRecording) return;
            isRecording = false;
            clearInterval(recordTimerInterval);
            if (animationFrameId) cancelAnimationFrame(animationFrameId);

            document.getElementById('recording-badge').classList.add('hidden');
            document.getElementById('record-text').innerText = "Kayıt Başlat";
            document.getElementById('record-icon').className = "fa-solid fa-microphone";
            document.getElementById('btn-record-toggle').className = "flex-1 py-2.5 px-4 bg-gradient-to-r from-rose-600 to-pink-600 hover:from-rose-500 hover:to-pink-500 text-white rounded-xl text-xs font-bold transition flex items-center justify-center space-x-2 shadow-lg shadow-rose-900/30";
            document.getElementById('mic-level-bar').style.width = '0%';
            document.getElementById('mic-level-text').innerText = 'İşleniyor...';

            const sampleRate = audioContext ? audioContext.sampleRate : 44100;

            // MediaRecorder'ın son chunk'ı vermesini bekle
            const mediaBlob = await new Promise((resolve) => {
                if (!mediaRecorder || mediaRecorder.state === 'inactive') {
                    resolve(new Blob(recordedChunks, { type: 'audio/webm' }));
                    return;
                }
                mediaRecorder.onstop = () => {
                    resolve(new Blob(recordedChunks, { type: mediaRecorder.mimeType || 'audio/webm' }));
                };
                mediaRecorder.stop();
            });

            // Akış ve düğümleri kapat
            if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
            try { if (fallbackProcessor) fallbackProcessor.disconnect(); } catch (e) {}
            try { if (silentGain) silentGain.disconnect(); } catch (e) {}
            try { if (audioContext) await audioContext.close(); } catch (e) {}

            // Önce MediaRecorder Blob'unu Web Audio decodeAudioData ile gerçek PCM'e çöz -> WAV'a çevir
            let finalSamples = null;
            let finalSr = sampleRate;

            if (mediaBlob && mediaBlob.size > 200) {
                try {
                    const decodeCtx = new (window.AudioContext || window.webkitAudioContext)();
                    const arrayBuf = await mediaBlob.arrayBuffer();
                    const decoded = await decodeCtx.decodeAudioData(arrayBuf);
                    finalSr = decoded.sampleRate;
                    // Çok kanallıysa mono'ya indir
                    if (decoded.numberOfChannels > 1) {
                        const c0 = decoded.getChannelData(0);
                        const c1 = decoded.getChannelData(1);
                        finalSamples = new Float32Array(c0.length);
                        for (let i = 0; i < c0.length; i++) finalSamples[i] = (c0[i] + c1[i]) * 0.5;
                    } else {
                        finalSamples = new Float32Array(decoded.getChannelData(0));
                    }
                    await decodeCtx.close();
                } catch (decErr) {
                    console.warn("MediaRecorder decode hatası, yedek PCM kullanılacak:", decErr);
                }
            }

            // Yedek PCM kontrolü (decode başarısızsa veya boşsa)
            if (!finalSamples || computePeak(finalSamples) < 0.001) {
                const mergedFallback = mergeBuffers(fallbackPcmChunks);
                if (mergedFallback.length > 0 && computePeak(mergedFallback) > (finalSamples ? computePeak(finalSamples) : 0)) {
                    finalSamples = mergedFallback;
                    finalSr = sampleRate;
                }
            }

            const peak = finalSamples ? computePeak(finalSamples) : 0;
            document.getElementById('mic-level-text').innerText = 'Hazır';

            if (!finalSamples || finalSamples.length < finalSr * 0.3 || peak < 0.002) {
                showMicWarning(
                    "Mikrofondan ses alınamadı (Sessiz kayıt)! Lütfen yukarıdaki listeden başka bir mikrofon seçin veya Windows Ses Ayarları > Mikrofon Gizliliği / Ses Düzeyini kontrol edin."
                );
                return;
            }

            const wavBlob = encodeWAVFromFloat32(finalSamples, finalSr);
            const file = new File([wavBlob], `mic_record_${Date.now()}.wav`, { type: 'audio/wav' });
            uploadAndAnalyzeFile(file);
        }

        function computePeak(arr) {
            let p = 0;
            for (let i = 0; i < arr.length; i++) {
                const a = Math.abs(arr[i]);
                if (a > p) p = a;
            }
            return p;
        }

        function mergeBuffers(buffers) {
            let total = 0;
            buffers.forEach(b => total += b.length);
            const merged = new Float32Array(total);
            let off = 0;
            buffers.forEach(b => { merged.set(b, off); off += b.length; });
            return merged;
        }

        function encodeWAVFromFloat32(samples, sampleRate) {
            const buffer = new ArrayBuffer(44 + samples.length * 2);
            const view = new DataView(buffer);
            const writeStr = (off, str) => { for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i)); };

            writeStr(0, 'RIFF');
            view.setUint32(4, 36 + samples.length * 2, true);
            writeStr(8, 'WAVE');
            writeStr(12, 'fmt ');
            view.setUint32(16, 16, true);
            view.setUint16(20, 1, true);
            view.setUint16(22, 1, true);
            view.setUint32(24, sampleRate, true);
            view.setUint32(28, sampleRate * 2, true);
            view.setUint16(32, 2, true);
            view.setUint16(34, 16, true);
            writeStr(36, 'data');
            view.setUint32(40, samples.length * 2, true);

            let idx = 44;
            for (let i = 0; i < samples.length; i++) {
                const s = Math.max(-1, Math.min(1, samples[i]));
                view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
                idx += 2;
            }
            return new Blob([view], { type: 'audio/wav' });
        }

        // ============================================================
        // SONUÇLARI GÖRSELLEŞTİRME
        // ============================================================
        function renderLoadingState() {
            document.getElementById('decision-title').innerHTML = '<i class="fa-solid fa-spinner fa-spin mr-2"></i> Analiz Ediliyor...';
            document.getElementById('decision-desc').innerText = "MFCC & spektral öznitelikler çıkarılıyor ve Random Forest değerlendiriyor...";
            document.getElementById('gauge-percent').innerText = "%...";
            document.getElementById('waveform-loading').classList.remove('hidden');
        }

        function renderAnalysisResults(data) {
            currentAnalyzedFilename = data.filename;

            document.getElementById('active-file-name').innerText = data.original_name || data.filename;
            document.getElementById('active-duration').innerText = data.duration_seconds + " sn";
            document.getElementById('active-file-badge').innerText = data.category === 'real' ? 'GERÇEK SES' : (data.category === 'fake' ? 'YAPAY SES' : 'YÜKLENEN / MİKROFON');
            document.getElementById('active-file-badge').className = data.category === 'fake'
                ? 'px-2.5 py-1 rounded-md text-[11px] font-mono font-bold bg-rose-950 text-rose-400 border border-rose-800'
                : 'px-2.5 py-1 rounded-md text-[11px] font-mono font-bold bg-emerald-950 text-emerald-400 border border-emerald-800';

            if (waveSurfer && data.audio_url) {
                waveSurfer.load(data.audio_url);
            }

            const pred = data.prediction || {};
            const gaugeCircle = document.getElementById('gauge-circle');
            const circumference = 264;

            if (data.is_silent || pred.is_silent) {
                gaugeCircle.style.strokeDashoffset = circumference;
                gaugeCircle.classList.remove('text-emerald-400', 'text-rose-500', 'text-cyan-400');
                gaugeCircle.classList.add('text-amber-400');
                document.getElementById('gauge-percent').innerText = "SESSİZ";
                document.getElementById('decision-title').className = "text-lg font-black mt-2 text-amber-400";
                document.getElementById('decision-title').innerText = "🔇 SES ALGILANAMADI";
                document.getElementById('decision-desc').innerText = pred.error || "Kayıtta konuşma sinyali bulunamadı. Lütfen mikrofonu kontrol edin.";
                document.getElementById('prob-breakdown').classList.add('hidden');
                document.getElementById('add-to-dataset-group').classList.add('hidden');
                return;
            }

            const isFake = pred.predicted_class === 1;
            const conf = pred.confidence_percentage || 50;
            const realPct = ((pred.real_probability || 0) * 100);
            const fakePct = ((pred.fake_probability || 0) * 100);

            gaugeCircle.style.strokeDashoffset = circumference - (conf / 100) * circumference;

            if (isFake) {
                gaugeCircle.classList.remove('text-emerald-400', 'text-cyan-400', 'text-amber-400');
                gaugeCircle.classList.add('text-rose-500');
                document.getElementById('decision-title').className = "text-lg font-black mt-2 text-rose-400 animate-pulse";
                document.getElementById('decision-title').innerText = "⚠️ YAPAY ZEKA (DEEPFAKE) SES";
                document.getElementById('decision-desc').innerText = `Model bu kaydı %${conf.toFixed(1)} istatistiksel güvenle sentetik/klon ses olarak tespit etti.`;
            } else {
                gaugeCircle.classList.remove('text-rose-500', 'text-cyan-400', 'text-amber-400');
                gaugeCircle.classList.add('text-emerald-400');
                document.getElementById('decision-title').className = "text-lg font-black mt-2 text-emerald-400";
                document.getElementById('decision-title').innerText = "✅ GERÇEK İNSAN SESİ";
                document.getElementById('decision-desc').innerText = `Model bu kaydı %${conf.toFixed(1)} güven oranıyla doğal insan konuşması olarak belirledi.`;
            }
            document.getElementById('gauge-percent').innerText = `%${conf.toFixed(1)}`;

            // Detaylı olasılık çubukları
            document.getElementById('prob-breakdown').classList.remove('hidden');
            document.getElementById('prob-real-val').innerText = `%${realPct.toFixed(1)}`;
            document.getElementById('prob-fake-val').innerText = `%${fakePct.toFixed(1)}`;
            document.getElementById('prob-real-bar').style.width = `${realPct}%`;
            document.getElementById('prob-fake-bar').style.width = `${fakePct}%`;

            // Akustik İstatistikler
            const stats = data.acoustic_stats || {};
            document.getElementById('stat-centroid').innerText = (stats.spectral_centroid || 0) + " Hz";
            document.getElementById('stat-bandwidth').innerText = (stats.spectral_bandwidth || 0) + " Hz";
            document.getElementById('stat-zcr').innerText = stats.zero_crossing_rate || 0;

            if (mfccBarChart && data.mfcc_means) {
                mfccBarChart.data.datasets[0].data = data.mfcc_means;
                mfccBarChart.update();
            }

            if (acousticRadarChart && data.radar_scores) {
                acousticRadarChart.data.datasets[0].data = data.radar_scores;
                acousticRadarChart.data.datasets[0].borderColor = isFake ? '#ef4444' : '#10b981';
                acousticRadarChart.data.datasets[0].backgroundColor = isFake ? 'rgba(239, 68, 68, 0.25)' : 'rgba(16, 185, 129, 0.25)';
                acousticRadarChart.update();
            }

            if (data.spectrogram_b64) {
                document.getElementById('spectrogram-container').innerHTML = `
                    <img src="data:image/png;base64,${data.spectrogram_b64}" class="w-full h-full object-contain" alt="Spectrogram">
                `;
            }
        }

        async function saveCurrentToDataset(targetCat) {
            if (!currentAnalyzedFilename) {
                alert("Henüz kaydedilecek bir ses analiz edilmedi.");
                return;
            }
            const fd = new FormData();
            fd.append('filename', currentAnalyzedFilename);
            fd.append('target_category', targetCat);
            try {
                const res = await fetch('/api/dataset/save-uploaded', { method: 'POST', body: fd });
                const d = await res.json();
                if (!res.ok) throw new Error(d.detail || 'Kaydedilemedi');
                alert(d.message);
                loadDatasetOptions();
            } catch (err) {
                alert("Kaydetme hatası: " + err.message);
            }
        }

        function toggleDatasetModal() {
            document.getElementById('dataset-modal').classList.toggle('hidden');
        }

        async function retrainModel() {
            const btn = document.getElementById('btn-retrain');
            const box = document.getElementById('modal-retrain-status');
            btn.disabled = true;
            btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin mr-1.5"></i> Eğitiliyor...';
            box.classList.remove('hidden');
            box.innerText = "Tüm ses dosyaları işleniyor ve Random Forest (300 ağaç) yeniden eğitiliyor... Lütfen bekleyin.";
            try {
                const res = await fetch('/api/model/retrain', { method: 'POST' });
                const d = await res.json();
                if (!res.ok) throw new Error(d.detail || 'Eğitim başarısız');
                box.innerText = `Eğitim Tamamlandı! Toplam Veri: ${d.meta.total_files} dosya | Test Doğruluğu: %${d.meta.accuracy_percent} | Mikrofon Testi: %${d.meta.mic_accuracy_percent}`;
                loadSystemStatus();
                loadDatasetOptions();
            } catch (err) {
                box.innerText = "Hata: " + err.message;
            } finally {
                btn.disabled = false;
                btn.innerHTML = '<i class="fa-solid fa-brain mr-1.5"></i> Modeli Tüm Veri Setiyle Yeniden Eğit';
            }
        }

        async function runCleaningMotor() {
            try {
                const res = await fetch('/api/dataset/clean', { method: 'POST' });
                const d = await res.json();
                alert(`Temizleme Tamamlandı!\\nGeçerli Gerçek: ${d.report.real_valid}\\nGeçerli Yapay: ${d.report.fake_valid}\\nKarantinaya Alınan: ${d.report.total_corrupted}`);
                loadDatasetOptions();
            } catch (err) {
                alert("Hata: " + err);
            }
        }

        async function injectDemoBozuk() {
            try {
                const res = await fetch('/api/dataset/inject-corrupted', { method: 'POST' });
                const d = await res.json();
                alert(d.message);
                loadDatasetOptions();
            } catch (err) {
                alert("Hata: " + err);
            }
        }
    </script>
</body>
</html>
"""


# ============================================================================
# BAŞLATMA VE AKILLI PORT SEÇİCİ
# ============================================================================

def find_available_port(start_port: int = 8000, max_tries: int = 20) -> int:
    import socket
    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    return start_port


def get_local_lan_ip() -> str:
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main():
    port = find_available_port(8000)
    local_url = f"http://127.0.0.1:{port}"
    lan_ip = get_local_lan_ip()
    mobile_url = f"http://{lan_ip}:{port}"

    print("\n" + "=" * 72)
    print("   VOICEDETECTION // AKUSTIK SES ANALIZ VE TESPIT KONSOLU")
    print("=" * 72)
    print(f"[*] Bilgisayar Adresi : {local_url}")
    print(f"[*] Android / Wi-Fi   : {mobile_url}")
    print("[*] Tarayici otomatik olarak aciliyor...")
    print("[*] Sunucuyu durdurmak icin konsolda Ctrl+C tuslarina basin.\n")

    try:
        import threading
        def open_browser():
            time.sleep(1.2)
            webbrowser.open(local_url)
        threading.Thread(target=open_browser, daemon=True).start()
    except Exception:
        pass

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
