"""
download_turkish_diverse.py
Türkçe gerçek ses veri setindeki tek-konuşmacı (Khan Academy) önyargısını gidermek için
Mozilla Common Voice 17 Türkçe (ysdede/commonvoice_17_tr_fixed — çoklu erkek/kadın günlük
mikrofon kayıtları) ve TBMM konuşmalarından (alimetin/turkish-parliament-speech — kalın/resmi
Türkçe konuşmacılar) toplam 300 adet çeşitli gerçek Türkçe insan sesi indirir.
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

REAL_VOICES_DIR = ROOT / "dataset" / "real_voices"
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

        if len(audio) < int(TARGET_SR * 1.2):
            return False
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 5e-4:
            return False
        max_len = int(TARGET_SR * 8.0)
        if len(audio) > max_len:
            audio = audio[:max_len]
        sf.write(str(target_wav), audio.astype(np.float32), TARGET_SR)
        return True
    except Exception:
        return False


def collect_hf_urls(dataset: str, prefix: str, offsets: list, per_page: int, max_items: int):
    jobs = []
    for off in offsets:
        if len(jobs) >= max_items:
            break
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config=default&split=train&offset={off}&length={per_page}"
        )
        try:
            data = fetch_json(url, timeout=20)
        except Exception as e:
            print(f"  [!] {dataset} offset={off} atlandı: {e}", flush=True)
            continue
        for r in data.get("rows", []):
            if len(jobs) >= max_items:
                break
            row = r.get("row", {})
            row_idx = r.get("row_idx", off)
            dur = row.get("duration")
            if isinstance(dur, (int, float)) and dur < 1.5:
                continue
            af = row.get("audio")
            src_url = None
            if isinstance(af, list) and af:
                src_url = af[0].get("src")
            elif isinstance(af, dict):
                src_url = af.get("src")
            if src_url:
                jobs.append((src_url, REAL_VOICES_DIR / f"{prefix}_{row_idx:05d}.wav"))
    return jobs


def run_batch(jobs, label):
    ok = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(download_audio_url, u, dst) for u, dst in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            if fut.result():
                ok += 1
            if i % 50 == 0 or i == len(futs):
                print(f"    [{label}] {i}/{len(futs)} işlendi ({ok} başarılı)", flush=True)
    return ok


def main():
    REAL_VOICES_DIR.mkdir(parents=True, exist_ok=True)

    print("[*] 1. Common Voice 17 Türkçe (çoklu günlük mikrofon konuşmacıları) taranıyor...", flush=True)
    cv_offsets = list(range(0, 24000, 950))  # ~26 farklı aralık x 10 = ~200+ farklı konuşmacı
    cv_jobs = collect_hf_urls("ysdede/commonvoice_17_tr_fixed", "tr_real_cv", cv_offsets, per_page=10, max_items=200)
    print(f"    -> {len(cv_jobs)} Common Voice Türkçe bağlantısı alındı, indiriliyor...", flush=True)
    ok_cv = run_batch(cv_jobs, "CommonVoice-TR")

    print("[*] 2. Türkçe Resmi/Derin Ton Konuşmacılar (turkish-parliament-speech) taranıyor...", flush=True)
    parl_offsets = list(range(0, 2400, 180))  # ~14 aralık x 10 = ~100 farklı konuşmacı
    parl_jobs = collect_hf_urls("alimetin/turkish-parliament-speech", "tr_real_parl", parl_offsets, per_page=10, max_items=100)
    print(f"    -> {len(parl_jobs)} Türkçe derin-ton bağlantısı alındı, indiriliyor...", flush=True)
    ok_parl = run_batch(parl_jobs, "Parliament-TR")

    print(f"\n[OK] Çoklu Türkçe gerçek konuşmacı indirmesi tamamlandı!")
    print(f"     -> Common Voice 17 TR : +{ok_cv} dosya")
    print(f"     -> Parliament TR      : +{ok_parl} dosya")
    print(f"     -> Toplam real_voices : {len(list(REAL_VOICES_DIR.glob('*')))} dosya")


if __name__ == "__main__":
    main()
