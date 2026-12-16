"""
download_real_dataset.py
Coklu kaynaklardan (HuggingFace / LibriSpeech / KhanAcademy Turkce / Minds14 /
ElevenLabs / Speechify / Lovo / Hume / Turkce TTS) zengin ve dengeli bir
Gercek vs. Yapay Ses veri seti indirir.

Firat Universitesi Bilgisayar Muhendisligi - 70. Grup
"""

import sys
import io
import json
import time
import random
import urllib.request
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import soundfile as sf
import librosa

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
REAL_DIR = CURRENT_DIR / "dataset" / "real_voices"
FAKE_DIR = CURRENT_DIR / "dataset" / "fake_voices"
REAL_DIR.mkdir(parents=True, exist_ok=True)
FAKE_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 22050
HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_and_save_wav(url: str, target_wav: Path) -> bool:
    if target_wav.exists() and target_wav.stat().st_size > 2048:
        return True
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw_bytes = resp.read()
        if len(raw_bytes) < 512:
            return False

        # Try reading directly via soundfile from memory buffer
        try:
            audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
            if sr != TARGET_SR:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
        except Exception:
            tmp = target_wav.with_suffix(".tmp_dl")
            tmp.write_bytes(raw_bytes)
            try:
                audio, _ = librosa.load(str(tmp), sr=TARGET_SR, mono=True)
            finally:
                if tmp.exists():
                    tmp.unlink()

        # Validate duration & non-silence
        if len(audio) < int(TARGET_SR * 0.6):
            return False
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 1e-4:
            return False

        # Keep up to 8 seconds max to keep disk footprint reasonable
        max_len = int(TARGET_SR * 8.0)
        if len(audio) > max_len:
            audio = audio[:max_len]

        sf.write(str(target_wav), audio.astype(np.float32), TARGET_SR)
        return True
    except Exception:
        return False


def download_garystafford_balanced(category: str, target_dir: Path, max_samples: int = 600):
    """
    garystafford/deepfake-audio-detection veri setinden TUM konusmacilar / AI ses modelleri
    arasindan dengeli (round-robin) ornek indirir.
    """
    print(f"[*] garystafford/deepfake-audio-detection ({category}) listesi aliniyor...")
    api_url = f"https://huggingface.co/api/datasets/garystafford/deepfake-audio-detection/tree/main/{category}"
    files_data = fetch_json(api_url)
    flac_paths = [f["path"] for f in files_data if f.get("path", "").endswith(".flac")]

    # Konusmaci / ses modeli bazinda grupla (tek konusmaciya ezberlemeyi engellemek icin)
    groups = defaultdict(list)
    for p in flac_paths:
        fname = p.split("/")[-1]
        prefix = "_".join(fname.split("_")[:2])
        groups[prefix].append(p)

    # Her gruptan sirayla (round-robin) sec
    rng = random.Random(42)
    group_keys = sorted(groups.keys())
    for k in group_keys:
        rng.shuffle(groups[k])

    selected = []
    idx_map = {k: 0 for k in group_keys}
    while len(selected) < max_samples:
        added_any = False
        for k in group_keys:
            if idx_map[k] < len(groups[k]):
                selected.append(groups[k][idx_map[k]])
                idx_map[k] += 1
                added_any = True
                if len(selected) >= max_samples:
                    break
        if not added_any:
            break

    print(f"[*] {len(group_keys)} farkli ses kaynagindan {len(selected)} adet '{category}' indiriliyor...", flush=True)
    tasks = []
    for i, rel_path in enumerate(selected, 1):
        dl_url = f"https://huggingface.co/datasets/garystafford/deepfake-audio-detection/resolve/main/{rel_path}"
        safe_stem = Path(rel_path).stem
        target_wav = target_dir / f"gs_{category}_{safe_stem}.wav"
        tasks.append((dl_url, target_wav))

    return run_parallel_downloads(tasks, f"garystafford-{category}", max_workers=16)


def download_hf_rows_audio(
    dataset: str,
    config: str,
    split: str,
    target_dir: Path,
    file_prefix: str,
    max_samples: int = 150,
    stride: int = 1
):
    """HuggingFace Datasets Server API uzerinden ses orneklerini indirir."""
    print(f"[*] HuggingFace '{dataset}' ({config}/{split}) taranıyor...", flush=True)
    tasks = []
    batch_len = 50
    offset = 0
    collected = 0
    page_step = max(batch_len, batch_len * stride)

    while collected < max_samples:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch_len}"
        )
        try:
            data = fetch_json(url, timeout=20)
        except Exception as e:
            print(f"  [!] Sayfa alinamadi (offset={offset}): {e}", flush=True)
            break

        rows = data.get("rows", [])
        if not rows:
            break

        for r in rows:
            if collected >= max_samples:
                break
            row = r.get("row", {})
            audio_field = row.get("audio")
            src_url = None
            if isinstance(audio_field, list) and audio_field:
                src_url = audio_field[0].get("src")
            elif isinstance(audio_field, dict):
                src_url = audio_field.get("src")
            if not src_url:
                continue

            row_idx = r.get("row_idx", offset + collected)
            target_wav = target_dir / f"{file_prefix}_{row_idx:05d}.wav"
            tasks.append((src_url, target_wav))
            collected += 1

        total_rows = data.get("num_rows_total", 0)
        offset += page_step
        if total_rows and offset >= total_rows:
            break

    print(f"[*] '{dataset}' kaynagindan {len(tasks)} adet ses indiriliyor...", flush=True)
    return run_parallel_downloads(tasks, file_prefix, max_workers=6)


def run_parallel_downloads(tasks, label: str, max_workers: int = 12) -> int:
    ok = 0
    total = len(tasks)
    if total == 0:
        return 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(download_and_save_wav, url, path) for url, path in tasks]
        done = 0
        for fut in as_completed(futures):
            done += 1
            if fut.result():
                ok += 1
            if done % 100 == 0 or done == total:
                elapsed = time.time() - t0
                print(f"  -> [{label}] {done}/{total} islendi ({ok} basarili) - {elapsed:.1f}s", flush=True)
    return ok


def cleanup_legacy_single_speaker_and_silent():
    """
    Onceki 25'lik tek-konusmaci ornekleri veya bos/sessiz custom dosyalari temizler
    (yeni dengeli cok-konusmacili setin yerini almasi icin).
    """
    removed = 0
    for d in [REAL_DIR, FAKE_DIR]:
        for p in d.glob("*.wav"):
            if p.name.startswith("custom_"):
                try:
                    y, _ = sf.read(str(p))
                    if len(y) == 0 or float(np.sqrt(np.mean(y ** 2))) < 1e-4:
                        p.unlink()
                        removed += 1
                        print(f"[*] Sessiz/bozuk dosya silindi: {p.name}", flush=True)
                except Exception:
                    p.unlink()
                    removed += 1
    if removed:
        print(f"[OK] {removed} adet bozuk/sessiz dosya temizlendi.", flush=True)


def main():
    print("=" * 72, flush=True)
    print("   70. GRUP - GENIS KAPSAMLI COKLU KAYNAK SES VERI SETI INDIRICI", flush=True)
    print("   Gercek (Turkce + Ingilizce + Mikrofon) vs. Yapay (TTS / Deepfake)", flush=True)
    print("=" * 72, flush=True)

    cleanup_legacy_single_speaker_and_silent()

    # 1. GERCEK SESLER (~1,350 dosya: 14 YouTube + Turkce + LibriSpeech Other + Minds14 Mic)
    print("\n--- [1/2] GERCEK INSAN SESLERI INDIRILIYOR ---", flush=True)
    r1 = download_garystafford_balanced("real", REAL_DIR, max_samples=933)
    r2 = download_hf_rows_audio(
        "ysdede/khanacademy-turkish", "default", "train",
        REAL_DIR, "tr_real_khan", max_samples=150, stride=4
    )
    r3 = download_hf_rows_audio(
        "openslr/librispeech_asr", "all", "validation.other",
        REAL_DIR, "en_real_libri_other", max_samples=150, stride=2
    )
    r4 = download_hf_rows_audio(
        "PolyAI/minds14", "en-US", "train",
        REAL_DIR, "en_real_mic_minds14", max_samples=150, stride=1
    )

    # 2. YAPAY ZEKA SESLERI (~1,150 dosya: 96 Ingilizce AI ses + Turkce AI TTS)
    print("\n--- [2/2] YAPAY ZEKA (TTS / DEEPFAKE) SESLERI INDIRILIYOR ---", flush=True)
    f1 = download_garystafford_balanced("fake", FAKE_DIR, max_samples=933)
    f2 = download_hf_rows_audio(
        "atasoglu/turkish-emotional-speech-11h", "default", "train",
        FAKE_DIR, "tr_fake_tts", max_samples=200, stride=4
    )

    real_total = len(list(REAL_DIR.glob("*.wav")))
    fake_total = len(list(FAKE_DIR.glob("*.wav")))

    print("\n" + "=" * 72, flush=True)
    print(f"[OK] GERCEK SES TOPLAMI : {real_total} dosya (gs={r1}, tr_khan={r2}, libri={r3}, minds14={r4})", flush=True)
    print(f"[OK] YAPAY SES TOPLAMI  : {fake_total} dosya (gs={f1}, tr_tts={f2})", flush=True)
    print(f"[OK] GENEL TOPLAM       : {real_total + fake_total} ses dosyasi hazir!", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
