"""
download_real_dataset.py
Kaggle / açık kaynak uyumlu otantik insan konuşmaları ve
ElevenLabs yapay zeka seslerini indirip dataset klasörlerine .wav formatında kaydeder.
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup (İP-2)
"""

import sys
import json
import urllib.request
from pathlib import Path
import soundfile as sf
import librosa

CURRENT_DIR = Path(__file__).resolve().parent
REAL_DIR = CURRENT_DIR / "dataset" / "real_voices"
FAKE_DIR = CURRENT_DIR / "dataset" / "fake_voices"
REAL_DIR.mkdir(parents=True, exist_ok=True)
FAKE_DIR.mkdir(parents=True, exist_ok=True)


def download_category_samples(category: str, target_dir: Path, max_samples: int = 25):
    print(f"[*] Gerçek '{category}' sesleri taranıyor...")
    api_url = f"https://huggingface.co/api/datasets/garystafford/deepfake-audio-detection/tree/main/{category}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})

    try:
        with urllib.request.urlopen(req) as resp:
            files_data = json.loads(resp.read().decode())
    except Exception as e:
        print(f"[!] API sorgusu başarısız: {e}")
        return

    flac_files = [f for f in files_data if f.get("path", "").endswith(".flac")]
    total_to_download = min(len(flac_files), max_samples)
    print(f"[*] {total_to_download} adet '{category}' ses kaydı indiriliyor ve .wav formatına dönüştürülüyor...")

    success_count = 0
    for idx, f_info in enumerate(flac_files[:total_to_download]):
        rel_path = f_info["path"]
        download_url = f"https://huggingface.co/datasets/garystafford/deepfake-audio-detection/resolve/main/{rel_path}"

        try:
            dl_req = urllib.request.Request(download_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(dl_req) as dl_resp:
                raw_bytes = dl_resp.read()

            temp_file = target_dir / "temp_download.flac"
            with open(temp_file, "wb") as f:
                f.write(raw_bytes)

            audio, sr = librosa.load(str(temp_file), sr=22050, mono=True)
            target_wav = target_dir / f"{category}_voice_{idx+1:03d}.wav"
            sf.write(str(target_wav), audio, 22050)

            if temp_file.exists():
                temp_file.unlink()

            success_count += 1
            if (idx + 1) % 10 == 0 or (idx + 1) == total_to_download:
                print(f"  -> {idx + 1}/{total_to_download} {category} ses dosyası tamamlandı.")

        except Exception as e:
            print(f"  [!] {rel_path} indirilemedi: {e}")

    print(f"[OK] {success_count} adet {category} ses dosyası '{target_dir.name}' klasörüne kaydedildi.\n")


def main():
    num_samples = 25
    if len(sys.argv) > 1:
        try:
            num_samples = int(sys.argv[1])
        except ValueError:
            pass

    print("=" * 65)
    print("   GERÇEK İNSAN VE GERÇEK YAPAY ZEKA (ELEVENLABS) SES İNDİRİCİ")
    print("=" * 65)
    download_category_samples("real", REAL_DIR, max_samples=num_samples)
    download_category_samples("fake", FAKE_DIR, max_samples=num_samples)
    print("[OK] Gerçek veri seti başarıyla hazırlandı.")


if __name__ == "__main__":
    main()
