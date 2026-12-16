"""
test_voice.py
Manuel Ses Analizi ve Test Aracı
Kullanıcının terminal üzerinden dilediği .wav veya .mp3 ses kaydını kolayca test etmesini sağlar.
Fırat Üniversitesi Bilgisayar Mühendisliği - 70. Grup
"""

import sys
from pathlib import Path

# Proje dizinini ve src dizinini ekle
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(CURRENT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR / "src"))

# Konsol kodlaması ayarı
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from src.config import SUPPORTED_EXTENSIONS
from src.model import VoiceClassifier


def main():
    print("=" * 60)
    print("      70. GRUP - SES KAYDI MANUEL ANALİZ ARACI")
    print("  (Gerçek İnsan Sesi vs. Yapay Zeka Ses Klonlama)")
    print("=" * 60)

    # Modeli yükle
    clf = VoiceClassifier()
    if not clf.load_model():
        print("[!] Eğitilmiş model bulunamadı. Lütfen önce 'python main.py' çalıştırın.")
        return

    # Eğer komut satırından dosya verildiyse doğrudan analiz et
    if len(sys.argv) > 1:
        target_path = sys.argv[1].strip('"').strip("'")
        analyze_file(clf, target_path)
        return

    # İnteraktif döngü
    while True:
        print("\nTest etmek istediğiniz ses dosyasının yolunu yapıştırın")
        print("(İpucu: Dosyayı dosya gezgininden sürükleyip bu ekrana bırakabilirsiniz)")
        user_input = input("\nDosya Yolu (Çıkış için 'q'): ").strip().strip('"').strip("'")

        if not user_input or user_input.lower() == 'q':
            print("\nTest aracı sonlandırıldı. İyi çalışmalar!")
            break

        analyze_file(clf, user_input)


def analyze_file(clf: VoiceClassifier, file_path_str: str):
    file_path = Path(file_path_str)

    if not file_path.exists():
        print(f"\n[!] HATA: Belirtilen dosya bulunamadı: {file_path}")
        return

    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        print(f"\n[!] HATA: Desteklenmeyen dosya uzantısı ({file_path.suffix}). Desteklenenler: {', '.join(SUPPORTED_EXTENSIONS)}")
        return

    print(f"\n[*] '{file_path.name}' analiz ediliyor (MFCC öznitelikleri çıkarılıyor)...")
    try:
        res = clf.predict_audio_file(file_path)

        print("\n" + "-" * 50)
        print("                 ANALİZ ÇIKTISI")
        print("-" * 50)
        print(f"  Dosya Adı       : {res['file_name']}")
        if res.get("is_silent"):
            print(f"  Durum           : {res['formatted_output']}")
            print(f"  Uyarı           : {res.get('error')}")
            print("-" * 50)
            return

        print(f"  Model Sonucu    : {res['formatted_output']}")
        print(f"  Güven Oranı     : %{res['confidence_percentage']:.1f}")
        print(f"  Gerçek İhtimali : %{res['real_probability'] * 100:.1f}")
        print(f"  Yapay İhtimali  : %{res['fake_probability'] * 100:.1f}")
        print("-" * 50)

        if res['predicted_class'] == 1:
            print("  [!] TESPİT: Bu kayıt YAPAY ZEKA (Deepfake / TTS) üretimidir.")
        else:
            print("  [OK] TESPİT: Bu kayıt GERÇEK İNSAN konuşmasıdır.")
        print("-" * 50)

    except Exception as e:
        print(f"\n[!] Analiz sırasında bir hata oluştu: {e}")


if __name__ == "__main__":
    main()
