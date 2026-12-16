# VOICEDETECTION — Gerçek ve Yapay Zeka Ses Tespit Platformu

**T.C. Fırat Üniversitesi Mühendislik Fakültesi — Bilgisayar Mühendisliği Bölümü**  
**Bilgisayar Mühendisliği Tasarım Dersi Takım Çalışması Projesi — 70. Grup**

---

## Takım Üyeleri ve Görev Dağılımı

| Üye No | Öğrenci No | Adı Soyadı | Görevi / Rolü |
| :---: | :---: | :--- | :--- |
| **1** | 230260045 | **Hamit Küçük** | Takım Kaptanı & Makine Öğrenmesi Geliştiricisi *(Model mimarisi, WavLM + MFCC öznitelik çıkarımı)* |
| **2** | 230260110 | **Mustafa Polat** | Veri Mühendisi *(Veri setlerinin toplanması, doğrulama, temizleme & I/O boru hattı)* |
| **3** | 230260050 | **Erkan Özbey** | Test Uzmanı *(Eğitim/test bölmesi, canlı mikrofon testleri ve metrik raporlama)* |

---

## Mimari ve Öne Çıkan Özellikler

**VOICEDETECTION**, gerçek konuşma ve doğal hayvan seslerini yapay zekâ (TTS / Deepfake / nöral vocoder) üretimi seslerden ayırmak için **3 Aşamalı Hiyerarşik Hibrit Mimari** kullanır:

- **Hibrit Öznitelik Katmanı (`4.768` boyut):**
  - **WavLM-Base+ (`4.608` boyut):** 94.000 saat gerçek gürültülü ve çoklu mikrofon konuşmasıyla önceden eğitilmiş derin akustik omurga (katman 3, 6 ve 9 ortalama + standart sapma). Mikrofon donanımı, oda akustiği ve ses tonu değişimlerinden bağımsız genelleme sağlar.
  - **MFCC + Adli Spektral Öznitelikler (`160` boyut):** `8 kHz` standart adli konuşma bandında 20 MFCC, Delta, Delta-Delta, Spektral Kontrast, Spectral Flux, Harmonik/Geçici enerji oranı ve CMVN istatistikleri.
- **3 Uzman Sınıflandırıcı (`L2 Regularized Logistic + Random Forest Soft-Voting`):**
  1. `audio_source_model.joblib`: **İnsan Sesi vs. Hayvan / İnsan Dışı Ses** (`%99.76` doğruluk)
  2. `random_forest_voice_model.joblib`: **Gerçek İnsan Sesi vs. Yapay İnsan Sesi** (`%99.33` doğruluk)
  3. `animal_voice_model.joblib`: **Gerçek Ses vs. Yapay Ses** — Hayvan uzman modeli (`%85.48` veri sızıntısız doğruluk)
- **Doğrulanmış Performans (`3.508` ses dosyası — `%80 Eğitim / %20 Test`):**
  - Genel Gerçek / Yapay Doğruluğu: **`%95.28`** (`Precision: 0.953`, `Recall: 0.953`, `F1: 0.953`)
  - İnsan Sesleri Doğruluğu: **`%99.33`**
  - İnsan / Hayvan Ayrım Doğruluğu: **`%99.76`**
  - Canlı dizüstü mikrofon kayıtları doğrulaması: **`89 / 89` (`%100.0`)**
- **Kurumsal Web Stüdyosu (`web_ui.html` + FastAPI `app.py`):**
  - Doğrudan Windows donanım mikrofon tarama & canlı dinleme (`sounddevice` / PortAudio)
  - Adobe Audition tarzı canlı dalga formu + akan Mel-Spektrogram kayıt ekranı
  - FFmpeg evrensel çözücü (`.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`, `.ogg`, `.opus`, `.webm`, `.mp4`, `.wma`)
  - Projeksiyon dostu **Koyu / Aydınlık** tema geçişi
  - **Analiz Geçmişi** (yerinde ses dinleme, tek tıkla HTML analiz raporu indirme, kalıcı dosya silme)
  - **Veri Havuzu Yöneticisi** (4 kategori tarama, arama, dinleme, silme ve canlı yeniden eğitim)

---

## Proje Dizin Yapısı

```text
ai-voice-detection/
├── app.py                        # FastAPI web sunucusu, FFmpeg çözücü ve tüm REST API uç noktaları
├── web_ui.html                   # VOICEDETECTION kurumsal analiz konsolu (WaveSurfer + Chart.js)
├── main.py                       # Uçtan uca doğrulama, WavLM+MFCC çıkarımı ve 3-model eğitim hattı
├── test_voice.py                 # Komut satırı tekli ses test aracı
├── download_real_dataset.py      # Çoklu kaynaklı gerçek & yapay insan sesleri indiricisi
├── download_turkish_diverse.py   # Çoklu konuşmacılı Türkçe (CommonVoice 17 + TBMM) indiricisi
├── download_animal_dataset.py    # ESC-50 gerçek hayvan sesleri indiricisi
├── build_pure_fake_animals.py    # Saf yapay hayvan sesleri sentezleyici
├── src/
│   ├── config.py                 # Klasör yolları, ses parametreleri ve hiperparametreler
│   ├── clean_and_validate.py     # İP-2: Veri doğrulama ve bozuk dosya karantina modülü
│   ├── data_loader.py            # İP-3: 4 klasörlü sızıntısız stratified/grup veri yükleyici
│   ├── feature_extractor.py      # İP-4: 160 boyutlu MFCC + adli spektral öznitelik çıkarıcı
│   ├── wavlm_encoder.py          # WavLM-Base+ derin akustik temsil çıkarıcı (PyTorch/Torchaudio)
│   ├── model.py                  # İP-5..7: 3 aşamalı hiyerarşik sınıflandırıcı (Kaynak + İnsan + Hayvan)
│   └── native_audio.py           # Windows PortAudio mikrofon tarama, direct-monitor ve canlı kayıt
├── models/                       # Önceden eğitilmiş 3 uzman model + ölçekleyiciler + model_meta.json
├── dataset/                      # 4 eğitim klasörü (demo örneklerle hazır; tam set betiklerle indirilebilir)
├── test_samples/                 # Eğitim dışı gerçek & yapay kedi/köpek test örnekleri
└── requirements.txt              # Python bağımlılıkları
```

---

## Kurulum ve Hızlı Başlangıç

```powershell
# 1. Repoyu klonlayın
git clone https://github.com/HamitK58/ai-voice-detection.git
cd ai-voice-detection

# 2. Bağımlılıkları kurun
pip install -r requirements.txt

# 3. Web stüdyosunu doğrudan başlatın (eğitilmiş modeller dahildir!)
python app.py
# Tarayıcıda otomatik açılır: http://127.0.0.1:8000
```

> **Not:** İlk çalıştırmada `WavLM-Base+` ağırlıkları (~360 MB) PyTorch önbelleğine tek seferlik indirilir ve sonraki tüm çalıştırmalarda çevrimdışı olarak saniyeler içinde yüklenir.

### Tam Veri Setini Yeniden İndirip Sıfırdan Eğitmek İçin
```powershell
python download_real_dataset.py
python download_turkish_diverse.py
python download_animal_dataset.py
python build_pure_fake_animals.py
python main.py
```

### Komut Satırından Tek Dosya Analizi
```powershell
python test_voice.py test_samples/test_real_cat_5-169983-A-5.wav
```
