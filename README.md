# Gerçek ve Yapay Üretilmiş Ses Kayıtlarının Sınıflandırılması

**T.C. Fırat Üniversitesi Mühendislik Fakültesi - Bilgisayar Mühendisliği Bölümü**  
**Bilgisayar Mühendisliği Tasarım Dersi Kapsamında Takım Çalışması Projesi**  
**Ekip: 70. Grup**  
**Aşama: İP-1 & İP-2 (Veri Setinin Hazırlanması ve Doğrulanması)**

---

## 👥 Takım Bilgileri ve Görev Dağılımı

| Üye No | Öğrenci No | Adı Soyadı | Projedeki Görevi |
| :---: | :---: | :---: | :--- |
| **1** | 230260045 | **Hamit Küçük** | Takım Kaptanı & Makine Öğrenmesi Geliştiricisi *(İP-1, İP-4, İP-5)* |
| **2** | 230260110 | **Mustafa Polat** | Veri Mühendisi *(İP-2, İP-3)* |
| **3** | 230260050 | **Erkan Özbey** | Test Uzmanı *(İP-6, İP-7)* |

---

## 📌 Bu Aşamadaki Proje İlerlemesi (İP-2 Raporu)

Projenin planlanan iş takvimi doğrultusunda, modelin eğitim altyapısını oluşturacak olan **veri sağlama, klasörleme ve temizleme aşamasına** odaklanılmıştır.

* **Görev Sorumlusu:** Mustafa Polat
* **Gerçekleştirilen Operasyonlar:**
  1. Ses klonlama ve gerçek insan konuşmalarını barındıran veri setleri araştırmaları yapılmış ve eğitim için uygun veri seti yapısı oluşturulmuştur.
  2. İndirilen ham veri seti incelenmiş; bozuk olan, okunamayan veya .wav standardının dışında kalan hatalı dosyalar programatik olarak ayıklanmıştır (`src/clean_and_validate.py`).
  3. Makine öğrenmesi modelinin programatik olarak okuma yapabilmesi için proje ortamında standart bir dosya hiyerarşisi kurulmuştur (`dataset/real_voices` ve `dataset/fake_voices`).
  4. Gerçek ve yapay ses sayılarının homojen (dengeli) dağılımı sağlanmıştır.
* **Sonuç ve Sonraki Aşama:**
  Veri seti, projenin ihtiyacı olan "Gerçek" ve "Yapay" etiketlerine göre hatasız bir biçimde düzenlenerek fiziksel olarak hazır hale getirilmiştir. Bu çalışma ile proje, bir sonraki iş paketi olan **İP-3 (Python ile klasörlerden veri okuma döngülerinin kodlanması)** aşaması için tam uyumlu bir altyapıya kavuşmuştur.

---

## 📂 Proje Dizin Yapısı (İP-2 Standart Hiyerarşi)

```text
ai-voice-detection-ip2/
├── dataset/
│   ├── real_voices/              # Gerçek insan sesleri (.wav)
│   ├── fake_voices/              # Yapay zeka / TTS sesleri (.wav)
│   └── corrupted_quarantine/     # Bozuk/hatalı seslerin ayıklandığı karantina dizini
├── src/
│   ├── __init__.py
│   ├── config.py                 # Proje dizinleri, ses parametreleri ve etiketler
│   └── clean_and_validate.py     # Bozuk dosyaları ayıklayan ve dengeyi denetleyen modül (İP-2)
├── .vscode/
│   ├── settings.json             # VS Code Python yolu ve çalışma ortamı ayarları
│   └── launch.json               # VS Code F5 tek tıkla çalıştırma profilleri
├── main.py                       # İP-1 ve İP-2 doğrulama ana yürütücüsü
├── demo_bozuk_ses_ekle.py        # Hocaya canlı sunum için bozuk ses enjekte etme aracı
├── download_real_dataset.py      # Veri setine orijinal sesleri indirme aracı
├── requirements.txt              # Geliştirme ortamı bağımlılıkları (İP-1)
└── README.md                     # Aşama dokümantasyonu
```

---

## 💻 Terminalden Çalıştırma Komutları

VS Code veya PowerShell terminalinde şu komutları çalıştırabilirsiniz:

```powershell
# 1. İP-1 ve İP-2 doğrulamasını uçtan uca çalıştırmak için:
python main.py

# 2. Yalnızca veri temizleme, bozuk dosya ayıklama ve denge oranını görmek için (İP-2):
python src/clean_and_validate.py

# 3. İsteğe bağlı olarak daha fazla ses kaydı indirmek için:
python download_real_dataset.py 25
```

---

## 🎬 Hocaya Canlı Sunum Senaryosu (Adım Adım Rehber)

Hocanın karşısında İP-2 (Veri Temizleme ve Ayıklama) görevini canlı olarak sunmak için şu adımları izleyin:

### 1. Adım: Veri Setine Kasıtlı Olarak Bozuk Dosyaları Ekleyin
Terminalde şu komutu çalıştırın:
```powershell
python demo_bozuk_ses_ekle.py
```
> **Ne Olur?**  
> Veri setine 3 farklı hata senaryosu eklenir:
> - `demo_bozuk_1_bos_dosya.wav` *(0 baytlık boş dosya)*
> - `demo_bozuk_2_gecersiz_header.wav` *(Ses başlığı/header'ı bozulmuş sahte dosya)*
> - `demo_bozuk_3_yanlis_format.txt` *(Araya karışmış geçersiz metin dosyası)*

---

### 2. Adım: Temizleme Motorunu Çalıştırın
Hocaya hitaben:  
*"Hocam, Mustafa Polat olarak İP-2 kapsamında yazdığım veri temizleme modülü şimdi devreye giriyor ve veri setini tarıyor..."*  
diyerek şu komutu çalıştırın:

```powershell
python src/clean_and_validate.py
```
*(veya doğrudan `python main.py`)*

---

### 3. Adım: Terminaldeki Canlı Ayıklama Çıktısını Gösterin
Terminalde şu çıktı belirecektir:

```text
=================================================================
   70. GRUP SES VERİ SETİ DOĞRULAMA VE TEMİZLEME MODÜLÜ (İP-2)
   Sorumlu: Mustafa Polat (Veri Mühendisi)
=================================================================

  [!] BOZUK DOSYA TESPİT EDİLDİ: demo_bozuk_1_bos_dosya.wav
      -> Hata Nedeni : Geçersiz veya aşırı küçük dosya boyutu (0 bayt)
      -> İşlem       : Karantinaya taşındı -> dataset/corrupted_quarantine/real_demo_bozuk_1_bos_dosya.wav

  [!] BOZUK DOSYA TESPİT EDİLDİ: demo_bozuk_3_yanlis_format.txt
      -> Hata Nedeni : Desteklenmeyen dosya formatı: .txt (Yalnızca .wav ve .mp3 kabul edilir)
      -> İşlem       : Karantinaya taşındı -> dataset/corrupted_quarantine/real_demo_bozuk_3_yanlis_format.txt

  [!] BOZUK DOSYA TESPİT EDİLDİ: demo_bozuk_2_gecersiz_header.wav
      -> Hata Nedeni : Geçersiz veya aşırı küçük dosya boyutu (47 bayt)
      -> İşlem       : Karantinaya taşındı -> dataset/corrupted_quarantine/fake_demo_bozuk_2_gecersiz_header.wav

[+] Gerçek Sesler (Real Voices)  : 25 geçerli dosya
[+] Yapay Sesler (Fake Voices)   : 25 geçerli dosya
[!] Karantinaya Alınan Bozuk Ses : 3 dosya (Dizin: corrupted_quarantine)
[*] Toplam Kullanılabilir Veri   : 50 dosya
[*] Veri Seti Denge Oranı        : %100.0
[OK] Veri seti homojen dağılmış kabul edildi (Gerçek ve Yapay ses sayıları dengeli).
=================================================================
```

---

### 4. Adım: Karantina Klasörünü Gösterin ve Sunumu Tamamlayın
VS Code dosya gezgininde `dataset/corrupted_quarantine/` klasörünü açarak hocaya gösterin ve şu açıklamayı yapın:

> *"Hocam gördüğünüz gibi, modelimizin eğitim aşamasında çökmesini veya hatalı öğrenmesini önlemek için bu 3 bozuk dosyayı ana eğitim klasörlerinden otomatik olarak izole edip karantina dizinine taşıdık. Veri setimiz artık İP-3 (veri okuma döngüleri) için %100 temiz, dengeli ve hazır hale gelmiştir."*
