# Film Nabzı

Atatürk Üniversitesi, Uygulamalı Bilimler Fakültesi, Veri Bilimi ve Analitiği Bölümü — **Derin Öğrenme Dersi Final Projesi (Proje 5)**

- **Öğrenci:** Sude Demiroğlu (`243303024`)
- **Öğretim Üyesi:** Mahmut Ensar GÖKTAŞ
- **Tarih:** 23 Aralık 2026
- **Kapsam:** İki dilli (TR/EN) film yorumu duygu analizi, metin uzunluğunun etkisi, kelime bazlı **Duygu Nabzı**, **Erken Karar Deneyi**, Türkçe öğrenme eğrisi, YouTube yorum analizi ve tamamen çevrimdışı çalışan Flutter Android uygulaması.

> **ÖNEMLİ — GitHub'a Yüklemeden Önce Tek Adım (`.tflite` Dosyası):**
> Sohbet arayüzü `.tflite` uzantılı ikili yüklemesini engellediği için bu depodaki `mobile_app/assets/models/vocab.json` **30.000 kelimelik final Colab Pro GPU sözlüğüdür**; ancak `mobile_app/assets/models/film_nabzi_lstm_dynamic.tflite` dosyası yereldeki eski ön doğrulama (20k / 1,71 MB) modelidir. **GitHub'a push etmeden önce** Google Colab'dan indirdiğin `film_nabzi_results.zip` içindeki `uygulama/film_nabzi_lstm_dynamic.tflite` (**4,22 MB**) dosyasını `mobile_app/assets/models/film_nabzi_lstm_dynamic.tflite` üzerine **kopyalayıp değiştir**; aksi hâlde GitHub Actions APK derlemesinde sözlük boyutu uyuşmazlığı oluşur.

## Öne Çıkan Gerçek Sonuçlar (Colab Pro GPU, `SEED=42`)

| Deney / Model | Eğitim n | IMDB EN F1 | RT Kısa EN F1 | Beyazperde TR F1 | Süre / Hız |
|---|---:|---:|---:|---:|---|
| XLM-RoBERTa-base (256 tok, fp16) | 20.000 | **0,9123** | **0,8499** | **0,8982** | 357,3 sn · 1,921 ms |
| TF-IDF (1–2 gram, 40k) + LR | 79.506 | 0,9038 | 0,8090 | 0,8913 | 32,9 sn · 0,352 ms |
| LSTM(64) [D4: 2 EN + Gerçek TR] | 66.988 | 0,8544 | 0,7920 | 0,8829 | 25,2 sn · 0,084 ms |
| 1D-CNN(96×5) [D5 Hepsi] | 79.506 | 0,8482 | 0,7899 | 0,8820 | 14,7 sn · 0,094 ms |
| BiLSTM(64) [D5 Hepsi] | 79.506 | 0,8377 | 0,7606 | 0,8780 | 48,3 sn · 0,101 ms |
| **LSTM(64) [Nabız %25 kesme — Mobil]** | 79.506 | 0,8204 | 0,7596 | **0,8765** | 29,8 sn · 0,084 ms |
| LSTM(64) [D_KONTROL: D1 ile aynı boyut] | 21.061 | 0,8265 | 0,7666 | 0,8599 | 10,2 sn · 0,084 ms |
| LSTM(64) [D1: Yalnızca IMDB] | 21.061 | 0,8395 | 0,7364 | 0,4225 | 14,0 sn · 0,082 ms |

- **Mobil TFLite (Dynamic 8-bit):** `15,34 MB → 4,22 MB` (−%72,5), CPU `1,269 ms/yorum` (2,45× hızlanma), 300 dengeli test `Acc=0,8600 / F1=0,8552`, `LastValidStep` farkı `0,00000027`, 25 yorum parite maks farkı `0,00112`.
- **Metin Uzunluğu (`max_len`, 3 tohum):** IMDB `50→500` arasında `0,7537 → 0,8652` (+11,2 puan); Türkçe `max_len=200`'de zirve (`0,8800±0,0015`). Uzun `>300` IMDB'de LSTM `0,7771` vs XLM-R `0,8537`.
- **Dürüst olumsuz bulgular:** Tweet tabanlı yardımcı ironi başlığı TR F1'i `0,8756 → 0,8559` (−2,0 puan) düşürdüğü için mobil modele alınmadı. Nabız için %25 rastgele kesme IMDB'de −2,8 puan bedel ödedi.

## Güvenlik ve Anahtar Politikası

Bu depoda **hiçbir API anahtarı, parola veya özel sertifika saklanmaz**.
- YouTube yorum çekici varsayılan olarak API anahtarsız `youtube-comment-downloader` (MIT) kütüphanesini kullanır (akademik prototip). Resmi YouTube Data API v3 desteği ayrı bir modülde (`src/youtube_data_api.py`) yalnızca ortam değişkeni (`YOUTUBE_DATA_API_KEY`) üzerinden çalışır.
- GitHub Actions (`.github/workflows/build_apk.yml`) gizli anahtar tanımlı değilse CI içinde geçici öz-imzalı anahtar deposuyla imzalı APK üretir; kalıcı yayın imzası istenirse GitHub Secrets (`KEYSTORE_BASE64`, `KEYSTORE_PASSWORD`, `KEY_ALIAS`, `KEY_PASSWORD`) eklenebilir.

## Dizin Yapısı

```text
film_nabzi/
├── notebooks/
│   ├── Film_Nabzi_23_12_26_Yorumlu.ipynb  # Çalıştırılmış GPU çıktıları + 44 Türkçe YORUM hücresi
│   └── Film_Nabzi_Colab_Pro.ipynb         # Temiz yeniden çalıştırılabilir Colab şablonu
├── src/                                   # Veri, ön işleme, rapor, sunum ve denetim betikleri
├── server/youtube_api_server.py           # Opsiyonel FastAPI yedek yorum servisi
├── mobile_app/                            # Flutter Android uygulaması (çevrimdışı LiteRT/TFLite)
├── reports/
│   ├── Film_Nabzi_Proje_Raporu.pdf        # 10 sayfa Atatürk Üniversitesi formatında final rapor
│   └── savunma_sorulari_20.md             # 20 savunma sorusu ve cevabı
├── presentation/
│   └── Film_Nabzi_Sunum.pptx              # 17 slayt, konuşma notları ve gerçek GPU grafikleri
└── .github/workflows/build_apk.yml        # GitHub Actions otomatik release APK hattı
```

## Android APK İndirme (GitHub Actions)

1. Yukarıdaki **4,22 MB `.tflite`** dosyasını `mobile_app/assets/models/film_nabzi_lstm_dynamic.tflite` üzerine kopyala.
2. Tüm klasörü GitHub depona (`main` dalına) yükle.
3. GitHub'da **Actions** sekmesine gir → **Build Signed Android APK** iş akışı otomatik başlar (manuel başlatmak için **Run workflow**).
4. İşlem yeşil onay alınca sayfanın altındaki **Artifacts → `film-nabzi-release-apk`** dosyasını indir ve içindeki `app-release.apk` dosyasını Android telefonuna kur.

## Kullanılan Açık Kaynak Veri Setleri ve Lisanslar

- `stanfordnlp/imdb` — Maas vd. (2011), ACL-HLT 2011
- `cornell-movie-review-data/rotten_tomatoes` — Pang & Lee (2005), ACL 2005 (HF kartı: `unknown`)
- `TFLai/turkish_movie_sentiment` — **CC0-1.0**
- `turkish-nlp-suite/beyazperde-top-300-movie-reviews` — **CC-BY-SA-4.0** (Altinok, ACL 2023)
- `winvoker/turkish-sentiment-analysis-dataset` (`HUMIR`, otel yorumları filtrelenmiş) — **CC-BY-SA-4.0** (Ucan vd., 2016)
- `Helsinki-NLP/opus-mt-tc-big-en-tr` — **CC-BY-4.0** (Tiedemann & Thottingal, 2020)
- `mcemilg/IronyTR` — Ozturk vd. (2021) (HF kartı: `unknown`)
- `cardiffnlp/tweet_eval` (`irony`) — SemEval-2018 Task 3 (Van Hee vd., 2018) (HF kartı: `unknown`)
- `FacebookAI/xlm-roberta-base` — Conneau vd. (2020), ACL 2020
- `youtube-comment-downloader` — **MIT License**
