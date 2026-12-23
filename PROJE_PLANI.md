# Film Nabzı — Proje Planı ve Gereksinim Matrisi (Aşama 0)

Tarih: 23 Aralık 2026
Konu Dosyası: `Derin_Öğrenme_Proje_Konuları.docx.pdf` (Sayfa 1, Proje 5: *Film Yorumlarının Duygu Analizi*)
Kurum / Ders: Atatürk Üniversitesi, Veri Bilimi ve Analitiği Bölümü — Derin Öğrenme Dersi Final Projesi

## Konu Doğrulaması

Konu dosyasındaki Proje 5 tanımı doğrudan şu şekildedir:
- Başlık: **Proje 5: Film Yorumlarının Duygu Analizi**
- Kapsam: Film yorumlarının olumlu veya olumsuz olarak sınıflandırılması ve metin uzunluğunun başarıya etkisinin incelenmesi
- Veri seti: IMDB Movie Reviews
- Yöntem: Embedding + LSTM
- PDF sayfa 3'teki listede 5. sıra: `Sude` (ad-soyad ve öğrenci numarası kullanıcıdan teyit edilecek)

## Geliştirme Ortamı Özeti

- Bu çalışma ortamı: Python 3.12.16, 4 CPU çekirdeği, 15 GB RAM, 85 GB boş disk, **GPU yok**
- Mobil geliştirme araçları: Flutter 3.50.0 (Dart 3.14.0), OpenJDK 21, `/opt/android-sdk`
- Sonuç: Derin öğrenme eğitimleri (özellikle çok dilli transformer ince ayarı, nöral çeviri ve 3 tohumlu uzunluk deneyleri) Google Colab GPU'da "Tümünü çalıştır" mantığıyla koşturulacak, sonuçlar tek bir dışa aktarım dosyasında (`film_nabzi_results.json` / zip) toplanacaktır. Kod doğrulama, küçük örnek testleri, YouTube modülü testleri, rapor/sunum üretimi ve Flutter APK hazırlığı bu ortamda yürütülecektir.

## Öncelik Sırası

1. **Zorunlu (P1):** IMDB 50k, Embedding + tek yönlü LSTM, metin uzunluğu deneyi, Türkçe + İngilizce veri ve genişletme, YouTube entegrasyonu, internetsiz Flutter APK, rapor, sunum, son kontrol.
2. **Özgün Katkı (P2):** Duygu nabzı (kelime kelime olasılık eğrisi + rastgele kesme deneyi), erken karar deneyi.
3. **Güçlendirme (P3):** TF-IDF + Lojistik Regresyon kıyaslaması, BiLSTM, çok dilli transformer (XLM-RoBERTa / mDistilBERT), zor yorumlar testi, Türkçe öğrenme eğrisi.
4. **Zaman Kalırsa (P4):** Yazım hatası ve Türkçe karaktersiz dayanıklılık deneyi, film karnesi, mobilde "Modeli kandır" ve "Kelimeyi değiştir" ekranları.

Bir öncelik grubu çalışır hale gelmeden sonrakine geçilmeyecektir.

## Gereksinim Tablosu

| Madde | Nasıl Karşılanacak | Aşama | Durum |
|---|---|---|---|
| Konu ve öğrenci teyidi (Proje 5) | PDF'teki tanım doğrulandı; öğrenci bilgileri ve tercihler soruldu | Aşama 0 | Devam ediyor |
| Çalışma planı ve takvim | Öncelik bazlı gereksinim matrisi ve göreli takvim oluşturuldu | Aşama 0 | Tamamlandı (teslim tarihi ile güncellenecek) |
| IMDB 50.000 ham yorum analizi (P1) | Ham metin içeren 50k IMDB seti yüklenecek; sınıf dağılımı, tekrarlar, HTML kalıntıları, uzunluk dağılımları grafik ve yorumlarla incelenecek | Aşama 1 | Bekliyor |
| Gerçek Türkçe film yorum setleri (P1) | Açık erişimli en az 3 Türkçe veri seti (lisans, boyut, puanlama) karşılaştırılıp seçilecek; ortak etiket eşikleri gerekçelendirilecek | Aşama 2 | Bekliyor |
| IMDB'nin Türkçeye çevirisi + kalite kontrolü (P1) | Açık kaynaklı çeviri modeliyle alt küme çevrilecek; rastgele örnekler incelenerek kalite ve hata notları eklenecek | Aşama 2 | Bekliyor |
| YouTube tarzı yorumlar ve veri artırma (P1) | Kısa/argolu/emojili/yazım hatalı örnekler + yalnızca eğitim verisine uygulanan artırma (yazım hatası, TR karakter kaldırma, geri çeviri); her satırda kaynak/dil/yöntem etiketi | Aşama 2 | Bekliyor |
| Sızıntısız veri ayrımı ve TR sorunları (P1) | Önce train/val/test ayrımı (yorum ve çevirisi aynı bölümde); yakın tekrar temizliği; gerçek TR test seti; İ/i, I/ı, ekler ve olumsuzluk kuralları | Aşama 2 | Bekliyor |
| Veri genişletme etkisi deneyi (P1) | Yalnızca EN / +çeviri / +gerçek TR / hepsi karşılaştırması; aynı LSTM, aynı sabit ayarlar, aynı bağımsız TR ve EN test kümeleri | Aşama 2, 4 | Bekliyor |
| Zor yorumlar araştırması ve testi (P3) | Lisanslı TR/EN ironi setleri araştırılacak; sentetik örnekler yalnızca train'de; gerçek yorumlardan tür bazlı zor test seti; emoji korunacak; val eşikli "kararsız"; ironi ikincil başlık denemesi | Aşama 3 | Bekliyor |
| TF-IDF + Lojistik Regresyon kıyaslaması (P3) | Aynı train/val/test üzerinde hızlı alt kıyas noktası | Aşama 4 | Bekliyor |
| Embedding + tek yönlü LSTM ana model (P1) | Önce yalnızca IMDB, sonra iki dilli veriyle eğitim; dropout, early stopping, gradient clipping, masking; parametre/süre/hız kaydı | Aşama 4 | Bekliyor |
| BiLSTM karşılaştırması (P3) | Aynı ayarlarla çift yönlü okumanın katkısı ölçülecek | Aşama 4 | Bekliyor |
| Çok dilli transformer ince ayarı (P3) | Colab GPU'da XLM-RoBERTa veya mDistilBERT ince ayarı; LSTM ve BiLSTM ile aynı testte karşılaştırma | Aşama 4 | Bekliyor |
| Metin uzunluğu deneyi A, B, C (P1) | A: 50/100/200/300/500 token; B: kısa/orta/uzun yorum (LSTM vs transformer); C: baştan/sondan kesme; TR için A ve B; mümkünse 3 tohum (ort ± sapma) | Aşama 5 | Bekliyor |
| Duygu nabzı + rastgele kesme eğitimi (P2) | LSTM ile ilk 1, 2, 3... kelimede olumlu olasılığı eğrisi; eğitimde rastgele kesmenin normal başarıya etkisi ölçülecek | Aşama 6 | Bekliyor |
| Erken karar deneyi (P2) | Tahminin hangi kelimeden sonra sabitlendiği; olumlu/olumsuz, TR/EN, kısa/uzun karşılaştırması | Aşama 6 | Bekliyor |
| Türkçe öğrenme eğrisi (P3) | EN + 0/500/1.000/5.000/10.000 gerçek TR yorum; aynı TR testte LSTM vs transformer | Aşama 6 | Bekliyor |
| Yazım hatasına dayanıklılık testi (P4) | Teste %0/%5/%10/%20 gürültü + TR karaktersiz sürüm; iki dilde performans düşüşü grafiği | Aşama 6 | Bekliyor |
| Değerlendirme ve hata analizi (P1) | TR/EN ayrı Accuracy, Precision, Recall, F1, Confusion Matrix; öğrenme eğrileri; aşırı/yetersiz öğrenme; en az 20 hatanın gruplanmış analizi; etkili kelimeler | Aşama 7 | Bekliyor |
| YouTube yorum çekici ve özetleyici (P1) | watch, youtu.be, shorts; API anahtarsız açık kütüphane (lisans/ToS/çalışma kontrolü) + ayrı YouTube Data API v3 modülü; spam temizliği; hata yönetimi; kayıtlı demo videoları | Aşama 8 | Bekliyor |
| Film karnesi (P4) | Oyunculuk, senaryo, müzik, görsellik yön bazlı duygu oranı; iki video karşılaştırma; düşük örnekte "yetersiz veri" | Aşama 8 | Bekliyor |
| Flutter internetsiz duygu motoru (P1) | Tek yönlü LSTM'in TFLite (LiteRT) veya ONNX'e aktarımı; sıkıştırma öncesi/sonrası boyut, hız ve doğruluk; birebir aynı ön işleme ve sözlük (İ/i, I/ı testleri) | Aşama 9 | Bekliyor |
| Mobil uygulama ekranları ve tasarım (P1) | Sinema + nabız temalı özgün logo/renk, açık/koyu tema, yükleniyor/boş/hata durumları; Ana, Yorum (animasyonlu nabız + etkili kelimeler + ironi uyarısı), YouTube, Geçmiş, Hakkında | Aşama 9 | Bekliyor |
| Mobil P4 oyunlaştırılmış ekranlar (P4) | "Modeli kandır" ve "Kelimeyi değiştir" ekranları | Aşama 9 | Bekliyor |
| Notebook-uygulama uyumu ve APK (P1) | En az 20 yorumda birebir tahmin karşılaştırması; uçak modu testi; README ile GitHub deposu; GitHub Actions ile imzalı APK (Secrets); kurulum ve test listesi | Aşama 9 | Bekliyor |
| Proje raporu (P1) | 8–15 sayfa PDF; istenen tüm bölümler + Özgün Katkılar tablosu + AI araçları beyanı + tam kaynakça; tüm sayılar çalıştırılmış koddan | Aşama 10 | Bekliyor |
| Sunum ve savunma paketi (P1) | 10–12 slayt (PPTX/PDF), konuşma notları, 2–3 dk canlı demo (uçak modunda nabız), yedek ekran kaydı planı, 20 savunma sorusu ve cevabı | Aşama 10 | Bekliyor |
| Veri seti ve Colab not defteri teslimi (P1) | Çalıştırılabilir, çıktıları görünür `.ipynb` + başlangıç/genişletilmiş veri setleri veya indirme bağlantıları | Aşama 1–11 | Bekliyor |
| Son doğrulama ve tutarlılık kontrolü (P1) | Madde bazlı kanıt tablosu; notebook baştan sona kontrol; APK test listesi; notebook, rapor, sunum ve uygulamadaki sayıların eşitlenmesi | Aşama 11 | Bekliyor |

## Göreli Takvim (Teslim Tarihi Gelince Tarihlenecek)

Teslim tarihi henüz bildirilmediği için plan 14 günlük bir pencere üzerinden kurgulanmıştır; tarih geldiğinde günler doğrudan takvim tarihine çevrilecektir.

| Gün Aralığı | Aşama | Ana Çıktı |
|---|---|---|
| Gün 1 | Aşama 0 | Plan onayı, çerçeve ve ortam netleştirme |
| Gün 1–2 | Aşama 1 | IMDB 50k keşifsel analiz, grafikler ve temizleme kuralları |
| Gün 2–4 | Aşama 2 | TR veri seti seçimi, çeviri + kalite kontrolü, sızıntısız ayrım, artırma |
| Gün 4–5 | Aşama 3 | Zor yorumlar veri araştırması, etiketlenmiş zor test seti, kararsız eşiği |
| Gün 5–6 | Aşama 4 | Colab GPU eğitim paketi: TF-IDF+LR, LSTM (EN ve EN+TR), BiLSTM, Transformer |
| Gün 7–8 | Aşama 5 | Metin uzunluğu deneyleri (A, B, C; EN ve TR; 3 tohum) |
| Gün 8–9 | Aşama 6 | Duygu nabzı, erken karar, TR öğrenme eğrisi (+ P4 yazım hatası deneyi) |
| Gün 9 | Aşama 7 | TR/EN değerlendirme tabloları, 20+ hata analizi, kelime etkisi |
| Gün 10 | Aşama 8 | YouTube çekici modülü, kayıtlı demo videoları (+ P4 film karnesi) |
| Gün 10–12 | Aşama 9 | Model dönüşümü/sıkıştırma, Flutter uygulaması, parity testi, GitHub Actions APK |
| Gün 12–13 | Aşama 10 | 8–15 sayfa PDF rapor, 10–12 slayt sunum, konuşma notları, 20 savunma sorusu |
| Gün 14 | Aşama 11 | Baştan sona kontrol, sayı tutarlılığı denetimi, teslim paketi |

## Onaylanan Kararlar ve Öğrenci Bilgileri

- **Öğrenci:** Sude Demiroğlu (`243303024`)
- **Öğretim Üyesi:** Mahmut Ensar GÖKTAŞ
- **Teslim Süresi:** Bugün akşam (~6 saat; 23 Aralık 2026)
- **Çerçeve:** Keras / TensorFlow (ders ile uyumlu; TFLite/LiteRT mobil dönüşümü doğrudan)
- **Colab Ortamı:** Colab Pro (GPU ile "Tümünü çalıştır" not defteri, tek sonuç dosyası dışa aktarımı)
- **Bilgisayar:** Intel i7-14700, 16 GB RAM
- **Telefon:** Android (ARM64 öncelikli, evrensel uyumlu APK)
- **Rapor / Sunum:** PDF (8–15 sayfa) + PPTX (10–12 slayt, konuşma notları)
- **GitHub ve Gizli Anahtar Politikası:** Depo ve GitHub Actions iş akışı anahtarsız hazırlanacak; hiçbir API anahtarı veya özel parola koda/depoya konmayacak. YouTube için anahtarsız açık kaynak kütüphane kullanılacak; resmi YouTube Data API v3 yalnızca ortam değişkeninden okuyan ayrı bir modül olarak bırakılacak. İmzalı APK için CI içinde geçici anahtar deposu (ephemeral keystore) veya yerel debug/test imzası kullanılacak; kalıcı yayın imzası için Secrets belgelenecek.

## 6 Saatlik Hızlandırılmış Uygulama Planı

1. **0:00–0:45 — Aşama 1 (IMDB 50k):** Ham 50.000 yorum indirilecek; sınıf dağılımı, tekrar, HTML ve uzunluk analizleri grafik ve gerekçelerle üretilecek.
2. **0:45–1:45 — Aşama 2 & 3 (Veri Genişletme + Zor Yorumlar):** Açık erişimli Türkçe veri setleri lisans/boyut/puanlama bazında araştırılıp karşılaştırılacak, seçilen gerçek Türkçe setlerle sızıntısız train/val/test ayrımı kurulacak, Kaggle/IMDB çeviri stratejisi ve yalnızca eğitime uygulanan artırma + sentetik/gerçek zor yorum testi hazırlanacak.
3. **1:45–3:00 — Aşama 4–7 (Colab Pro Not Defteri + Yerel Doğrulama):** Keras/TF tabanlı tam çalıştırılabilir `.ipynb` (`TF-IDF+LR`, tek yönlü `LSTM` EN/EN+TR, `BiLSTM`, `XLM-RoBERTa`/`mDistilBERT`, uzunluk deneyleri A/B/C, Duygu Nabzı, Erken Karar, Türkçe Öğrenme Eğrisi, Yazım Hatası testi, Hata Analizi ve TFLite dönüşümü) üretilecek. GPU gerektirmeyen doğrulama (TF-IDF+LR ve küçük mimari duman testi + TFLite dönüşüm testi) burada çalıştırılacak; GPU sonuçları gelene kadar raporda/sunumda olmayan metrikler `[DOLDURULACAK]` olarak işaretlenecek.
4. **3:00–3:30 — Aşama 8 (YouTube Modülü):** `watch`, `youtu.be`, `shorts` destekli anahtarsız yorum çekici, spam temizliği, hata yönetimi, yedek API v3 modülü, önceden kaydedilmiş demo çıktıları ve Film Karnesi modülü doğrulanacak.
5. **3:30–4:45 — Aşama 9 (Flutter Uygulaması & APK):** Sinema+nabız temalı açık/koyu arayüz, internetsiz TFLite/LiteRT çıkarım motoru (not defteriyle birebir aynı sözlük ve İ/i–I/ı ön işleme), animasyonlu duygu nabzı, YouTube ekranı, geçmiş, hakkında, `Modeli kandır` ve `Kelimeyi değiştir` ekranları hazırlanıp parity testi ve Android APK derlemesi yapılacak.
6. **4:45–5:45 — Aşama 10 (Rapor, Sunum, Savunma):** 8–15 sayfa PDF rapor, 10–12 slayt konuşma notlu PPTX, 2–3 dk canlı demo planı, 20 savunma soru-cevabı.
7. **5:45–6:00 — Aşama 11 (Son Kontrol):** Kanıt tablosu, tutarlılık denetimi ve Colab Pro çalıştırma kılavuzu.

## Öncelik Kapsam Notu

6 saatlik süre nedeniyle P1, P2 ve P3 eksiksiz kodlanıp hazırlanacaktır. P4 maddelerinden yazım hatası testi, film karnesi, "Modeli kandır" ve "Kelimeyi değiştir" ekranları yalnızca P1–P3 doğrulandıktan sonra hızlı/temiz sürüm olarak eklenecek; Colab GPU koşumu kullanıcı tarafından tamamlandığında tek sonuç paketi (`film_nabzi_results.zip`) rapor/sunum/uygulamadaki `[DOLDURULACAK]` alanlara otomatik işlenecektir.

