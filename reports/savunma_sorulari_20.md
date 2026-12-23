# Film Nabzı — 20 Savunma Sorusu ve Cevabı

Bu soruları Embedding, LSTM, metin uzunluğu deneyi, veri genişletme, sızıntı önleme ve Duygu Nabzı konularına ağırlık vererek hazırladım. Bütün sayılar 23 Aralık 2026 tarihli Google Colab Pro GPU (`Film_Nabzi_23_12_26_Yorumlu.ipynb`, `results.json`) çalıştırmasından alındı.

### 1. Bu projede neden standart RNN yerine LSTM kullandık?
Standart RNN'ler uzun film yorumlarında geri yayılım sırasında gradyanların küçülmesi (vanishing gradient) nedeniyle cümle başındaki bilgiyi cümle sonuna taşıyamaz. LSTM (Hochreiter & Schmidhuber, 1997) hücre durumu (`cell state`) ve unutma/giriş/çıkış kapılarıyla önemli duygu sinyallerini daha uzun mesafeler boyunca korur.

### 2. Embedding katmanı ne iş yapar, one-hot kodlamadan farkı nedir?
30.000 kelimelik bir sözlükte one-hot vektörler 30.000 boyutlu, seyrek ve anlamsızdır ("harika" ile "mükemmel" arasındaki uzaklık "harika" ile "berbat" kadardır). `Embedding(30000, 128)` her kelime indeksini eğitimle öğrenilen 128 boyutlu yoğun bir vektöre çevirir. Toplam **3.889.473** parametrenin **%98,7'si (3.840.000)** bu katmandadır.

### 3. LSTM'in içinde hangi üç kapı var ve neye karar verirler?
- **Unutma kapısı (forget gate):** Önceki hücre durumundan ne kadar bilginin silineceğine karar verir (ör. "sıkıcıydı ama..." sonrasında olumsuzluğun etkisini azaltır).
- **Giriş kapısı (input gate):** Yeni gelen kelimenin hangi bilgisinin belleğe yazılacağını seçer.
- **Çıkış kapısı (output gate):** Güncellenmiş hücre durumunun ne kadarının gizli durum (`h_t`) olarak dışarı aktarılacağını belirler.

### 4. Uygulamada XLM-RoBERTa, 1D-CNN veya BiLSTM yerine neden tek yönlü LSTM seçtik?
XLM-RoBERTa üç testte de birinci oldu (IMDB 0,9123; RT 0,8499; TR 0,8982) ancak **278M parametre** ve **1,921 ms/yorum** hızla LSTM'den **23 kat daha yavaş**. `1D-CNN` en hızlı sinir ağı (14,7 sn; TR 0,8820) oldu, `BiLSTM` Türkçede 0,8780 verdi; ama ikisi de kelime kelime ilerleyen nedensel **Duygu Nabzı** üretemez. Tek yönlü LSTM hem geleceği görmeden olasılık akışı çizer hem de **4,22 MB** TFLite olarak telefonda **1,269 ms/yorum** hızda internetsiz çalışır.

### 5. `mask_zero=True` ne sağlar ve mobilde bunu nasıl bozulmadan aktardık?
Kısa yorumların sonuna eklenen `0` (`<pad>`) tokenlarının LSTM gizli durumunu etkilememesi için eğitimde `mask_zero=True` kullandım. TFLite dönüştürücüsü dinamik maskeyi doğrudan desteklemediği için `return_sequences=True, unroll=True` kopyasında son geçerli adımı seçen `LastValidStep` katmanını yazdım. Colab GPU modelinde maskeli Keras ile maskesiz mobil Keras arasındaki maksimum fark yalnızca **0,00000027** çıktı.

### 6. Dropout, SpatialDropout1D, EarlyStopping ve Gradient Clipping neden gerekli?
- `SpatialDropout1D(0,2)` embedding kanallarını topluca düşürür ve cuDNN hızlı çekirdeğini bozmaz.
- `Dropout(0,3)` LSTM çıkışında aşırı öğrenmeyi sınırlar.
- `EarlyStopping(val_loss, patience=2, restore_best_weights=True)` tüm tekrarlı mimarilerde 1–2. epoch sonrası başlayan aşırı öğrenmeyi (`LSTM val_loss: 0,2937 → 0,3528`) durdurup en iyi ağırlığı geri yükler.
- `clipnorm=1,0` gradyan patlamasını engeller.

### 7. Kelime sözlüğü mü yoksa WordPiece mi daha iyi çıktı?
30.000 kelimelik sözlük İngilizce IMDB'de **%3,58**, Rotten Tomatoes'ta **%5,29** OOV üretirken eklemeli yapı nedeniyle Türkçede **%14,89 OOV** üretti. Aynı veride eğittiğim 16.000 parçalık WordPiece ise Türkçe `[UNK]` oranını **%0,0**'a indirdi. Mobil uygulamada Python–Dart paritesi sıfır riskli olduğu için kelime sözlüğünü korudum; WordPiece entegrasyonunu en güçlü sonraki adım olarak raporladım.

### 8. Metin uzunluğu deneyinde `max_len` sınırını 50'den 500'e çıkarınca ne oldu?
3 tohumlu (42, 123, 2024) deneyde IMDB'de kesilme oranı **%97,8 → %8,2** düştü ve F1 **0,7537 → 0,8652 (+11,2 puan)** yükseldi; ancak eğitim süresi 18,2 sn'den 57,4 sn'ye (3,15×) çıktı. Türkçede ise F1 **`max_len=200`'de zirve yaptı (0,8800±0,0015)** ve 500'de 0,8770'e hafifçe indi (gereksiz sıfır dolgusu gürültüsü). İki dilli denge için `max_len=200` seçtim.

### 9. Uzun yorumlarda başını (`post`) mı sonunu (`pre`) mı tutmak daha iyi çıktı?
Sert **`max_len=100`** sınırında sonu tutmak (`pre`) IMDB'de başını tutmaktan +1,38 puan iyiydi (**0,8262 vs 0,8124**), çünkü nihai yargı çoğunlukla sonda yazılıyor. Üretim sınırımız olan **`max_len=200`**'de ise **`post` üç testin tamamında `pre`'yi geçti** (IMDB 0,8516 vs 0,8353; RT 0,7742 vs 0,7542; TR 0,8787 vs 0,8740).

### 10. LSTM uzun metinlerde XLM-RoBERTa'ya göre neden daha çok düştü?
IMDB'de 300 kelimeyi aşan yorumlarda LSTM F1 skoru kısa gruba göre **−10,9 puan** düştü (`≤100: 0,8865 → >300: 0,7771`). Aynı uzun grupta XLM-RoBERTa **0,8537** ile farkı **+7,7 puana** açtı. Nedeni LSTM'in tüm geçmişi tek sabit boyutlu gizli durumda sıkıştırması ve `max_len=200` kesmesidir; transformer öz-dikkati uzak kelimeleri doğrudan bağlar.

### 11. Veri genişletmenin katkısını nasıl ispatladın? Satır sayısından mı geldi?
Aynı tek yönlü LSTM yalnızca IMDB (`D1`, n=21.061) ile Türkçede **0,4225** F1 aldı. Sadece OPUS-MT çevirisi (`D3`) +33,3 puan (`0,7558`), gerçek Türkçe yorumlar (`D4`) +46,0 puan (**0,8829**) getirdi. Bunu kanıtlamak için eğitim sayısını `D1` ile birebir aynı (**21.061**) tuttuğum **`D_KONTROL`** deneyini koştum ve Türkçe F1 yine **0,8599 (+43,7 puan)** çıktı. Bu artışın satır sayısından değil dil çeşitliliğinden geldiğini kanıtlıyor.

### 12. Türkçe veri setlerinde bulduğun en kritik veri kalitesi sorunları nelerdi?
- `HUMIR` içinde filmle karışmış **9.889 otel kelimeli yorumu** yakalayıp dışladım (42.148 film satırı tutuldu).
- Türkçe kaynaklar aynı siteden geldiği için **`TFLai–HUMIR` arasında 10.333**, `TFLai–BP300` arasında **1.210**, `BP300–HUMIR` arasında **673** birebir çakışma buldum ve temizledim.
- OPUS-MT çevirilerini örneklerle kontrol ettiğimde `"good plot" → "iyi bir arsanın"` ve `"patricia hunter" → "patricia avcı"` gibi hatalar gördüm; çeviriyi gerçek Türkçe teste hiç sokmadım.

### 13. Beyazperde 2,5–3,9 yıldız aralığını neden eğitimden çıkardık?
Orta puanlı yorumların çoğu karışık duygulu olduğundan zorla 0/1 yapmak etiket gürültüsü yaratır. TFLai'de 25.927, BP300'de 896 yorumu ikili eğitimden çıkardım. Ayrılan 597 boş olmayan tam 3,0 yıldızlı gerçek yorumda modelin çıktısı **%45,23 olumlu, %43,38 olumsuz ve %11,39 kararsız** olarak simetrik bölündü.

### 14. Veri sızıntısını (data leakage) nasıl önledik?
IMDB'deki 123 eğitim–test çakışmasını ve Türkçe kaynaklar arası çakışmaları bölümleme öncesinde temizledim. Tüm sabit test kümeleri (`IMDB 24.797`, `RT 1.066`, `TR 5.000`) kilitlendikten sonra çeviri, yazım hatası (`4.000`), Türkçe karaktersiz (`2.500`) ve kısa şablon (`18`) artırmaları yalnızca eğitime uygulandı; bütün sızıntı kontrolleri **0** döndü.

### 15. Türkçe `I/ı`, `İ/i` ve yazım hatası deneyinde ne buldun?
Varsayılan `.lower()` fonksiyonu `'IŞIK'` kelimesini `'işik'` yapıp `'İYİ'` içine görünmez `U+0307` ekler; emoji belirteçlerini de küçük ASCII (`emoji_thumbs_up`) tutarak küçültmeden *sonra* ürettim. Dayanıklılık testinde **%20 rastgele yazım hatası** TR F1'i **−1,14 puan** (`0,8756 → 0,8642`) düşürürken Türkçe karakterleri tamamen silmek **−1,53 puan** (`0,8603`) düşürdü — yani küresel karakter kaybı %20 hatadan daha zararlı çıktı.

### 16. Duygu Nabzı ve %25 rastgele kesme eğitiminin gerçek maliyeti ne oldu?
Nabız örneğinde (`"ilk başta sıkıcı ve yavaş sandım ama oyunculuk ve sonu harika çıktı kesinlikle izleyin"`) olasılık `"sıkıcı"`da **0,102**'ye düşüp `"harika"`da **0,628**'e sıçradı ve `"izleyin"`de **0,870** ile kapandı. Modeli yarım cümlelere alıştırmak için eğitimde %25 rastgele önek kesme uyguladım; dürüst bedel olarak normal **IMDB F1 0,8482 → 0,8204 (−2,8 puan)** ve **RT 0,7805 → 0,7596 (−2,1 puan)** düştü, Türkçe F1 ise **0,8756 → 0,8765 (+0,09 puan)** korundu.

### 17. Erken Karar Deneyi ve Türkçe öğrenme eğrisinde ne gördün?
Erken Karar deneyinde (n=200/kaynak) kararın sabitlendiği medyan kelime Türkçede **3,0** (%14,3), Rotten Tomatoes'ta **5,5** (%33,3), uzun IMDB'de **13,5** (%35,0) çıktı. Türkçe öğrenme eğrisinde sıfır Türkçe veriyle **0,4545** olan TR F1 yalnızca **500 gerçek Türkçe yorumla 0,7789'a (+32,4 puan)** sıçradı (`1k: 0,8011`, `5k: 0,8364`, `10k: 0,8543`).

### 18. Dynamic 8-bit TFLite nicemleme ve parite testinin sonuçları neler?
Colab GPU modelinde dynamic 8-bit nicemleme boyutu **15,34 MB → 4,22 MB (−%72,5)** düşürdü, ortalama CPU gecikmesini **3,107 → 1,269 ms (2,45× hızlanma)** yaptı ve 300 dengeli örnekte doğruluk (**0,8600**) ile F1 (**0,8552**) skorunu hiç kaybetmedi. 25 yorumluk Keras–TFLite parite testinde en büyük mutlak fark yalnızca **0,00112** çıktı.

### 19. YouTube yorum analizinde canlı test ve yasal sınır nedir?
`youtube-comment-downloader` (MIT) ile anahtarsız çalıştırdığım canlı *Inception* testinde **30 yorumdan 8'i olumlu, 14'ü kararsız (%46,7), 8'i olumsuz** çıktı; kısa ve esprili YouTube akışında kararsız bandının değeri netleşti. YouTube Kullanım Şartları Bölüm 4 otomatik toplamayı kısıtladığı için resmi **YouTube Data API v3** modülünü (`src/youtube_data_api.py`) ayrıca hazırladım (depoda hiçbir anahtar yoktur).

### 20. Beklenen sonucu vermeyen veya modelin zorlandığı durumlar hangileri?
- **Yardımcı ironi başlığı (olumsuz bulgu):** Tweet tabanlı `IronyTR` ve `SemEval-2018` ile çok görevli eğitim Türkçe duygu F1'i **0,8756 → 0,8559 (−2,0 puan)** düşürdü, ironi F1'leri düşük kaldı (`0,3866` / `0,3256`); mobil modele almadım.
- **Zor yorumlar & parite hataları:** En düşük zor kategori İngilizce olumsuzluk (**0,6733**). Parite testinde *"Harika film 🤮"* (`0,88025`) ironik emoji çatışmasını, *"İlk başta sıkıcı sandım ama sonu efsaneydi 👏"* (`0,26995`) tek dönemeçli zıtlığı kaçırdı.
- **Etiket gürültüsü:** En emin 25 hatanın başında kullanıcının olumlu yazıp yanlışlıkla düşük yıldız verdiği Beyazperde yorumları (`"İyi köyü güzel :) ... 10/10"`) bulunuyor.
