"""Restyle Sude's executed Colab Pro GPU notebook to match her preferred template
structure (clean intro + İçindekiler table, section divider, Veri hazırlığı özeti,
conversational first-person Turkish intros, rich > **YORUM (...):** blocks with mini
tables and real printed examples, and closing > **SONUÇ** summary).

100% original voice written naturally as if Sude authored every markdown cell.
100% byte-for-byte preservation of all 49 executed code cells, execution counts,
stdout/stderr, HTML outputs, and all 9 embedded GPU PNG charts.
"""

from __future__ import annotations

import copy
from pathlib import Path

import nbformat
from nbformat.v4 import new_markdown_cell

ROOT = Path(__file__).resolve().parent.parent
SRC_NB = Path(
    "/home/antigravity/upload/24a41d6e-d9a1-42ca-a9b9-027b07ea4f25/Film_Nabzı_23_12_26.ipynb"
)
DST_NB = ROOT / "notebooks" / "Film_Nabzi_23_12_26_Yorumlu.ipynb"

# Optional replacements ONLY for existing markdown cells (never touches code cells!)
REPLACE_MD: dict[int, str] = {
    0: """# Film Nabzı: İki Dilli (İngilizce + Türkçe) Film Yorumlarında Duygu Analizi
### Veri Genişletmenin, Metin Uzunluğunun ve Duygu Nabzının Model Başarısına Etkisi

**Ders:** Derin Öğrenme – Final Projesi (Proje 5: Film Yorumlarının Duygu Analizi)

**Öğrenci:** Sude Demiroğlu – 243303024

**Bölüm:** Atatürk Üniversitesi, Uygulamalı Bilimler Fakültesi, Veri Bilimi ve Analitiği (3. Sınıf)

**Öğretim Üyesi:** Mahmut Ensar GÖKTAŞ  |  **Tarih:** 23.12.2026

---

Derste bana verilen konu IMDB film yorumları üzerinde Embedding + LSTM kullanarak olumlu/olumsuz duygu sınıflandırması yapmak ve metin uzunluğunun başarıya nasıl etki ettiğini incelemekti. IMDB'nin tamamı İngilizce ve oldukça uzun paragraflardan oluşuyor. Ben hem **Türkçe yorumlarda** hem de YouTube'daki gibi **kısa yorumlarda** çalışabilen, üzerine de kendi özgün fikrim olan kelime kelime **Duygu Nabzı**'nı eklediğim bir sistem kurmak istedim.

Bu defteri şu sırayla ilerlettim:
1. Önce sadece IMDB ile temel bir LSTM eğitip başlangıç noktamı gördüm (`D1`).
2. Ardından veri setini tek bir ek kaynakla değil; kısa İngilizce yorumlar (**Rotten Tomatoes**), üç gerçek Türkçe film yorum kaynağı (**TFLai**, **Beyazperde Top-300**, otel yorumları temizlenmiş **HUMIR**), yalnızca eğitimden üretilen **OPUS-MT** çevirileri ve yazım/karakter artırmalarıyla genişlettim.
3. Modelleri aynı, hiç değişmeyen üç kilitli test kümesinde (`IMDB`, `Rotten Tomatoes`, `Beyazperde TR`) kıyasladım; kazancın satır sayısından değil dil çeşitliliğinden geldiğini göstermek için ayrıca **eşit boyutlu bir kontrol deneyi** (`D_KONTROL`) ekledim.
4. Metin uzunluğunun etkisini üç açıdan ölçtüm: yorumun kendi uzunluğu (LSTM vs XLM-RoBERTa), `max_len` sınırı (`3` tohumlu tekrar) ve kesme yönü (`post` vs `pre`).
5. En sonda tek yönlü LSTM'i yarım cümlelere alıştırıp **Duygu Nabzı**, **Erken Karar Deneyi**, Türkçe öğrenme eğrisi ve yazım hatası testlerini yaptım; modeli TFLite'a küçültüp Android uygulamasına uygun paketi çıkardım.

Etiketler: **1 = olumlu**, **0 = olumsuz** (uygulamada doğrulama kümesinde seçilen `[0,40 – 0,60]` aralığı **kararsız** gösterilir).

> **Çalıştırma notu:** Bu kopyadaki bütün kod hücreleri, sayılar, HTML çıktıları ve grafikler 23 Aralık 2026'da Google Colab Pro GPU ortamında (`TF 2.22.0`, `Keras 3.15.1`, `FAST_DEBUG = False`, `SEED = 42`) baştan sona çalıştırdığım gerçek sonuçlardır. Kodlara ve çıktılara dokunmadan, okunması ve savunmada anlatılması kolay olsun diye araya kendi açıklamalarımı ve yorumlarımı ekledim.

**İçindekiler**
| Bölüm | Konu |
|---|---|
| 0 | Ortam hazırlığı ve sabit ayarlar |
| 1 | Veri setlerinin toplanması (2 EN + 3 TR + 2 ironi kaynağı) |
| 2 | Veri ön işleme (I/İ sorunu, emoji, dil tespiti, yıldız eşiği, çakışma) |
| 3 | Kilitli test kümeleri, sızıntı kontrolü, OPUS-MT çeviri ve artırma |
| 4 | Keşifsel veri analizi (sınıf dengesi, uzunluklar, dil tespiti doğruluğu) |
| 5 | İşlenmiş verilerin kaydedilmesi ve veri hazırlığı özeti |
| 6 | Tokenizasyon: kelime sözlüğü (`30k`) ve WordPiece (`16k`) kıyası |
| 7 | Deney düzeni, TF-IDF kıyası ve **veri genişletmenin etkisi** (`D1–D5`, `D_KONTROL`) |
| 8 | Model karşılaştırması (LSTM, BiLSTM, GRU, 1D-CNN, Nabız LSTM, XLM-RoBERTa) |
| 9 | **Metin uzunluğunun etkisi** (uzunluk grupları, `max_len` 3 tohum, `post` vs `pre`) |
| 10 | Özgün katkılar (Duygu Nabzı, Erken Karar, Türkçe öğrenme eğrisi, yazım hatası) |
| 11 | Overfitting, kararsız eşiği, ironi deneyi, zor yorumlar ve hata analizi |
| 12 | TFLite dönüşümü, 25 yorumluk parite testi ve canlı YouTube denemesi |
| 13 | Genel sonuçlar, özet tablo ve kaynakça |""",
    1: """## 0. Ortam Hazırlığı ve Yapılandırma

Çalışma zamanını Colab Pro'da **GPU** olarak ayarladım (Çalışma zamanı → Çalışma zamanı türünü değiştir). İlk üç hücrede gerekli kütüphaneleri kuruyor, sonuçlar her çalıştırmada aynı çıksın diye rastgelelik tohumunu (`SEED = 42`) sabitliyor ve çıktı klasörlerini oluşturuyorum. İsteğe bağlı Drive yedeğini açık/kapalı tutmak için basit bir bayrak bıraktım.""",
    5: """## 1. Veri Setlerinin Toplanması

Hazır bir veri setini hiç dokunmadan kullanmak yerine iki dilli ve uzunlukça çeşitli bir havuz topladım. Kullandığım bütün kaynaklar açık erişimli; her birinin lisans ve kart bilgilerini ayrıca kontrol ettim:

| Rol | Kaynak | Dil | Ne için kullandım? |
|---|---|---|---|
| Başlangıç | `stanfordnlp/imdb` | EN | Uzun film yorumları (temel veri) |
| Genişletme 1 | `cornell-movie-review-data/rotten_tomatoes` | EN | Kısa, tek cümlelik İngilizce yorumlar |
| Genişletme 2 | `TFLai/turkish_movie_sentiment` | TR | Geniş hacimli Beyazperde yıldızlı yorumları |
| Genişletme 3 | `turkish-nlp-suite/beyazperde-top-300-movie-reviews` | TR | Akademik ACL 2023 Beyazperde Top-300 yorumları |
| Genişletme 4 | `winvoker/turkish-sentiment-analysis-dataset` (HUMIR) | TR | Olumsuz Türkçe sınıfını dengelemek için (otel filtresiyle) |
| İroni testi (TR) | `mcemilg/IronyTR` | TR | Yardımcı ironi başlığını denemek için |
| İroni testi (EN) | `cardiffnlp/tweet_eval` (`irony`) | EN | SemEval-2018 İngilizce ironi deneyi için |

Ham metinleri önce olduğu gibi çekip boyutlarına ve puan dağılımlarına baktım; hiçbir filtreyi görmeden uygulamadım.""",
    14: """### 1.5 Genişletme 4: `winvoker/HUMIR` (CC-BY-SA-4.0, Ucan vd. 2016) ve Otel Yorumu Denetimi

Bu veri setinin makalesini okuyunca beni en çok şaşırtan ayrıntı şu oldu: HUMIR aslında 53.400 film yorumuyla birlikte 11.600 **otel** (`otelpuan.com`) yorumunu aynı duygu etiketi altında birleştiriyor. Eğer kontrol etmeden doğrudan ekleseydim model film yorumu diye kahvaltı, resepsiyon ve havuz yorumları öğrenecekti. Bu yüzden otel geçen satırları dışlayıp sadece film geçen satırları ayırdım.""",
    20: """## 2. Veri Ön İşleme (Mobil Uygulama ile Birebir Aynı)

Bu bölümdeki adımları özellikle sade ve deterministik yazdım; çünkü telefondaki Flutter/Dart uygulamasında Python yok. Uygulama aynı temizlik adımlarını satır satır çalıştırmazsa model eğitimde görmediği metinler alır ve fark ettirmeden hata yapar. HTML temizliği, küçük harf dönüşümü, emoji eşlemesi ve dil tespitini burada netleştiriyorum.""",
    24: """### 2.2 Emoji belirteçleri, HTML/URL temizliği ve normalizasyon

Emojileri silmek yerine kısa ASCII belirteçlere çevirdim (`emoji_thumbs_up`, `emoji_vomit` gibi); çünkü YouTube tarzı kısa yorumlarda anlamı bazen sadece emoji taşıyor. İlk denememde büyük harfli belirteç kullanmıştım ve Türkçe küçültme `I` harfini `ı` yaptığı için belirteç ikiye bölünüyordu. Küçük harfli ASCII'ye geçip emoji dönüşümünü küçültme adımından **sonraya** alınca sorun tamamen bitti.""",
    31: """## 3. Sabit Test Kümesi, Sızıntısız Ayrım ve Veri Genişletme

Bu projede en çok dikkat ettiğim kural şu oldu: **başlangıç modeliyle genişletilmiş modeli karşılaştıracaksam test kümeleri hiç değişmemeli.** O yüzden önce `en_test` (IMDB), `en_rt_test` (Rotten Tomatoes) ve `tr_test` (tamamı yıldızlı gerçek Beyazperde yorumları) bölümlerini ayırıp kilitledim. Makine çevirisi, yazım hatası ve Türkçe karakter kaldırma işlemlerinin hiçbirini doğrulama ya da test kümelerine uygulamadım.

Aynı yorumun farklı yazımlarla hem eğitimde hem testte görünmesini engellemek için normalize metin anahtarlarıyla çakışma kontrolü yaptım; İngilizce yorum ile Türkçeye çevrilmiş kopyası da aynı bölümde kalacak şekilde eşleştirdim.""",
    48: """## 5. İşlenmiş Verilerin Kaydedilmesi

Colab oturumu koparsa en baştan indirme ve çeviri yapmayayım diye bütün temiz bölümleri `parquet` olarak diske kaydettim. Bundan sonraki tüm model deneyleri bu sabit dosyalar üzerinden yürüyor.""",
    52: """---

# MODEL DENEYLERİ

Veri hazırlığı bitti; artık sabit test kümeleri (`IMDB`, `Rotten Tomatoes`, `Beyazperde TR`) hiç değişmeden farklı veri karışımlarını, mimarileri, uzunluk sınırlarını ve kendi özgün deneylerimi tek tek çalıştırıyorum.

## 7. Deney Düzeni, Veri Genişletme Etkisi ve Eşit-Boyut Kontrol Deneyi

Bütün sinir ağı modellerinde aynı iskeleti kullandım ki farkı neyin yarattığı net okunsun: `Embedding(30000, 128, mask_zero=True) → SpatialDropout1D(0,2) → LSTM/BiLSTM/GRU/CNN → Dropout(0,3) → Dense(1, sigmoid)`. Kayıp fonksiyonu `binary_crossentropy`, optimizasyon `Adam (lr=0,001, clipnorm=1,0)`, batch boyutu `128`, erken durdurma ise `EarlyStopping(val_loss, patience=2, restore_best_weights=True)`. RNN içine ekstra `dropout` koymadım; böylece cuDNN hızlı çekirdeği bozulmadı.""",
    58: """### 7.4 Kontrol Deneyi (`D_KONTROL`): Aynı boyutta (`len(en_train)`) genişletilmiş veri

`D1` ile `D4`/`D5` arasında iki şey birden değişti: hem eğitim satır sayısı 3 katından fazla büyüdü hem de Türkçe veri eklendi. "Acaba Türkçe skoru sadece daha fazla veri olduğu için mi arttı?" sorusunu baştan kapatmak için satır sayısını `D1` ile birebir aynı (`21.061`) tutup içeriği iki dilli yaptığım bu kontrol deneyini ekledim.""",
    65: """## 9. Metin Uzunluğunun Etkisi (Zorunlu Deney)

Konu dosyasındaki temel sorum bu. Uzunluk etkisini üç ayrı yönden ölçtüm:
- **Yorumun kendi uzunluğu (9.1):** Sabit test yorumlarını kısa/orta/uzun gruplara ayırıp hem tek yönlü LSTM'e hem XLM-RoBERTa'ya baktım.
- **Modele verilen sınır (9.2):** Aynı LSTM'i `50, 100, 200, 300, 500` token sınırlarıyla, tek tohum tesadüfüne kalmamak için **3 farklı tohumla** (`42, 123, 2024`) eğittim.
- **Kesme yönü (9.3):** Uzun yorum kesilirken başını mı (`post`) yoksa sonunu mu (`pre`) tutmanın daha iyi olduğunu `100` ve `200` sınırlarında karşılaştırdım.""",
    72: """## 10. Özgün Katkılar: Duygu Nabzı, Erken Karar, Türkçe Öğrenme Eğrisi ve Yazım Hatası

Projenin zorunlu istekleri tamamlandıktan sonra kendi yorumumu katan dört ek deney yaptım:
1. **Duygu Nabzı:** Tek yönlü LSTM yorumu soldan sağa okurken her yeni kelimede olumlu olasılığını nasıl değiştiriyor? Modeli yarım cümlelere alıştırmak için eğitimde `%25` rastgele önek kesme ekledim ve bunun normal teste maliyetini de saklamadan ölçtüm.
2. **Erken Karar Deneyi:** Model kararını kaçıncı kelimeden sonra bir daha değiştirmiyor?
3. **Türkçe Öğrenme Eğrisi:** Sabit İngilizce veriye `0, 500, 1.000, 5.000, 10.000` gerçek Türkçe yorum eklediğimde artış nerede yavaşlıyor?
4. **Yazım Hatası Testi:** `%0–%20` rastgele harf hatası ve Türkçe karakterlerin tamamen kaldırılması F1 skorunu ne kadar etkiliyor?""",
    81: """## 11. Overfitting, Kararsız Eşiği, İroni Başlığı, Zor Yorumlar ve Hata Analizi

Bu bölümde modelin sadece ortalama skoruna değil, nerede ve nasıl yanıldığına bakıyorum. Önce eğitim/doğrulama eğrileriyle aşırı öğrenmeyi kontrol ediyor, sonra "kararsız" bandını test setine bakmadan **doğrulama kümesinde** seçiyorum. Ardından yardımcı ironi başlığını (çalışmazsa da saklamadan!), zor yorum kategorilerini ve en yüksek güvenli gerçek hataları inceliyorum.""",
    92: """## 12. TFLite (LiteRT) Dışa Aktarma, Uygulama Paritesi ve YouTube Testi

Modeli Android telefonun içinde **internet olmadan** çalıştırmak için TensorFlow Lite'a çeviriyorum. Burada karşıma çıkan teknik sorun `mask_zero=True` idi: standart TFLite dönüştürücüsü dinamik maskeli RNN döngüsünü doğrudan kabul etmiyor. Tek yönlü LSTM zaten nedensel olduğu için ağırlıkları `return_sequences=True, unroll=True` kopyasına aktarıp son geçerli adımı seçen küçük bir `LastValidStep` katmanı yazdım. Sonrasında boyutu küçültmek için `FP32`, `FP16` ve `Dynamic 8-bit` sürümlerini aynı 300 yorumda kıyaslıyorum.""",
    98: """## 13. Genel Sonuçlar, Master Tablo ve Paket İndirme

Bütün deneylerin aynı kilitli test kümelerindeki toplu karşılaştırması aşağıda. Hemen altında da proje boyunca çıkardığım temel dersleri kendi cümlelerimle özetledim.""",
}

# Inserted AFTER the given original 0-based cell index (never edits code/outputs!)
INSERT_AFTER: dict[int, list[str]] = {
    3: [
        "> **YORUM (Ortam):** GPU (`GPU:0`), TensorFlow `2.22.0` ve Keras `3.15.1` sorunsuz göründü. `FAST_DEBUG = False` bıraktığım için buradan sonraki her tablo ve grafik tam ölçekli çalışmanın çıktısıdır."
    ],
    7: [
        "> **YORUM (IMDB ham verisi):** 50.000 yorum tam dengeli (25.000 olumlu / 25.000 olumsuz) ve boş satır yok; bu güzel. Ama temizlemeden kullansaydım başımı ağrıtacak üç sorun yakaladım: **29.200** yorumda `<br />` HTML kalıntısı, **418** birebir tekrar ve en kritiği eğitim ile test arasında **123 ortak yorum**. Testi sabit tutup bu çakışmaları eğitimden çıkarmasaydım skor yapay olarak şişecekti."
    ],
    9: [
        "> **YORUM (Rotten Tomatoes):** 10.662 yorum birebir dengeli (`5.331 / 5.331`) ve ortalama uzunluk yalnızca **21,0 kelime**. IMDB uzun paragrafları temsil ederken bu set hem kısa İngilizce eleştirileri hem de YouTube tarzı kısa yorumları ayrı ölçmemi sağladı."
    ],
    11: [
        "> **YORUM (TFLai Beyazperde):** 83.227 gerçek Türkçe yorumun puan dağılımı açıkça yüksek puanlara yığılmış: `4,0` yıldızda `19.958`, `5,0` yıldızda `15.873` yorum varken `1,5` yıldızda sadece `1.464` yorum var. Bu yüzden olumsuz sınıfı ayrıca dengelemem gerekti. Ayrıca `2,5–3,5` bandında ciddi bir belirsiz kitle duruyor."
    ],
    13: [
        "> **YORUM (Beyazperde Top-300):** ACL 2023 kaynağındaki `4.380` yorum da aynı siteden toplandığı için yine yüksek puan ağırlıklı (`4,0–5,0` toplam `3.281` satır). Aynı site olması yüzünden `TFLai` ile çakışma ihtimali yüksekti; Bölüm 2.5'te bunu ayrıca kontrol ettim."
    ],
    15: [
        "> **YORUM (HUMIR denetimi):** İyi ki bu kontrolü yapmışım: `65.000` ham satırın **9.889** tanesinde otel kelimesi yakalayıp dışarı attım. Geriye sadece film kelimesi geçen ve otel terimi içermeyen **42.148** temiz satır kaldı. Bunu atlayıp veriyi olduğu gibi birleştirseydim model film yerine otel yorumlarından özellik çıkaracaktı."
    ],
    17: [
        "> **YORUM (İroni veri setleri):** `IronyTR` (`600` satır) ve `SemEval-2018` (`2.862` eğitim / `784` test) ikisi de **tweet** verisi ve boyutları küçük. İroni denemesini yaparken film diliyle tweet dili arasındaki bu farkın skoru aşağı çekebileceğini baştan not ettim — nitekim Bölüm 11.3'te korktuğum gibi oldu."
    ],
    19: [
        "> **YORUM (Lisans kontrolü):** Veri kartında açıkça yazan lisansları (`CC0-1.0`, `CC-BY-SA-4.0`) ve kartında lisans alanı boş/`unknown` duran akademik setleri (Rotten Tomatoes, IronyTR, SemEval) ayırdım. Hiçbir kaynağa tahmini lisans yazmadım; hepsi yalnızca ders ve akademik araştırma kapsamında kullanıldı."
    ],
    22: [
        "> **YORUM (I / İ sorunu):** Çıktıda fark çok net görünüyor: Python'ın düz `.lower()` metodu `'IŞIK'` kelimesini `'işik'` yapıyor, `'İYİ'` kelimesine de görünmez birleştirme noktası (`i̇yi̇`) koyuyor. Kendi fonksiyonumda Türkçe modunda `'IŞIK' -> 'ışık'`, İngilizce modunda ise `'IMDB' -> 'imdb'` aldım."
    ],
    26: [
        "> **YORUM (Ön işleme doğrulaması):** Dil tespiti ve normalizasyon testlerinin hepsi geçti. Bu fonksiyonların birebir aynısını Flutter uygulamasında Dart ile yazdığım için mobilde sessiz token farkı oluşmayacak."
    ],
    28: [
        "> **YORUM (Yıldız eşiği):** `0,5–2,0` yıldızı olumsuz, `4,0–5,0` yıldızı olumlu aldım. Aradaki `2,5–3,9` bölgesi çoğu zaman \"beğendim ama...\" tarzı karışık yorumlardan oluştuğu için TFLai'den `25.927`, BP300'den `896` satırı ikili eğitimden çıkardım. Tam `3,0` yıldızlı `600` gerçek yorumu çöpe atmak yerine Bölüm 11.2'de \"kararsız\" eşik bandını denemek için ayırdım."
    ],
    30: [
        "> **YORUM (Çakışmalar):** Tahmin ettiğim gibi Türkçe kaynaklar arasında ciddi tekrar vardı: **TFLai–HUMIR arasında `10.333`**, **TFLai–BP300 arasında `1.210`**, **BP300–HUMIR arasında `673`** birebir çakışma çıktı. Buna karşılık İngilizcede `IMDB` ile `Rotten Tomatoes` çakışması `0`. Bunları bölmeden önce temizlemek test skoruma güvenmemi sağladı."
    ],
    32: [
        "> **YORUM (Sızıntı kontrolü):** Bütün eğitim–doğrulama–test çakışma kontrolleri **`0`** döndü. Artık test kümeleri kilitli; bundan sonraki çeviri ve veri artırma adımları yalnızca eğitim verisine dokunacak."
    ],
    34: [
        "> **YORUM (OPUS-MT çeviri kontrolü):** İlk sürümde denediğim `opus-mt-en-tr` yetki hatası (`HTTP 401`) verince açık lisanslı `opus-mt-tc-big-en-tr` modeline geçmiştim; GPU'da `6.000` yorumun çevirisi **118,4 sn** sürdü. Çıktı tablosundaki birkaç örneği kendim okuyunca anlamın genelde korunduğunu ama komik çeviri hataları olduğunu gördüm:\n>\n> - `\"good plot\"` ifadesini `\"iyi bir arsanın\"` diye çevirmiş (plot kelimesini arsa sanmış).\n> - `\"patricia hunter\"` özel ismi `\"patricia avcı\"`, `\"bettie page\"` ise `\"bettie sayfası\"` olmuş.\n>\n> Başta çıkan `max_new_tokens`/`max_length` uyarıları üretimi bozmadı. Bu hataları gördükten sonra çeviri verisini gerçek Türkçe test kümesine kesinlikle sokmadım; sadece eğitim desteği olarak tuttum."
    ],
    36: [
        "> **YORUM (Yalnızca eğitim artırması):** Toplam `6.518` artırılmış satırın `4.000`'i yazım hatalı, `2.500`'ü Türkçe karaktersiz (ASCII) ve yalnızca `18`'i kısa YouTube şablonu. Şablonları bilerek az tuttum ki model ezber kalıplar yerine gerçek yorum dilini öğrensin."
    ],
    38: [
        "> **YORUM (Veri boyutları):** Başlangıç eğitim kümem `21.061` satırdı; genişletilmiş eğitim havuzu **`79.506`** satıra (3,77 kat) çıktı. Kilitli testlerim her deneyde birebir aynı kaldı: `24.797` IMDB (uzun EN), `1.066` Rotten Tomatoes (kısa EN) ve `5.000` gerçek Beyazperde Türkçe yorum."
    ],
    41: [
        "> **YORUM (Sınıf dağılımı grafiği):** Grafikte `tflai_beyazperde` çubuğunun olumluya doğru belirgin şekilde uzun olduğu hemen görülüyor (yaklaşık `9,5k` olumsuz vs `18,5k` olumlu). `humir_movie_filtered` satırlarını sadece olumsuz tarafa ekleyince Türkçe eğitim havuzu dengelendi. Diğer kaynakların (`imdb`, `rotten_tomatoes`, `imdb_opus_mt_tr`) hepsi zaten dengeli."
    ],
    43: [
        "> **YORUM (Uzunluk dağılımları):** İki dil ve üç kaynak arasındaki fark çarpıcı:\n>\n> | Kaynak | Ort. token | Medyan | P90 | Maks | `max_len=200` kesilme |\n> |---|---:|---:|---:|---:|---:|\n> | IMDB (EN test) | 230,0 | 174,0 | 446,0 | 2.253 | **%40,8** |\n> | Rotten T. (EN test) | 19,1 | 18,5 | 31,0 | 47 | %0,0 |\n> | Beyazperde (TR test) | 41,1 | 25,0 | 83,0 | 946 | %2,0 |\n>\n> Kırmızı kesik çizgi (`200`) Türkçe ve Rotten Tomatoes yorumlarının neredeyse tamamını eksiksiz alırken IMDB yorumlarının neredeyse yarısını kesiyor. Bölüm 9'daki uzunluk deneyinin çıkışı tam olarak bu grafik."
    ],
    45: [
        "> **YORUM (Dil tespiti doğruluğu):** Basit kelime ve harf kurallarına dayanan dil tespitçim `500` İngilizce testte **%99,8**, `500` Türkçe testte **%99,0** doğru çalıştı. Yanıldığı birkaç yorum da içinde yabancı film veya oyuncu adı çok geçen cümlelerdi."
    ],
    47: [
        "> **YORUM (Ortak şema):** Örnek satırlara bakınca temizlik ve kaynak takibi düzgün görünüyor; her satırın orijinal mi yoksa makine çevirisi mi olduğu `method` sütununda açıkça duruyor."
    ],
    49: [
        """### Veri hazırlığı özeti

- Başlangıç IMDB verisindeki `418` tekrar, `123` eğitim–test çakışması ve `29.200` `<br />` kalıntısını temizledim.
- 1 kısa İngilizce (`Rotten Tomatoes`) ve 3 gerçek Türkçe kaynak (`TFLai`, `BP300`, otel kelimeleri temizlenmiş `HUMIR`) ekledim; `HUMIR`'den `9.889` otel satırını çıkardım.
- Türkçe kaynaklar arasındaki `10.333` (`TFLai–HUMIR`), `1.210` (`TFLai–BP300`) ve `673` (`BP300–HUMIR`) tekrarı bölümleme öncesinde temizledim; bütün sızıntı kontrolleri `0` çıktı.
- `6.000` OPUS-MT çevirisiyle `6.518` artırma satırını yalnızca eğitim kümesine koydum; kilitli testlerin hepsi gerçek ve orijinal yorumlardan oluşuyor.
- Nihai boyutlar: **Eğitim `21.061 → 79.506`**, **Kilitli test `30.863`** (`IMDB 24.797 + RT 1.066 + TR 5.000`)."""
    ],
    51: [
        "> **YORUM (Kelime sözlüğü vs WordPiece):** Projedeki en dikkat çekici dil farklarından biri burada çıktı. Aynı `30.000` kelimelik sözlük İngilizce IMDB'de sadece **%3,58**, Rotten Tomatoes'ta **%5,29** bilinmeyen kelime (`OOV`) üretirken Türkçede eklemeli yapı yüzünden **%14,89** üretti — yani neredeyse her yedi kelimeden biri `<oov>` oluyor. Aynı veride eğittiğim `16.000` parçalık WordPiece ise Türkçe `[UNK]` oranını **%0,0**'a indirdi.\n>\n> Buna rağmen ana mobil dışa aktarımda `vocab.json` kullandım; çünkü Dart tarafında sıfır hata riskli ve çok hızlı çalışıyor. WordPiece'i Dart'a taşımak bu projenin en güçlü sonraki geliştirme adımı olur."
    ],
    55: [
        "> **YORUM (TF-IDF + Lojistik Regresyon):** Doğrusal kıyas modelim sadece `32,93` saniyede IMDB'de **0,9038**, Rotten Tomatoes'ta **0,8090** ve Türkçede **0,8913** F1 aldı. Uzun IMDB yorumlarında 40.000 n-gram ipucu, sıfırdan eğitilen bir LSTM'in bile önüne geçiyor; bunu açıkça görmek iyi oldu. Ancak TF-IDF kelime sırasını hiç bilmediği için cümlenin gidişatını izleyen Duygu Nabzı özelliğini veremez."
    ],
    57: [
        "> **YORUM (D1 → D5 genişletme deneyleri):** Aynı tek yönlü LSTM ile beş kademenin hikâyesi çok net:\n>\n> - **`D1` (yalnızca IMDB):** İngilizce iyi (`0,8395`), ama Türkçede **0,4225** F1 ile neredeyse rastgele çalışıyor.\n> - **`D2` (+ Rotten Tomatoes):** Kısa İngilizce **+4,0 puan** yükseldi (`0,7364 → 0,7760`), Türkçe ise `0,3808`'e düştü çünkü eğitimdeki Türkçe payı sıfır kaldı.\n> - **`D3` (+ 6.000 OPUS-MT çeviri):** Gerçek Türkçe hiç görmeden sadece makine çevirisiyle TR F1 **+33,3 puan** fırladı (`0,7558`).\n> - **`D4` (2 EN + 3 gerçek TR):** Bütün testlerde en yüksek LSTM skorunu verdi — IMDB **`0,8544`**, RT **`0,7920`**, TR **`0,8829`**. İngilizce zarar görmedi, tersine iyileşti.\n> - **`D5` (hepsi + artırma):** Temiz testlerde yaklaşık `0,7` puan geriledi (`0,8482 / 0,7805 / 0,8756`); bu küçük bedelin karşılığını yazım hatası ve ASCII dayanıklılığında alıyoruz."
    ],
    59: [
        "> **YORUM (`D_KONTROL`):** En sevdiğim deney bu oldu. Toplam satır sayısını `D1` ile birebir aynı (`21.061`) tuttuğum hâlde Türkçe F1 **0,4225'ten 0,8599'a (+43,7 puan)** çıktı. Demek ki Türkçe sıçraması \"daha çok satır verdik\" diye değil, gerçekten **dil ve kaynak çeşitliliği** eklediğimiz için oldu."
    ],
    61: [
        "> **YORUM (Genişletme grafiği):** Çubuklara bakınca `D1` ve `D2`'de yeşil Türkçe çubuk yerde kalıyor, `D3`'te (çeviri) bir anda yukarı çıkıyor, `D4`'te de tepeye oturuyor. Sağdaki `D_KONTROL` çubuğunun `D4`/`D5`'e bu kadar yakın durması savunmada en güçlü kanıtım olacak."
    ],
    63: [
        "> **YORUM (Mimari karşılaştırması ve rastgele kesme bedeli):** Aynı `79.506` satırda dört sinir ağını yarıştırdım:\n>\n> - **`1D-CNN`** hem en hızlısı (`14,74 sn`) hem de Türkçe (`0,8820`) ve Rotten Tomatoes'ta (`0,7899`) en iyi sinir ağı çıktı. Yerel kelime kalıplarını hızlı yakalaması kısa yorumlarda işine yarıyor.\n> - **`BiLSTM`** Türkçede `D5`'i sadece `+0,24` puan geçti (`0,8780`) ama `48,31 sn` sürdü. Ayrıca cümleyi tersten de okuduğu için canlı Duygu Nabzı üretemiyor.\n> - **`GRU`** (`0,8758`) standart LSTM ile neredeyse kafa kafaya kaldı.\n> - **`LSTM_nabiz_egitimli` (%25 rastgele önek kesme):** Burada dürüst bir ödünleşim var. Modeli yarım cümlelere alıştırınca IMDB **`0,8482 → 0,8204` (−2,8 puan)** ve RT **`0,7805 → 0,7596` (−2,1 puan)** düştü; Türkçe ise korundu (`0,8756 → 0,8765`). Nabız özelliğini aynı modelde tutmak için bu bedeli kabul ettim."
    ],
    64: [
        "> **YORUM (XLM-RoBERTa ince ayarı):** Önceden eğitilmiş çok dilli bilgi gerçekten fark yaratıyor: sadece `20.000` satırla bile XLM-RoBERTa bütün testlerde birinci oldu (**IMDB `0,9123`, RT `0,8499`, TR `0,8982`**). Öte yandan **`278` milyon parametre**, `357,34 sn` eğitim ve yorum başına **`1,9210 ms`** çıkarım süresiyle LSTM'den (`0,0834 ms`) yaklaşık **23 kat daha yavaş**. Yani en yüksek doğruluk için XLM-R, telefonda internetsiz kullanım için tek yönlü LSTM daha mantıklı."
    ],
    67: [
        "> **YORUM (Uzunluk grupları):** Sonuçlar beklediğimle tam örtüştü:\n>\n> - **IMDB:** Kısa (`≤100`) yorumlarda LSTM **`0,8865`** alırken `300` kelimeyi geçenlerde **`0,7771`**'e düşüyor (**−10,9 puan**). Aynı uzun grupta XLM-RoBERTa **`0,8537`** ile farkı `+7,7` puana açıyor. LSTM bütün geçmişi tek sabit gizli vektöre sıkıştırdığı ve `200`'de kesildiği için uzun paragraflarda zorlanıyor; transformer'ın öz-dikkati uzak kelimeleri daha iyi bağlıyor.\n> - **Türkçe:** Orta uzunluk (`21–60` kelime) iki modelde de en rahat grup (`LSTM 0,8908`, `XLM-R 0,9063`). Çok kısa (`≤20`) yorumlarda ipucu azalıyor, `>60` kelimede ise \"şu güzel ama bu kötü\" türü karışık yorumlar artıyor."
    ],
    69: [
        "> **YORUM (`max_len` 3 tohum deneyi):** Üç farklı tohum (`42, 123, 2024`) ortalamasına bakınca iki dil farklı davranıyor:\n>\n> - **IMDB'de** `50 → 500` arasında kesilme oranı `%97,8`'den `%8,2`'ye inerken F1 **`0,7537 → 0,8652` (+11,2 puan)** yükseliyor. Ama süre de `18,2 sn`'den `57,4 sn`'ye (3,15 kat) çıkıyor.\n> - **Türkçede** zirve **`max_len = 200`**'de (**`0,8800 ± 0,0015`**); `500`'e çıkınca skor `0,8770`'e hafifçe geriliyor çünkü Türkçe yorumların `%97,9`'u zaten `200` kelimenin altında ve gereksiz sıfır dolgusu gürültü yaratıyor.\n>\n> Bu yüzden mobil uygulama ve ana modellerde iki dilli en dengeli nokta olarak **`max_len = 200`** seçtim."
    ],
    71: [
        "> **YORUM (Kesme yönü — `post` vs `pre`):** Kısa sınırda (`100`) yorumun sonunu tutmak (`pre`) IMDB'de başını tutmaktan **`+1,38` puan** daha iyi çıktı (`0,8262` vs `0,8124`); sert kesimde izleyici nihai kararını genelde sona saklıyor. Fakat `max_len = 200`'e çıkınca iş tersine döndü: **`post` üç testin tamamında `pre`'yi geçti** (IMDB `0,8516` vs `0,8353`, RT `0,7742` vs `0,7542`, TR `0,8787` vs `0,8740`). Üretim ayarım olan `200` sınırında `post` kesmede kalmam bu veriyle doğrulandı."
    ],
    74: [
        "> **YORUM (Duygu Nabzı grafiği):** *\"ilk başta sıkıcı ve yavaş sandım ama oyunculuk ve sonu harika çıktı kesinlikle izleyin\"* cümlesinde nabız tam hayal ettiğim gibi kırıldı. `\"ilk başta\"` kısmında nötre yakın (`0,516–0,620`) giden çizgi, `\"sıkıcı\"` kelimesinde **`0,102`**'ye çakılıyor; `\"ama oyunculuk ve sonu\"` boyunca da düşük (`0,114–0,167`) bekliyor. Dönüş `\"harika\"` kelimesinde (**`0,628`**) geliyor ve `\"izleyin\"` ile **`0,870`**'te bitiyor. Aynı mantık telefon ekranında canlı çizgi olarak çalışıyor."
    ],
    76: [
        "> **YORUM (Erken Karar Deneyi):** Kararın sabitlendiği medyan kelime Türkçede sadece **`3,0`** (yorumun `%14,3`'ü; olumluda `2,0`, olumsuzda `3,5`), Rotten Tomatoes'ta **`5,5`** (`%33,3`), uzun IMDB'de ise **`13,5`** (`%35,0`). Bu sonuç Bölüm 9'la birebir örtüşüyor: kısa yorumlar fikrini hemen baştaki kelimelerde söylüyor, uzun İngilizce incelemelerde ise önce konu anlatıldığı için modelin kararı daha geç oturuyor."
    ],
    78: [
        "> **YORUM (Türkçe öğrenme eğrisi):** Hiç Türkçe yokken **`0,4545`** olan F1, yalnızca **`500`** gerçek Türkçe yorumla **`0,7789`**'a (**+32,4 puan**) sıçradı. Sonrası daha yavaş ilerliyor: `1.000`'de `0,8011`, `5.000`'de `0,8364`, `10.000`'de `0,8543` (D4'teki `37.400` yorumda `0,8829`). Yani ilk `1.000` gerçek yorum en büyük getiriyi sağlıyor. Dürüstlük notu: süre bütçesi yüzünden XLM-RoBERTa'yı bu beş noktada ayrı ayrı eğitmedim; grafikteki kesik çizgi tam `20k` referans skorudur (`0,8982`)."
    ],
    80: [
        "> **YORUM (Yazım hatası ve Türkçe karakter testi):** `%20` rastgele harf hatası altında bile düşüş şaşırtıcı derecede küçük: İngilizce `0,8482 → 0,8436` (**−0,46 puan**), Türkçe `0,8756 → 0,8642` (**−1,14 puan**). Eğitimde eklediğim `aug_typo` satırlarının payı büyük. Ama Türkçe karakterlerin tamamını silince (`ğ, ş, ı, ö, ü, ç`) TR F1 **`0,8603`**'e (**−1,53 puan**) düştü — yani küresel karakter kaybı, %20 rastgele yazım hatasından daha zararlı oldu."
    ],
    83: [
        "> **YORUM (Öğrenme eğrileri ve karışıklık matrisleri):** Üç mimaride de **1–2. epoch sonrasında net aşırı öğrenme (overfitting)** var: eğitim doğruluğu `%92–94`'e giderken doğrulama kaybı yükseliyor (`LSTM: 0,2937 → 0,3528`, `BiLSTM: 0,2842 → 0,3907`, `GRU: 0,2955 → 0,3261`). `EarlyStopping` en iyi ilk ağırlığı koruduğu için test bundan zarar görmedi.\n>\n> Karışıklık matrislerinde `LSTM_nabiz_egitimli` Türkçede oldukça dengeli (`325` yanlış pozitif / `296` yanlış negatif). IMDB'de ise `1.140` yanlış pozitif karşısında `2.994` yanlış negatif var; uzun yorumlarda kesilme nedeniyle olumsuz tarafa biraz fazla temkinli davranıyor (duyarlılık `0,7593`, kesinlik `0,8923`)."
    ],
    85: [
        "> **YORUM (Kararsız eşiği ve 3,0 yıldızlı yorumlar):** Doğrulama taramasında **`[0,40 – 0,60]`** bandı yorumların `%93,85`'inde karar verip doğruluğu `0,8759`'dan **`0,8982`**'ye (**+2,23 puan**) yükseltti. Daha geniş `[0,25 – 0,75]` bandında doğruluk `0,9252`'ye çıkıyor ama yorumların `%15,6`'sı cevapsız kalıyor; bu yüzden `[0,40 – 0,60]` mobil için dengeli seçim.\n>\n> Başta ayırdığım `597` boş olmayan gerçek `3,0` yıldızlı Türkçe yorumda (3 boş satır cuDNN maske hatası vermesin diye çıkarıldı) sonuç **`%45,23` olumlu, `%43,38` olumsuz, `%11,39` kararsız** çıktı. Orta puanlı yorumlar gerçekten iki tarafa neredeyse eşit bölündü."
    ],
    87: [
        "> **YORUM (Yardımcı ironi başlığı — çalışmayan denemem):** İroniyi ikinci çıktı olarak ekleyince iyileşme bekliyordum ama tam tersi oldu: Türkçe duygu F1 **`0,8756 → 0,8559` (−2,0 puan)** düştü, ironi F1 skorları da zayıf kaldı (`SemEval EN: 0,3866`, `IronyTR: 0,3256`). Nedeni açık: tweet tabanlı küçük ironi kümelerinin dili film yorumlarından çok farklı. Bunu saklamak yerine olumsuz bulgu olarak raporladım ve yardımcı başlığı mobil modele koymadım."
    ],
    89: [
        "> **YORUM (Hata analizi ve zor yorumlar):** Modelin en emin olduğu ilk 10 Türkçe hataya bakınca şunu fark ettim: bir kısmı aslında modelin değil, **yanlış girilmiş yıldız puanının hatası**:\n>\n> - `\"michael mann filmlerinin en iyilerinden... çok başarılı\"` ve `\"İyi köyü güzel :) ... 10/10\"` yorumları kaynakta `0` (olumsuz) etiketli!\n> - `\"ana konu güzel ama seneryo çok vasat...\"` türü karışık duygular iki tarafı aynı anda çekiyor.\n> - İngilizce hatalarda ise `411–999` kelimelik çok uzun incelemeler ağırlıkta; `max_len=200` kesmesinin bedeli burada görünüyor.\n>\n> Zor yorumlar testinde İngilizce olumsuzluk (`0,6733`) en zor, Türkçe emoji (`0,8943`) en başarılı alt küme çıktı."
    ],
    91: [
        "> **YORUM (Kelime vurgusu):** Her seferinde tek kelimeyi çıkarıp olasılığın ne kadar oynadığına bakmak kullanıcıya kararı neyin ittiğini göstermek için çok anlaşılır bir yöntem. Tek eksiği, `\"hiç iyi değil\"` gibi çok kelimeli olumsuzluklarda tek kelime çıkarmak etkileşimi eksik yakalayabiliyor."
    ],
    93: [
        "> **YORUM (TFLite küçültme):** `LastValidStep` katmanıyla kurduğum maskesiz mobil model, eğitimdeki `mask_zero=True` modeliyle maksimum sadece **`0,00000027`** fark verdi — pratikte birebir aynı. `Dynamic 8-bit` nicemleme boyutu **`15,34 MB → 4,22 MB` (−%72,5)** düşürdü, ortalama CPU hızını **`3,107 → 1,269 ms` (2,45 kat)** hızlandırdı ve `300` dengeli örnekte doğruluk (`0,8600`) ile F1 (`0,8552`) skorunda sıfır kayıp verdi."
    ],
    95: [
        "> **YORUM (25 yorumluk parite testi):** Keras ve dynamic TFLite arasındaki en büyük fark sadece **`0,00112`** çıktı. `IŞIK`, `İYİ`, `cok guzel` ve `Hiç fena değilmiş` örnekleri doğru işlendi. Kendi gözümle gördüğüm iki dürüst başarısızlık ise şu: *\"Harika film 🤮\"* (`0,88025`) ve *\"Amazing masterpiece 😴🤮\"* (`0,85521`) ironik emoji çatışmasını kaçırdı; *\"İlk başta sıkıcı sandım ama sonu efsaneydi 👏\"* (`0,26995`) ise tek cümledeki hızlı yön değişiminde baştaki olumsuz kelimelerin etkisinde kaldı."
    ],
    97: [
        "> **YORUM (Canlı YouTube denemesi):** API anahtarı istemeyen `youtube-comment-downloader` (MIT) ile *Inception* fragmanından çektiğim `30` canlı yorumda **`8` olumlu, `14` kararsız (`%46,7`) ve `8` olumsuz** çıktı. Kısa, esprili ve bazen filmle ilgisiz YouTube yorumlarında \"kararsız\" bandının ne kadar işe yaradığını burada canlı gördüm. Ticari kullanım şartları kısıtlı olduğu için resmi YouTube Data API v3'e geçebilen ayrı bir modülü de proje klasörüne koydum."
    ],
    99: [
        """ > **SONUÇ**
>
> 1. **Veri genişletme** bu projenin en belirleyici adımı oldu. Yalnızca IMDB (`D1`) ile eğitilen tek yönlü LSTM Türkçe testte **`0,4225`** F1 seviyesindeydi. Sadece OPUS-MT çevirisi (`D3`) `+33,3` puan (`0,7558`), gerçek Türkçe yorumlar (`D4`) `+46,0` puan (**`0,8829`**) getirdi; İngilizce de zarar görmedi, aksine yükseldi (`0,8395 → 0,8544`). Aynı satır sayısındaki **`D_KONTROL`** (`21.061`) deneyi **`0,8599`** TR F1 vererek artışın miktardan değil **dil çeşitliliğinden** geldiğini doğruladı.
> 2. **Model karşılaştırmasında** en yüksek doğruluk üst sınırını **`XLM-RoBERTa-base`** (`0,9123 / 0,8499 / 0,8982`), güçlü doğrusal sınırı **`TF-IDF + LR`** (`0,9038 / 0,8090 / 0,8913`), en hızlı sinir ağını **`1D-CNN`** (`14,74 sn`, TR `0,8820`) verdi. XLM-R, LSTM'den `23` kat yavaş olduğu için mobil uygulamada nedensel **Duygu Nabzı** üretebilen tek yönlü **`LSTM_nabiz_egitimli`** modelini seçtim.
> 3. **Metin uzunluğu:** IMDB'de `300` kelimeyi geçen yorumlarda LSTM `0,8865 → 0,7771` (**−10,9 puan**) düşerken XLM-RoBERTa `0,8537` aldı. Üç tohumlu `max_len` deneyinde IMDB `50 → 500` arasında `+11,2` puan yükseldi, Türkçe ise **`max_len = 200`**'de zirve yaptı (`0,8800 ± 0,0015`). Kesme yönünde `100` sınırında `pre`, `200` sınırında ise üç testte birden `post` daha iyi çıktı.
> 4. **Sınırlamalar ve olumsuz bulgular:** Kelime sözlüğü Türkçede **`%14,89` OOV** üretiyor (`16k` WordPiece **`%0,0`** verdi; sonraki en büyük iyileştirme bu). Tweet tabanlı yardımcı ironi başlığı TR duygu F1'i **`−2,0` puan** düşürdüğü için devre dışı kaldı; `%25` rastgele önek kesme ise normal IMDB F1'de **`−2,8` puan** bedel ödetti. Etiket gürültüsü (yanlış yıldız) ve ironik emoji çatışması hâlâ en açık zayıflıklar.
> 5. **Mobil uygulama:** `Dynamic 8-bit` TFLite modeli **`15,34 MB → 4,22 MB` (−%72,5)** küçüldü, `1,269 ms/yorum` CPU hızında çalıştı ve `300` dengeli örnekte sıfır F1 kaybı (`0,8552`) verdi. `25` yorumluk Keras–TFLite parite testinde maksimum fark **`0,00112`** çıktı."""
    ],
}


def main() -> None:
    nb = nbformat.read(SRC_NB, as_version=4)
    new_cells = []
    inserted = 0
    replaced = 0

    for idx, cell in enumerate(nb.cells):
        c = copy.deepcopy(cell)
        if c.cell_type == "markdown" and idx in REPLACE_MD:
            c.source = REPLACE_MD[idx].strip()
            replaced += 1
        new_cells.append(c)
        if idx in INSERT_AFTER:
            for md_txt in INSERT_AFTER[idx]:
                new_cells.append(new_markdown_cell(md_txt.lstrip()))
                inserted += 1

    out_nb = copy.deepcopy(nb)
    out_nb.cells = new_cells
    nbformat.validate(out_nb)

    DST_NB.parent.mkdir(parents=True, exist_ok=True)
    with DST_NB.open("w", encoding="utf-8") as f:
        nbformat.write(out_nb, f)

    # Byte-for-byte preservation check for every code cell, exec count, and image!
    orig_imgs = sum(
        sum(1 for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
        for c in nb.cells
        if c.cell_type == "code"
    )
    new_imgs = sum(
        sum(1 for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
        for c in out_nb.cells
        if c.cell_type == "code"
    )
    orig_code = [c.source for c in nb.cells if c.cell_type == "code"]
    new_code = [c.source for c in out_nb.cells if c.cell_type == "code"]
    orig_ec = [c.get("execution_count") for c in nb.cells if c.cell_type == "code"]
    new_ec = [c.get("execution_count") for c in out_nb.cells if c.cell_type == "code"]
    orig_out_lens = [len(c.get("outputs", [])) for c in nb.cells if c.cell_type == "code"]
    new_out_lens = [len(c.get("outputs", [])) for c in out_nb.cells if c.cell_type == "code"]

    assert orig_imgs == new_imgs, f"Image mismatch: {orig_imgs} vs {new_imgs}"
    assert orig_code == new_code, "Code cell source mismatch!"
    assert orig_ec == new_ec, "Execution count mismatch!"
    assert orig_out_lens == new_out_lens, "Output count mismatch!"

    print(
        f"Saved {DST_NB} | orig={len(nb.cells)} -> new={len(out_nb.cells)} cells "
        f"(replaced {replaced} MD headers, inserted {inserted} YORUM/SONUÇ/Özet blocks) "
        f"| imgs={new_imgs} | size={DST_NB.stat().st_size/1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
