# FET311 Sayısal Görüntü İşleme — Proje 02 Raporu
## Uzamsal Frekans ve Çok Ölçekli Görüntüler (Spatial Frequency and Multiscale Images)

### 1. Yönerge Kaynağı
Hocanın `PROJECTS_IMAGE_PROCESSING_STUDENTS.docx` dosyası yerel çalışma ortamında ve yakın kullanıcı dizinlerinde bulunamamıştır. Bu rapor ve uygulama, görev yönergesinde verilen Proje 02 özeti esas alınarak hazırlanmıştır: görüntülerin birden çok ölçekte incelenmesi, çözünürlük düşerken ince ayrıntıların ve tekrar eden desenlerin değişimi, ölçeğin sonucu değiştirdiği bir örnek, Gauss/Laplasyen piramitleri, filtresiz/filtreli alt örnekleme karşılaştırması, çalışan demo, deney sonuçları ve kısa rapor. İsteğe bağlı Fourier karşılaştırması bu sürümde yer almamaktadır.

### 1.1 Araştırma Hipotezi

Tek piksellik dama tahtasında 2× alt örnekleme öncesinde 5×5 Gauss filtresi uygulandığında, dört örnekleme başlangıcı için ölçülen ortalama parlaklık değerlerinin aralığı (en büyük − en küçük), filtresiz alt örneklemeye göre daha küçük olacaktır.

---

### 2. Yöntem ve Deney Ayarları
Tüm işlemler 2B gri tonlu görüntüler üzerinde `float32` hassasiyetle gerçekleştirilmiştir (`processing.py`, `demo.py`). Hata ve gradyan ölçümleri taşma veya yuvarlama hatasını önlemek için `float64` ile hesaplanır.

- **Alt örnekleme (`downsample`)**: Önce isteğe bağlı olarak tam görüntüye 5×5 Gauss ön filtresi (`cv2.GaussianBlur`, `sigma=0`, `BORDER_REFLECT_101`) uygulanır; ardından `(row, col)` ∈ `{(0, 0), (0, 1), (1, 0), (1, 1)}` başlangıcından iki eksende ikişer piksel seçilir (`source[row::2, col::2]`).
- **Gauss ve Laplasyen piramitleri (`pyramids`, 5 seviye)**: Her adımda bir önceki seviye 5×5 Gauss filtresiyle alt örneklenir (`G_k`). Tek sayılı boyutlarda dilimleme nedeniyle yeni boyut `ceil(N / 2)` olur. Laplasyen katmanı `L_k = G_k - expand(G_{k+1}, G_k.shape)` olarak işaretli (`float32`) saklanır; `expand` işlevi `cv2.pyrUp(..., dstsize=(width, height))` kullanır. Son Laplasyen katmanı kaba taban görüntüdür (`L_4 = G_4`).
- **Yeniden oluşturma (`reconstruct`)**: `L_4`'ten başlayarak her adımda görüntü büyütülüp ilgili işaretli ayrıntı katmanı (`L_3 ... L_0`) eklenir.
- **Karşılaştırmalı kaba büyütme (`upsample_from_level`)**: Yalnızca `G_1` veya `G_4` seviyesinden ayrıntı katmanları eklenmeden `expand` ile özgün boyuta dönülür.
- **Ayrıntı ölçütü (`mean_abs_gradient`)**: Yatay ve dikey komşu piksel farklarının ortalama mutlak değeri: `0.5 * (mean(|dx|) + mean(|dy|))`.

**Kullanılan test görüntüleri:**
1. **Tek piksellik dama tahtası (`48×48`)**: Değerler `0` ve `255` (ortalama `127.5`, std `127.5`).
2. **Çok pikselli kareler (`24×88`)**: `4×4` bloklu dama deseni (`0` ve `255`).
3. **İnce yazı (`24×88`)**: Beyaz (`255`) zeminde `cv2.FONT_HERSHEY_SIMPLEX`, ölçek `0.6`, kalınlık `1` ile siyah `"FET 311"` metni.
4. **Tek sayılı çok tonlu desen (`63×65`, `multitone`)**: Düşük frekanslı sinüs/kosinüs dalgaları (`120 + 60·sin(x/5) + 40·cos(y/7)`) üzerine `(x + 2y) % 5 == 0` ince çapraz çizgilerin `0.05` çarpanıyla bindirildiği deterministik sentetik görüntü.
5. **Özgün prosedürel mimari/manzara sahnesi (`160×256`, `assets/sample_scene.png`)**: `demo.py::procedural_scene()` ile deterministik (`default_rng(311)`) olarak üretilen, paylaşım/telif kısıtı olmayan 8-bit gri tonlu test görselidir. Yumuşak gökyüzü gradyanı ve güneş diski (düşük frekans), dağ sırtı (orta frekans), 3×4 piksel periyotlu pencere panjuru ve 3 piksel periyotlu çapraz taramalı iki mimari cephe (yüksek frekans), ağaçlık doku ve dalgalı göl yansıması içerir. `assets/sample_scene.png` bulunmasa dahi `demo.py` sahneyi bellek içinde aynı şekilde üretir.

---

### 3. Ölçülen Sonuçlar ve Ayrı Yorumlar

Aşağıdaki sayısal değerler `outputs/metrics.json` çıktısından alınmıştır.

#### 3.1 Dama Tahtasındaki Parlaklık Değişimi (`48×48` → `24×24`)
Görsel kanıt: `outputs/comparison.png` (üst bölüm).

| Başlangıç `(satır, sütun)` | Özgün Ortalama | Doğrudan Ortalama | Doğrudan Sapma | 5×5 Gauss Ortalama | Gauss Sapma |
|---|---:|---:|---:|---:|---:|
| `(0, 0)` | 127.5 | 0.0 | -127.5 | 127.5 | 0.0 |
| `(0, 1)` | 127.5 | 255.0 | +127.5 | 127.5 | 0.0 |
| `(1, 0)` | 127.5 | 255.0 | +127.5 | 127.5 | 0.0 |
| `(1, 1)` | 127.5 | 0.0 | -127.5 | 127.5 | 0.0 |
| **Aralık (maks − min)** | — | **255.0** | — | **0.0** | — |

**Yorum:** Tek piksellik dama tahtası yatay ve dikey eksende Nyquist sınırındadır. Filtresiz alt örnekleme yalnızca tek fazı seçtiğinden çıktı tümüyle siyah (`0.0`) ya da tümüyle beyaz (`255.0`) çıkar; yalnızca 1 piksellik başlangıç kayması görüntünün ortalama parlaklığını `255.0` birim değiştirir. 5×5 Gauss ön filtresi bu yüksek frekanslı salınımı alt örneklemeden önce sönümlediği için dört başlangıcın tamamında ortalama `127.5` olarak korunur (`std = 0.0`, fark aralığı `0.0`). Ölçeğin ve örnekleme fazının sonucu kökten değiştirdiği en açık durum budur.

#### 3.2 İnce Ayrıntı Kaybı (Çok Pikselli Kareler, İnce Yazı ve Özgün Prosedürel Sahne)
Görsel kanıt: `outputs/comparison.png` (alt bölüm) ve `outputs/photo_comparison.png`.

| Görüntü | Özgün `std` / `grad` | Doğrudan `std` / `grad` | Gauss `std` / `grad` | Kontrast Aralığı (Doğr. / Gauss) | `ort. \|Doğr. − Gauss\|` | `grad` Oranı (Gauss/Doğr.) |
|---|---:|---:|---:|---:|---:|---:|
| `4×4` kareler (2×) | 127.50 / 58.49 | 127.50 / 120.22 | 65.03 / 71.20 | 255.0 / 255.0 | 71.22 | 0.592 |
| `"FET 311"` ince yazı (2×) | 69.64 / 19.37 | 73.72 / 33.79 | 46.01 / 20.31 | 255.0 / 180.78 | 20.37 | 0.601 |
| Prosedürel sahne `160×256` (2×) | 61.65 / 21.79 | 62.10 / 25.28 | 53.47 / 5.17 | 237.0 / 204.71 | 17.03 | 0.204 |
| Prosedürel sahne `160×256` (4×) | 61.65 / 21.79 | 62.65 / 19.85 | 52.69 / 4.74 | 231.0 / 189.77 | 19.73 | 0.239 |

Özgün sahnenin 2× dört başlangıç noktasındaki ortalama parlaklık aralığı Doğrudan için `4.03` (`125.24–129.27`), Gauss için `0.56` (`126.92–127.49`) düzeyindedir. Asıl çarpıcı fark yerel doku ve tekrar eden cephe desenlerindedir (`|Doğrudan 2× − Gauss 2×|` maks. fark `122.69`; mimari cephe `[48:112, 40:136]` kesitinde ort. fark `45.71`, maks. fark `122.69`). Doğrudan 4× alt örneklemede (`outputs/photo_comparison.png`, orta sıra) sol binanın panjur ızgarası düz koyu dikdörtgene çöker, sağ binanın çapraz taraması ise sahte kaba dama desenine (moiré/örtüşme) dönüşür.

**Yorum:** Gauss ön filtresinin hangi koşulda ince detayları yumuşattığı açıkça görülmektedir:
- Desen periyodu örnekleme aralığına sığmadığında (tek piksellik dama, 3 px çapraz tarama ve 3×4 px panjur) Gauss filtresi örtüşmeyi (aliasing) engellemek için yüksek frekanslı salınımı ortalar.
- Kenarlar keskin ve bloklar/çizgiler 1–4 piksel genişliğinde olduğunda (`4×4` kareler, `"FET 311"` yazısı, mimari cephe), 5×5 Gauss çekirdeği geçiş bölgelerini komşu piksellerle harmanlar. `"FET 311"` yazısında en koyu piksel `0.0`'dan `74.22`'ye yükselerek kontrast aralığını `255.0`'dan `180.78`'e (%29.1 azalma) düşürür; prosedürel sahnede 2× kontrast aralığı `237.0`'dan `204.71`'e iner.
- Doğrudan alt örneklemede gradyan değerinin özgünden yüksek görünmesi (`4×4` karelerde `58.49` → `120.22`, prosedürel sahnede 2× `21.79` → `25.28`), ayrıntının gerçekten arttığı değil aynı keskin geçişlerin daha az piksele sıkışması (ve ince dokuda örtüşme riskinin büyümesi) anlamına gelir. Buna karşılık Gauss ön filtresi gradyanı doğrudan alt örneklemeye göre `4×4`/yazıda `0.59–0.60`, yoğun tekrarlı prosedürel sahnede ise `0.20–0.24` katına indirerek kenarları ve ince dokuları yumuşatır.

#### 3.3 Piramitten Yeniden Oluşturma Hatası (5 Seviyeli Gauss/Laplasyen Piramitleri)
Görsel kanıt: `outputs/pyramids.png` ve `outputs/photo_comparison.png` (alt bölüm).

| Görüntü | Seviye Boyutları (`G0–G4`) | `L0` ort.`\|L\|` / maks. | Tam Rekonstrüksiyon `MAE` / maks. hata | Yalnızca `G1→G0` `MAE` | Yalnızca `G4→G0` `MAE` |
|---|---|---|---|---:|---:|
| Dama `48×48` | `48×48, 24×24, 12×12, 6×6, 3×3` | 127.50 / 127.50 | `0.00e+00` / `0.00e+00` | 127.50 | 127.50 |
| Çok tonlu `63×65` | `63×65, 32×33, 16×17, 8×9, 4×5` | 37.27 / 164.45 | `4.04e-07` / `7.63e-06` | 37.27 | 52.11 |
| Prosedürel sahne `160×256` | `160×256, 80×128, 40×64, 20×32, 10×16` | 18.68 / 138.50 | `0.00e+00` / `0.00e+00` | 18.68 | 26.07 |

**`63×65` çok tonlu desende Laplasyen ayrıntı enerjisi:**
- `L0 (63×65)`: `ort.|L| = 37.27`, `maks. = 164.45` (ince çapraz çizgiler burada tutulur).
- `L1 (32×33)`: `ort.|L| = 5.33`, `maks. = 21.78`.
- `L2 (16×17)`: `ort.|L| = 13.35`, `maks. = 37.58`.
- `L3 (8×9)`: `ort.|L| = 18.72`, `maks. = 52.55` (kaba dalga bileşenleri).

**Yorum (kritik ayrım):** Tam rekonstrüksiyonda `MAE`'nin sıfıra (`0.0` veya `4.04e-07`) yakın olması **küçültülmüş Gauss görüntüsünün tek başına bütün ayrıntıları koruduğu anlamına kesinlikle gelmez**. Tam rekonstrüksiyon hatası yalnızca `L_k = G_k - expand(G_{k+1})` tanımındaki cebirsel farkın `float32` hassasiyetle geri eklendiğini doğrular. Ayrıntı katmanları çıkarıldığında hata dramatik biçimde büyür: dama tahtasında `127.50`, `63×65` desende `37.27` (`G1`) ve `52.11` (`G4`), prosedürel sahnede ise `18.68` (`G1`) ve `26.07` (`G4`). Yani küçültme sırasında kaybolan yüksek frekanslı bilgi `G1–G4` içinde değil, işaretli `L0–L3` katmanlarında saklanır.


#### 3.4 Alt Örnekleme İşlem Süresi

Aynı gri tonlu (`float32`) girdilerde `processing.py` içindeki `downsample()` fonksiyonu, `(0, 0)` başlangıcıyla iki eksende 2× küçültme için ölçüldü. Her yöntem için 100 ısınma çağrısından sonra, her biri 500 çağrı içeren 21 ölçüm grubu alındı. Yöntemlerin sırası her grupta değiştirildi. Ölçüm grubu süresi `perf_counter_ns()` ile alınıp çağrı sayısına bölündü. Tablo, grup başına elde edilen çağrı sürelerinin medyanını gösterir. Görüntü okuma, çizim ve dosyaya yazma ölçümün dışında bırakıldı.

Ölçüm ortamı: Linux, AMD EPYC 9V74 CPU, Python 3.12.16, NumPy 2.3.5, OpenCV 5.1.0 (headless, tek iş parçacığı).

| Girdi | Boyut (yükseklik × genişlik) | Doğrudan (ms/çağrı) | 5×5 Gauss ön filtreli (ms/çağrı) |
|---|---:|---:|---:|
| Tek piksellik dama tahtası | 48×48 | 0.00174 | 0.01041 |
| Özgün prosedürel sahne | 160×256 | 0.00617 | 0.04493 |

Her iki yöntemin de piksel seçimi ve çıktı kopyalama adımı vardır. Gauss ön filtreli yöntem bu adımlardan önce 5×5 filtreyi tam görüntüye uyguladığı için bu ölçümde daha uzun sürdü. Süreler kullanılan işlemciye, yazılım ortamına ve görüntü boyutuna bağlıdır.

---

### 4. Sınırlamalar
- **Yalnızca gri tonlu işleme**: Renkli (RGB) kanallarda renk saçılması / kromatik aliasing incelenmemiştir.
- **Sabit 5×5 Gauss çekirdeği**: Farklı `sigma` veya çekirdek boyutları için parametrik karşılaştırma sunulmamıştır.
- **Sınır etkisi (`BORDER_REFLECT_101`)**: Kenar piksellerinde yansıtma kullanıldığı için küçük görüntülerde ve `4×4` karelerin sınırlarında ortalama çok küçük ölçüde kayabilir (`127.50` → `127.44`).
- **Çizim arka ucu ve yazı tipi**: Çevrimdışı ortamda Matplotlib yerine Pillow arka ucu kullanılır; `arial.ttf`/`arialbd.ttf` yoksa varsayılan yazı tipine düşülür.
- **Fourier spektrumu yok**: Yönergede isteğe bağlı bırakılan 2B FFT frekans spektrumu bu sürümde yer almamaktadır.
- **Örnek sahne kapsamı**: Varsayılan sahne paylaşım izni belirsiz dış fotoğraf içermemesi için `demo.py::procedural_scene()` ile üretilmiş sentetik mimari/manzara görüntüsüdür; `--image` parametresi ile kendi gerçek fotoğraflarınız üzerinde aynı analiz çalıştırılabilir.
