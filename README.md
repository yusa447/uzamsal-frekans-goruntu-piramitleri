# FET311 · Proje 02 — Spatial Frequency and Multiscale Images

Bu klasörde hazırlanan Windows ortamıyla demoyu çalıştırmak ve tüm çıktıları açmak için:

```powershell
.\.venv\Scripts\python.exe demo.py
Invoke-Item .\outputs\comparison.png
Invoke-Item .\outputs\pyramids.png
Invoke-Item .\outputs\photo_comparison.png
Get-Content .\outputs\metrics.json
```

İsteğe bağlı olarak farklı bir çıktı klasörü veya kendi fotoğrafınızı verebilirsiniz:

```powershell
.\.venv\Scripts\python.exe demo.py --output .\deneme_cikti --image .\ornek_foto.png
```

Yeni bir kurulumda Python 3.12 ve paket erişimi gerekir. Aşağıdaki komutlar ayrı bir ortam oluşturur, pytest testlerini ve Matplotlib demosunu çalıştırır:

```powershell
py -3.12 -m venv .venv-full
.\.venv-full\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-full\Scripts\python.exe -m pytest -q
.\.venv-full\Scripts\python.exe demo.py
```

Mevcut çevrimdışı ortamda Matplotlib yoksa PNG'leri Pillow çizer.
Tüm yerel testleri aşağıdaki komutla çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

## Üretilen Çıktılar ve Girdi Kaynağı

- `outputs/comparison.png` (`1200×1120`): Tek piksellik `48×48` dama tahtasında dört örnekleme başlangıcının doğrudan ve 5×5 Gauss ön filtreli karşılaştırması; alt bölümde `4×4` kareler ve `"FET 311"` ince yazısı.
- `outputs/pyramids.png` (`1440×960`): `63×65` tek sayılı çok tonlu desende 5 seviyeli Gauss (`G0–G4`) ve işaretli Laplasyen (`L0–L3`, `L4 = G4`) piramitleri ile tam rekonstrüksiyon vs yalnızca kaba seviye (`G1→G0`, `G4→G0`) karşılaştırması.
- `outputs/photo_comparison.png` (`1440×1020`): Özgün prosedürel mimari/manzara sahnesinde 2×/4× doğrudan ve Gauss alt örnekleme, mimari cephe doku kesiti yakınlaştırması, mutlak fark haritası ve piramit/rekonstrüksiyon özeti.
- `outputs/metrics.json`: Tüm sayısal ölçümler (`sampling`, `mean_ranges`, `odd_pyramid`, `detail_loss`, `pyramid_analysis`, `photo` — `texture_crop_2x` dahil).
- `assets/sample_scene.png` (`160×256` gri tonlu): Paylaşım kısıtı olmayan deterministik özgün üretim (`demo.py::procedural_scene()`, `default_rng(311)`). Dosya silinirse `demo.py` sahneyi bellek içinde aynı şekilde yeniden üretir.
- `rapor.md`: Yöntem, deney ayarları, ölçülen sonuçların ayrı yorumları ve sınırlamaları içeren kısa Türkçe rapor.

Her iki yöntem de aynı `(satır, sütun)` başlangıcından iki eksende ikişer ilerler. İkinci yöntem önce tam görüntüye 5×5 Gauss filtresi uygular. Boyut sırası `yükseklik × genişlik`tir.

## 5 Dakikalık Sunum Akışı

| Süre | Açılacak Dosya / Çıktı | Anlatılacak Ana Nokta |
|---|---|---|
| 0:00 – 0:45 | `README.md` / `rapor.md` (Bölüm 1–2) | Konuyu tanıt: uzamsal frekans, çözünürlük düşerken ince detayların kaybı; 5×5 Gauss ön filtresi ve 5 seviyeli piramit yöntemi. |
| 0:45 – 1:45 | `outputs/comparison.png` (üst bölüm) | **Ölçeğin sonucu değiştirdiği örnek:** 48×48 dama tahtasında 1 piksellik başlangıç kaymasıyla doğrudan alt örnekleme tümüyle `0` veya `255` verir (fark aralığı `255.0`). 5×5 Gauss tüm başlangıçlarda `127.5` verir (aralık `0.0`). |
| 1:45 – 2:45 | `outputs/comparison.png` (alt bölüm) | **İnce ayrıntı kaybı:** `4×4` karelerde ve `"FET 311"` yazısında Gauss filtresi kenarları yumuşatır; gradyan `0.59–0.60` katına iner, ince yazıda kontrast aralığı `255 → 180.8` düşer. |
| 2:45 – 3:45 | `outputs/photo_comparison.png` | **Özgün prosedürel sahne:** `[48:112, 40:136]` cephe kesitinde 4× doğrudan alt örneklemede panjurun koyu bloğa çökmesini ve çapraz taramanın kaba dama desenine dönmesini (moiré/örtüşme), Gauss'un ise yüksek frekanslı dokuyu nasıl yumuşattığını (`ort. fark 45.71`, `grad oranı 0.20–0.24`) göster. |
| 3:45 – 4:40 | `outputs/pyramids.png` | **Gauss/Laplasyen piramitleri:** `63×65` tek sayılı boyutlarda `ceil(N/2)` küçülmeyi göster. Kritik vurgu: tam rekonstrüksiyonda `MAE = 4.04e-7` olması kaba görüntünün detayı koruduğunu göstermez; `L0` atılınca `MAE = 37.27`, `L0–L3` atılınca `MAE = 52.11` olur. |
| 4:40 – 5:00 | `outputs/metrics.json` / terminal | Canlı komutla (`.\.venv\Scripts\python.exe demo.py`) tekrarlanabilirliği ve sınırlamaları (gri tonlu, sabit 5×5 çekirdek, isteğe bağlı FFT yok) özetle. |
