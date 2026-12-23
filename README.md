# FET311 · Proje 02 — Uzamsal Frekans ve Çok Ölçekli Görüntüler

Bu depo, İstanbul Topkapı Üniversitesi Sayısal Görüntü İşleme dersi için hazırlanan **Uzamsal Frekans ve Çok Ölçekli Görüntüler** çalışmasının en sade ve doğrudan çalıştırılabilir hâlini içerir.

## Hızlı Çalıştırma (Mevcut `.venv` Ortamı)

```powershell
.\.venv\Scripts\python.exe demo.py
Invoke-Item .\outputs\comparison.png
Invoke-Item .\outputs\pyramids.png
Invoke-Item .\outputs\photo_comparison.png
Get-Content .\outputs\metrics.json
```

Farklı bir çıktı klasörü veya kendi fotoğrafınızla çalıştırmak için:

```powershell
.\.venv\Scripts\python.exe demo.py --output .\deneme_cikti --image .\ornek_foto.png
```

## Temiz Kurulum

Yeni bir bilgisayarda Python 3.12 ile sanal ortam oluşturup bağımlılıkları kurarak demoyu çalıştırabilirsiniz:

```powershell
py -3.12 -m venv .venv-full
.\.venv-full\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-full\Scripts\python.exe demo.py
```

Çevrimdışı ortamda Matplotlib kurulu değilse PNG görselleri otomatik olarak Pillow ile çizilir.

## Depo İçeriği

- `processing.py`: 2B gri tonlu görüntülerde doğrudan/Gauss ön filtreli alt örnekleme (`downsample`), Gauss ve Laplasyen piramitleri (`pyramids`), yeniden oluşturma (`reconstruct`) ve hata/gradyan hesapları.
- `demo.py`: Dama tahtası, `4×4` kareler, `"FET 311"` ince yazısı, `63×65` çok tonlu desen ve prosedürel mimari/manzara sahnesi üzerinde deneyleri çalıştırıp görselleri ve metrikleri üreten komut satırı aracı.
- `assets/sample_scene.png`: `160×256` gri tonlu özgün prosedürel test sahnesi (`demo.py::procedural_scene()` ile yeniden üretilebilir).
- `outputs/`: Hazır deney görselleri (`comparison.png`, `pyramids.png`, `photo_comparison.png`) ve sayısal ölçümler (`metrics.json`).
- `rapor.md`: Araştırma hipotezi, yöntem, ölçülen sonuçlar, alt örnekleme işlem süreleri ve sınırlamaları içeren Türkçe rapor.
- `sunum/FET311_Proje02_Sunum.pptx`: 5 dakikalık canlı demo akışına ve konuşmacı notlarına sahip 16:9 Türkçe PowerPoint sunumu.
- `requirements.txt`: Yalnızca çalışma zamanı bağımlılıkları (`numpy`, `opencv-python`, `matplotlib`, `Pillow`).

Her iki alt örnekleme yöntemi de aynı `(satır, sütun)` başlangıcından iki eksende ikişer ilerler. İkinci yöntem seçimden önce tam görüntüye 5×5 Gauss filtresi uygular. Boyut sırası `yükseklik × genişlik`tir.

## 5 Dakikalık Sunum Akışı

| Süre | Slayt / Çıktı | Ana Nokta |
|---|---|---|
| 0:00 – 0:20 | Kapak (`sunum/FET311_Proje02_Sunum.pptx`) | Ders, proje ve ekip tanıtımı. |
| 0:20 – 1:05 | Küçültmeden önce filtreleme | Araştırma sorusu, hipotez ve iki yöntemin farkı (`source[row::2, col::2]` vs `5×5 Gauss`). |
| 1:05 – 1:55 | `outputs/comparison.png` (üst bölüm) | 48×48 dama tahtasında doğrudan ortalamalar `0, 255, 255, 0` (aralık `255,0`); Gauss sonrası tümü `127,5` (aralık `0,0`). |
| 1:55 – 2:45 | `outputs/pyramids.png` | 63×65 desende 5 seviyeli Gauss/Laplasyen piramitleri; yalnızca `G1` büyütülürse `MAE = 37,27`, tüm katmanlarla `MAE ≈ 4,04 × 10⁻⁷`. |
| 2:45 – 3:20 | `outputs/photo_comparison.png` & `rapor.md` | `"FET 311"` kontrastı `255 → 180,78`; 160×256 sahnede Linux medyan süresi filtresiz `0,00617 ms`, Gauss `0,04493 ms`. |
| 3:20 – 5:00 | Canlı demo ve kapanış | `.\.venv\Scripts\python.exe demo.py --output .\sunum_cikti` ve yedek `outputs/comparison.png`. |
