import argparse
import json
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from processing import (
    checkerboard,
    downsample,
    mean_abs_gradient,
    pyramids,
    reconstruct,
    reconstruction_errors,
    upsample_from_level,
)

ORIGINS = ((0, 0), (0, 1), (1, 0), (1, 1))
METHODS = ("direct", "gaussian")
WIDTH, HEIGHT = 1200, 1120
PYR_WIDTH, PYR_HEIGHT = 1440, 960
PHOTO_WIDTH, PHOTO_HEIGHT = 1440, 1020
INK, TEAL, PAPER, BORDER = "#142f46", "#006d68", "#f1f5f8", "#94a3b8"
DEFAULT_PHOTO = Path(__file__).resolve().parent / "assets" / "sample_scene.png"
DEFAULT_PHOTO_SOURCE = (
    "Özgün prosedürel mimari/manzara sahnesi "
    "(assets/sample_scene.png, 160×256 gri tonlu, deterministik özgün üretim)"
)


def procedural_scene(height=160, width=256):
    """Telifsiz, deterministik, çok frekanslı özgün mimari/manzara sahnesi üret."""
    y, x = np.indices((height, width), dtype=np.float64)
    # 1. Yumuşak gökyüzü gradyanı ve güneş diski (düşük frekans)
    img = 178.0 + 52.0 * (y / 72.0)
    sun = 35.0 * np.exp(-((x - 196.0) ** 2 + (y - 30.0) ** 2) / (2.0 * 18.0 ** 2))
    img = np.clip(img + sun, 0, 255)

    # 2. Uzak dağ sırtı (orta frekans)
    ridge = 52.0 - 16.0 * np.sin(x / 30.0) - 8.0 * np.cos(x / 13.0) - 4.0 * np.sin(x / 6.5)
    m_mask = y >= ridge
    m_shade = 135.0 - 0.55 * (y - ridge) + 12.0 * np.sin((x - 0.4 * y) / 9.0)
    img[m_mask] = m_shade[m_mask]

    # 3. Sol-orta mimari cephe blokları (yüksek frekanslı tekrar eden desen)
    b1 = (y >= 56) & (y < 114) & (x >= 44) & (x < 102)
    b1_wall = 110.0 + 14.0 * ((x - 44) / 58.0)
    louver = (x.astype(int) % 3 == 0) | (y.astype(int) % 4 == 0)
    b1_tex = np.where(louver, b1_wall - 68.0, b1_wall + 55.0)
    img[b1] = b1_tex[b1]

    b2 = (y >= 64) & (y < 114) & (x >= 102) & (x < 146)
    diag = ((x.astype(int) + y.astype(int)) % 3) == 0
    b2_tex = np.where(diag, 38.0, 182.0) - 0.4 * (y - 64)
    img[b2] = b2_tex[b2]

    # Ağaçlık/bitki dokusu ve keskin kıyı bandı
    rng = np.random.default_rng(311)
    canopy_top = 84.0 + 7.0 * np.sin(x / 7.0) + 4.0 * np.cos(x / 2.7)
    tree_mask = (y >= canopy_top) & (y < 114) & (~b1) & (~b2)
    foliage = (
        68.0
        + 34.0 * np.sin(x * 1.45) * np.cos(y * 1.35)
        + rng.normal(0.0, 18.0, size=(height, width))
    )
    img[tree_mask] = foliage[tree_mask]
    img[112:116, :] = 32.0

    # 4. Göl yansıması ve yatay dalgacıklar
    ref_y = np.clip(112 - (y[116:, :] - 116) * 0.85, 0, 111).astype(int)
    water = 0.72 * img[ref_y, np.arange(width)[None, :]] + 18.0
    ripples = 16.0 * np.sin(y[116:, :] * 2.1 + 0.5 * np.sin(x[116:, :] / 8.0))
    img[116:, :] = water + ripples

    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def multitone():
    y, x = np.indices((63, 65))
    tones = 120 + 60 * np.sin(x / 5) + 40 * np.cos(y / 7)
    tones[(x + 2 * y) % 5 == 0] *= 0.05
    return tones.astype(np.float32)


def examples():
    y, x = np.indices((24, 88))
    blocks = ((x // 4 + y // 4) % 2).astype(np.float32) * 255
    text = np.full(blocks.shape, 255, dtype=np.uint8)
    cv2.putText(text, "FET 311", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1)
    return [blocks, text]


def stats(image, reference):
    return {
        "shape": list(image.shape),
        "mean": float(image.mean()),
        "std": float(image.std()),
        "mean_shift": float(image.mean() - reference.mean()),
    }


def detail_stats(image):
    arr = np.asarray(image, dtype=np.float64)
    lo = float(arr.min())
    hi = float(arr.max())
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": lo,
        "max": hi,
        "contrast_range": float(hi - lo),
        "mean_abs_gradient": mean_abs_gradient(arr),
    }


def compare_pair(direct_img, gauss_img):
    d_stats = detail_stats(direct_img)
    g_stats = detail_stats(gauss_img)
    diff = np.abs(
        np.asarray(direct_img, dtype=np.float64)
        - np.asarray(gauss_img, dtype=np.float64)
    )
    d_grad = d_stats["mean_abs_gradient"]
    d_range = d_stats["contrast_range"]
    return {
        "mean_abs_diff": float(diff.mean()),
        "max_abs_diff": float(diff.max()),
        "gradient_ratio": float(g_stats["mean_abs_gradient"] / d_grad) if d_grad > 0 else None,
        "contrast_ratio": float(g_stats["contrast_range"] / d_range) if d_range > 0 else None,
    }


def detail_loss_experiment():
    blocks, text = examples()
    results = {}
    for name, src in (("blocks_4x4", blocks), ("small_text", text)):
        d_img = downsample(src, False, (0, 0))
        g_img = downsample(src, True, (0, 0))
        results[name] = {
            "original": detail_stats(src),
            "direct": detail_stats(d_img),
            "gaussian": detail_stats(g_img),
            "direct_vs_gaussian": compare_pair(d_img, g_img),
        }
    return results


def sampling_experiment(original):
    samples = []
    records = []
    for origin in ORIGINS:
        pair = [downsample(original, filtered, origin) for filtered in (False, True)]
        samples.append(pair)
        record = {"origin": list(origin)}
        for name, image in zip(METHODS, pair):
            record[name] = stats(image, original)
        records.append(record)
    ranges = {}
    for name in METHODS:
        means = [row[name]["mean"] for row in records]
        ranges[name] = {
            "min": float(min(means)),
            "max": float(max(means)),
            "span": float(max(means) - min(means)),
        }
    return samples, records, ranges


def pyramid_metrics(image):
    gaussian, laplacian = pyramids(image, 5)
    return {
        "pyramid_shapes": [list(level.shape) for level in gaussian],
        **reconstruction_errors(image, reconstruct(laplacian)),
    }


def full_pyramid_analysis(image, levels=5):
    gaussian, laplacian = pyramids(image, levels)
    restored = reconstruct(laplacian)
    details = []
    for idx, layer in enumerate(laplacian[:-1]):
        arr = np.asarray(layer, dtype=np.float64)
        abs_arr = np.abs(arr)
        details.append({
            "level": idx,
            "shape": [int(layer.shape[0]), int(layer.shape[1])],
            "mean_abs": float(abs_arr.mean()),
            "max_abs": float(abs_arr.max()),
            "std": float(arr.std()),
        })
    coarse = {
        f"level_{levels - 1}": reconstruction_errors(image, upsample_from_level(gaussian, levels - 1)),
    }
    if levels >= 2:
        coarse = {
            "level_1": reconstruction_errors(image, upsample_from_level(gaussian, 1)),
            **coarse,
        }
    return {
        "pyramid_shapes": [list(level.shape) for level in gaussian],
        "laplacian_details": details,
        "full_reconstruction": reconstruction_errors(image, restored),
        "coarse_only_upsampling": coarse,
    }


def load_photo(photo_path):
    """Varsayılan özgün sahneyi veya verilen fotoğrafı gri tonlu float32 dizi olarak oku."""
    if photo_path is None:
        if DEFAULT_PHOTO.is_file():
            path = DEFAULT_PHOTO
            source = DEFAULT_PHOTO_SOURCE
        else:
            return procedural_scene().astype(np.float32), DEFAULT_PHOTO_SOURCE
    else:
        path = Path(photo_path)
        if not path.is_file():
            raise FileNotFoundError(f"Görüntü dosyası bulunamadı: {path}")
        source = f"Kullanıcı görüntüsü: {path.name}"

    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Görüntü okunamadı veya desteklenmiyor: {path}")
    if image.shape[0] < 4 or image.shape[1] < 4:
        raise ValueError(
            f"Fotoğraf boyutları en az 4×4 olmalı (verilen: {image.shape[0]}×{image.shape[1]})."
        )
    return image.astype(np.float32), source


def photo_experiment(image, source):
    _, records, ranges = sampling_experiment(image)
    d2 = downsample(image, False, (0, 0))
    g2 = downsample(image, True, (0, 0))
    d4 = downsample(d2, False, (0, 0))
    g4 = downsample(g2, True, (0, 0))
    y0, y1, x0, x1 = _crop_bounds(image.shape)
    c_d2 = d2[y0 // 2 : max(y0 // 2 + 1, y1 // 2), x0 // 2 : max(x0 // 2 + 1, x1 // 2)]
    c_g2 = g2[y0 // 2 : max(y0 // 2 + 1, y1 // 2), x0 // 2 : max(x0 // 2 + 1, x1 // 2)]
    c_diff2 = np.abs(c_d2.astype(np.float64) - c_g2.astype(np.float64))
    return {
        "source": source,
        "shape": [int(image.shape[0]), int(image.shape[1])],
        "sampling_2x": {
            "records": records,
            "mean_ranges": ranges,
            "original": detail_stats(image),
            "direct": detail_stats(d2),
            "gaussian": detail_stats(g2),
            "direct_vs_gaussian": compare_pair(d2, g2),
        },
        "sampling_4x": {
            "direct": detail_stats(d4),
            "gaussian": detail_stats(g4),
            "direct_vs_gaussian": compare_pair(d4, g4),
        },
        "texture_crop_2x": {
            "bounds": [int(y0), int(y1), int(x0), int(x1)],
            "mean_abs_diff": float(c_diff2.mean()),
            "max_abs_diff": float(c_diff2.max()),
        },
        "pyramid": full_pyramid_analysis(image, 5),
    }


def _signed_to_display(layer):
    arr = np.asarray(layer, dtype=np.float64)
    peak = float(np.abs(arr).max())
    if peak == 0.0:
        return np.full(arr.shape, 128.0, dtype=np.float32)
    return (128.0 + 127.0 * (arr / peak)).astype(np.float32)


def _error_to_display(error_map, gain=10000.0):
    return np.clip(np.asarray(error_map, dtype=np.float64) * gain, 0.0, 255.0).astype(np.float32)


def _diff_to_display(diff_map):
    arr = np.asarray(diff_map, dtype=np.float64)
    peak = float(arr.max())
    if peak == 0.0:
        return np.zeros(arr.shape, dtype=np.float32)
    return (255.0 * (arr / peak)).astype(np.float32)


def _fit_box(img_shape, max_w, max_h):
    h, w = img_shape
    scale = min(max_w / w, max_h / h)
    dw = max(1, int(round(w * scale)))
    dh = max(1, int(round(h * scale)))
    return dw, dh


def _load_font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def _render_canvas(width, height, draw_fn, path):
    if find_spec("matplotlib") is None:
        canvas = Image.new("RGB", (width, height), PAPER)
        draw = ImageDraw.Draw(canvas)

        def label(x, y, text, size, bold=False, color=INK):
            draw.text((x, y), text, color, _load_font(size, bold))

        def panel_box(x, y, w, h, image):
            clipped = np.clip(np.asarray(image, dtype=np.float64), 0.0, 255.0)
            tile = Image.fromarray(clipped.round().astype("uint8"))
            resized = tile.resize((w, h), Image.Resampling.NEAREST)
            canvas.paste(resized, (x, y))
            draw.rectangle([x - 1, y - 1, x + w, y + h], outline=BORDER, width=1)

        draw_fn(label, panel_box)
        canvas.save(path)
        return

    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor=PAPER)
    FigureCanvasAgg(fig)

    def label(x, y, text, size, bold=False, color=INK):
        fig.text(
            x / width,
            1 - y / height,
            text,
            va="top",
            color=color,
            fontsize=size * 0.72,
            weight="bold" if bold else "normal",
        )

    def panel_box(x, y, w, h, image):
        clipped = np.clip(np.asarray(image, dtype=np.float64), 0.0, 255.0)
        ax = fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])
        ax.imshow(clipped, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)
            spine.set_linewidth(0.8)

    draw_fn(label, panel_box)
    fig.savefig(path)


def layout(original, samples, ranges, label, panel):
    """Her iki çizim arka ucu aynı piksel koordinatlarını kullanır."""
    label(40, 25, "Alt örneklemede başlangıç pikselinin etkisi", 34, True)
    label(40, 80, "Tek piksellik dama   /   2 kat küçültme   /   Başlangıç (satır, sütun)   /   Parlaklık 0–255", 19)
    label(40, 131, "Özgün  ·  48 × 48", 18, True)
    panel(40, 168, original, 4)
    label(40, 376, f"Ortalama  {original.mean():.1f}", 18)
    for i, (origin, pair) in enumerate(zip(ORIGINS, samples)):
        x = 280 + 232 * i
        label(x, 131, str(origin), 19, True)
        for j, image in enumerate(pair):
            y = 168 + 255 * j
            panel(x, y, image, 8)
            label(x, y + 205, f"Ortalama  {image.mean():.1f}", 18)
    label(40, 425, "Üst sıra", 16, True, TEAL)
    label(40, 453, "Doğrudan", 21, True)
    label(40, 486, "Alt sıra", 16, True, TEAL)
    label(40, 514, "5 × 5 Gauss", 21, True)
    label(40, 565, "Tüm çıktılar", 17)
    label(40, 593, "24 × 24 piksel", 17)
    label(40, 675, "Ortalamalar arasındaki fark (en büyük − en küçük)", 20, True)
    for x, name, title in [(674, "direct", "Doğrudan"), (960, "gaussian", "Gauss")]:
        label(x, 675, f"{title}   {ranges[name]['span']:.1f}", 21, True, TEAL)
    label(40, 742, "Dört piksellik kareler ve ince yazı", 26, True)
    for col, title in enumerate(("Özgün", "Doğrudan  (0, 0)", "Gauss sonrası  (0, 0)")):
        label(40 + 384 * col, 793, title, 18, True)
    for i, source in enumerate(examples()):
        for j, image in enumerate((source, downsample(source), downsample(source, True))):
            panel(40 + 384 * j, 829 + 112 * i, image, 4 if j == 0 else 8)
    label(40, 1064, "Gauss filtresi karelerin kenarlarını yumuşatır ve ince çizgilerin kontrastını azaltır.", 19, True, TEAL)


def plot_offline(original, samples, ranges, path):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size, bold=False, color=INK):
        draw.text((x, y), text, color, _load_font(size, bold))

    def panel(x, y, image, scale):
        tile = Image.fromarray(image.round().astype("uint8"))
        size = (tile.width * scale, tile.height * scale)
        canvas.paste(tile.resize(size, Image.Resampling.NEAREST), (x, y))

    layout(original, samples, ranges, label, panel)
    canvas.save(path)


def plot(original, samples, ranges, path):
    if find_spec("matplotlib") is None:
        return plot_offline(original, samples, ranges, path)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=PAPER)
    FigureCanvasAgg(fig)

    def label(x, y, text, size, bold=False, color=INK):
        fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            text,
            va="top",
            color=color,
            fontsize=size * 0.72,
            weight="bold" if bold else "normal",
        )

    def panel(x, y, image, scale):
        h, w = (n * scale for n in image.shape)
        ax = fig.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT])
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_axis_off()

    layout(original, samples, ranges, label, panel)
    fig.savefig(path)


def plot_pyramids(image, path):
    gaussian, laplacian = pyramids(image, 5)
    restored = reconstruct(laplacian)
    only_g1 = upsample_from_level(gaussian, 1)
    only_g4 = upsample_from_level(gaussian, 4)
    err_full = reconstruction_errors(image, restored)
    err_g1 = reconstruction_errors(image, only_g1)
    err_g4 = reconstruction_errors(image, only_g4)
    abs_err = np.abs(np.subtract(image, restored, dtype=np.float64))

    col_w, gap, margin = 248, 30, 40
    box_w, box_h = 176, 164

    def draw_fn(label, panel_box):
        label(40, 20, "Gauss ve Laplasyen Piramitleri — 63 × 65 Çok Tonlu Desen", 30, True)
        label(
            40,
            62,
            "Tek sayılı boyutlar ceil(N/2) ile küçülür  /  Laplasyen ayrıntıları orta gri (128) etrafında ölçeklenir  /  5 seviye",
            17,
        )

        # Row 1: Gaussian pyramid
        label(40, 102, "1. Gauss Piramidi (G0–G4)", 20, True, TEAL)
        for i, level in enumerate(gaussian):
            cx = margin + i * (col_w + gap)
            h, w = level.shape
            label(cx, 132, f"G{i}  ·  {h} × {w}", 17, True)
            dw, dh = _fit_box(level.shape, box_w, box_h)
            px = cx + (col_w - dw) // 2
            py = 158 + (box_h - dh) // 2
            panel_box(px, py, dw, dh, level)
            label(cx, 330, f"std {level.std():.1f}  ·  ort. {level.mean():.1f}", 15)

        # Row 2: Laplacian pyramid
        label(40, 368, "2. Laplasyen Piramidi (L0–L3 işaretli ayrıntı, L4 = kaba taban G4)", 20, True, TEAL)
        for i, layer in enumerate(laplacian):
            cx = margin + i * (col_w + gap)
            h, w = layer.shape
            if i < 4:
                title = f"L{i}  ·  {h} × {w}"
                disp = _signed_to_display(layer)
                abs_l = np.abs(layer.astype(np.float64))
                cap = f"ort.|L| {abs_l.mean():.1f}  ·  maks. {abs_l.max():.1f}"
            else:
                title = f"L4 = G4  ·  {h} × {w}"
                disp = layer
                cap = f"Kaba taban  ·  std {layer.std():.1f}"
            label(cx, 398, title, 17, True)
            dw, dh = _fit_box(layer.shape, box_w, box_h)
            px = cx + (col_w - dw) // 2
            py = 424 + (box_h - dh) // 2
            panel_box(px, py, dw, dh, disp)
            label(cx, 596, cap, 15)

        # Row 3: Reconstruction comparison
        label(40, 634, "3. Rekonstrüksiyon Karşılaştırması (Ayrıntı Katmanlarının Rolü)", 20, True, TEAL)
        recon_items = [
            ("Özgün (63 × 65)", image, f"std {image.std():.1f}", f"grad {mean_abs_gradient(image):.1f}"),
            ("Yalnızca G1 Büyütme", only_g1, f"L0 yok  ·  MAE {err_g1['mae']:.2f}", f"maks. hata {err_g1['max_abs_error']:.1f}"),
            ("Yalnızca G4 Büyütme", only_g4, f"L0–L3 yok  ·  MAE {err_g4['mae']:.2f}", f"maks. hata {err_g4['max_abs_error']:.1f}"),
            ("Tam Rekonstrüksiyon", restored, f"MAE {err_full['mae']:.2e}", f"maks. hata {err_full['max_abs_error']:.2e}"),
            ("|Özgün − Tam| (×10000)", _error_to_display(abs_err, 10000.0), "Koyu = sıfıra yakın", f"gerçek maks. {err_full['max_abs_error']:.2e}"),
        ]
        for i, (title, img, cap1, cap2) in enumerate(recon_items):
            cx = margin + i * (col_w + gap)
            label(cx, 664, title, 17, True)
            dw, dh = _fit_box(img.shape, box_w, box_h)
            px = cx + (col_w - dw) // 2
            py = 690 + (box_h - dh) // 2
            panel_box(px, py, dw, dh, img)
            label(cx, 861, cap1, 15)
            label(cx, 882, cap2, 14, False, TEAL if i == 3 else INK)

        label(
            40,
            918,
            "Tam rekonstrüksiyonda hata ≈ 0 olması küçültülmüş görüntünün ayrıntıları koruduğu anlamına gelmez; ayrıntılar Laplasyen katmanlarından eklenir.",
            16,
            True,
            TEAL,
        )

    _render_canvas(PYR_WIDTH, PYR_HEIGHT, draw_fn, path)


def _crop_bounds(shape):
    h, w = shape
    y0 = max(0, (int(h * 0.30) // 4) * 4)
    y1 = min(h, (int(h * 0.70) // 4) * 4)
    x0 = max(0, (int(w * 0.15625) // 4) * 4)
    x1 = min(w, (int(w * 0.53125) // 4) * 4)
    if y1 - y0 < 8:
        y0, y1 = 0, h
    if x1 - x0 < 8:
        x0, x1 = 0, w
    return y0, y1, x0, x1


def plot_photo_comparison(image, source, photo_metrics, path):
    d2 = downsample(image, False, (0, 0))
    g2 = downsample(image, True, (0, 0))
    d4 = downsample(d2, False, (0, 0))
    g4 = downsample(g2, True, (0, 0))

    y0, y1, x0, x1 = _crop_bounds(image.shape)
    c_orig = image[y0:y1, x0:x1]
    c_d2 = d2[y0 // 2 : max(y0 // 2 + 1, y1 // 2), x0 // 2 : max(x0 // 2 + 1, x1 // 2)]
    c_g2 = g2[y0 // 2 : max(y0 // 2 + 1, y1 // 2), x0 // 2 : max(x0 // 2 + 1, x1 // 2)]
    c_d4 = d4[y0 // 4 : max(y0 // 4 + 1, y1 // 4), x0 // 4 : max(x0 // 4 + 1, x1 // 4)]
    c_diff2 = np.abs(c_d2.astype(np.float64) - c_g2.astype(np.float64))

    gaussian, laplacian = pyramids(image, 5)
    restored = reconstruct(laplacian)
    err_full = photo_metrics["pyramid"]["full_reconstruction"]
    err_g1 = photo_metrics["pyramid"]["coarse_only_upsampling"]["level_1"]
    err_g4 = photo_metrics["pyramid"]["coarse_only_upsampling"]["level_4"]
    s2 = photo_metrics["sampling_2x"]
    s4 = photo_metrics["sampling_4x"]

    col_w, gap, margin = 248, 30, 40

    def draw_fn(label, panel_box):
        label(40, 20, "Özgün Prosedürel Sahnede Ölçek ve Gauss Ön Filtre Etkisi", 30, True)
        label(40, 62, f"Kaynak: {source}", 16)

        # Row 1: Full scene downsampling
        label(40, 100, "1. Tam Sahne Alt Örnekleme (başlangıç (0, 0))", 20, True, TEAL)
        s2_gr = s2["direct_vs_gaussian"]["gradient_ratio"]
        s4_gr = s4["direct_vs_gaussian"]["gradient_ratio"]
        s2_gr_txt = f"grad oran {s2_gr:.2f}" if s2_gr is not None else "grad oran tanımsız"
        s4_gr_txt = f"grad oran {s4_gr:.2f}" if s4_gr is not None else "grad oran tanımsız"
        row1 = [
            (f"Özgün  ·  {image.shape[0]}×{image.shape[1]}", image, s2["original"], f"ort. {s2['original']['mean']:.1f}"),
            (f"Doğrudan 2×  ·  {d2.shape[0]}×{d2.shape[1]}", d2, s2["direct"], f"fark aralığı {s2['mean_ranges']['direct']['span']:.2f}"),
            (f"Gauss 2×  ·  {g2.shape[0]}×{g2.shape[1]}", g2, s2["gaussian"], s2_gr_txt),
            (f"Doğrudan 4×  ·  {d4.shape[0]}×{d4.shape[1]}", d4, s4["direct"], f"ort. {s4['direct']['mean']:.1f}"),
            (f"Gauss 4×  ·  {g4.shape[0]}×{g4.shape[1]}", g4, s4["gaussian"], s4_gr_txt),
        ]
        for i, (title, img, st, cap2) in enumerate(row1):
            cx = margin + i * (col_w + gap)
            label(cx, 129, title, 16, True)
            dw, dh = _fit_box(img.shape, 240, 152)
            px = cx + (col_w - dw) // 2
            py = 155 + (152 - dh) // 2
            panel_box(px, py, dw, dh, img)
            label(cx, 314, f"std {st['std']:.1f}  ·  grad {st['mean_abs_gradient']:.2f}", 15)
            label(cx, 335, cap2, 14, False, TEAL if "oran" in cap2 else INK)

        # Row 2: Architectural facade & texture crop zoom
        label(
            40,
            374,
            f"2. Mimari Cephe ve Doku Kesiti Yakınlaştırması ([{y0}:{y1}, {x0}:{x1}]) ve |Doğrudan 2× − Gauss 2×| Farkı",
            20,
            True,
            TEAL,
        )
        row2 = [
            ("Özgün Kesit", c_orig, f"{c_orig.shape[0]}×{c_orig.shape[1]}  ·  grad {mean_abs_gradient(c_orig):.2f}"),
            ("Doğrudan 2× Kesit", c_d2, f"{c_d2.shape[0]}×{c_d2.shape[1]}  ·  grad {mean_abs_gradient(c_d2):.2f}"),
            ("Gauss 2× Kesit", c_g2, f"{c_g2.shape[0]}×{c_g2.shape[1]}  ·  grad {mean_abs_gradient(c_g2):.2f}"),
            ("Doğrudan 4× Kesit", c_d4, f"{c_d4.shape[0]}×{c_d4.shape[1]}  ·  grad {mean_abs_gradient(c_d4):.2f}"),
            ("|Doğrudan 2× − Gauss 2×|", _diff_to_display(c_diff2), f"ort. {c_diff2.mean():.2f}  ·  maks. {c_diff2.max():.1f}"),
        ]
        for i, (title, img, cap) in enumerate(row2):
            cx = margin + i * (col_w + gap)
            label(cx, 404, title, 16, True)
            dw, dh = _fit_box(img.shape, 240, 160)
            px = cx + (col_w - dw) // 2
            py = 430 + (160 - dh) // 2
            panel_box(px, py, dw, dh, img)
            label(cx, 598, cap, 15)

        # Row 3: Pyramid & reconstruction summary
        label(40, 642, "3. Piramit Seviyeleri ve Yeniden Oluşturma Özeti", 20, True, TEAL)
        l0_info = photo_metrics["pyramid"]["laplacian_details"][0]
        row3 = [
            (f"G0  ·  {gaussian[0].shape[0]}×{gaussian[0].shape[1]}", gaussian[0], f"std {gaussian[0].std():.1f}", "Özgün taban seviyesi"),
            (f"G2  ·  {gaussian[2].shape[0]}×{gaussian[2].shape[1]}", gaussian[2], f"std {gaussian[2].std():.1f}", "4× küçültülmüş Gauss"),
            (f"G4  ·  {gaussian[4].shape[0]}×{gaussian[4].shape[1]}", gaussian[4], f"std {gaussian[4].std():.1f}", f"G4→G0 MAE {err_g4['mae']:.2f}"),
            (f"L0 Ayrıntı  ·  {laplacian[0].shape[0]}×{laplacian[0].shape[1]}", _signed_to_display(laplacian[0]), f"ort.|L0| {l0_info['mean_abs']:.2f}", f"maks. |L0| {l0_info['max_abs']:.1f}"),
            ("Tam Rekonstrüksiyon", restored, f"Tam MAE {err_full['mae']:.2e}", f"G1→G0 MAE {err_g1['mae']:.2f}"),
        ]
        for i, (title, img, cap1, cap2) in enumerate(row3):
            cx = margin + i * (col_w + gap)
            label(cx, 672, title, 16, True)
            dw, dh = _fit_box(img.shape, 240, 152)
            px = cx + (col_w - dw) // 2
            py = 698 + (152 - dh) // 2
            panel_box(px, py, dw, dh, img)
            label(cx, 858, cap1, 15)
            label(cx, 879, cap2, 14, False, TEAL if i == 4 else INK)

        label(
            40,
            920,
            f"2× Özet: ort. fark aralığı Doğrudan {s2['mean_ranges']['direct']['span']:.2f} vs Gauss {s2['mean_ranges']['gaussian']['span']:.2f}"
            f"   |   |Doğrudan−Gauss| ort. {s2['direct_vs_gaussian']['mean_abs_diff']:.2f} (2×), {s4['direct_vs_gaussian']['mean_abs_diff']:.2f} (4×)"
            f"   |   Tam rekonstrüksiyon maks. hata {err_full['max_abs_error']:.2e}",
            15,
        )
        label(
            40,
            956,
            "Doğrudan alt örnekleme ince dokuyu yüksek gradyanla (örtüşme riskiyle) taşır; Gauss yumuşatır. Tam rekonstrüksiyon ayrıntıyı L0–L3 ile geri yükler.",
            16,
            True,
            TEAL,
        )

    _render_canvas(PHOTO_WIDTH, PHOTO_HEIGHT, draw_fn, path)


def run(output=Path("outputs"), photo_path=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    original = checkerboard(48, 48)
    samples, records, ranges = sampling_experiment(original)
    odd_image = multitone()
    photo_img, photo_source = load_photo(photo_path)
    photo_metrics = photo_experiment(photo_img, photo_source) if photo_img is not None else None

    metrics = {
        "original": stats(original, original),
        "direct": records[0]["direct"],
        "gaussian": records[0]["gaussian"],
        "sampling": records,
        "mean_ranges": ranges,
        **pyramid_metrics(original),
        "odd_pyramid": pyramid_metrics(odd_image),
        "detail_loss": detail_loss_experiment(),
        "pyramid_analysis": {
            "checkerboard_48x48": full_pyramid_analysis(original, 5),
            "odd_multitone_63x65": full_pyramid_analysis(odd_image, 5),
        },
        "photo": photo_metrics,
    }

    plot(original, samples, ranges, output / "comparison.png")
    plot_pyramids(odd_image, output / "pyramids.png")
    if photo_img is not None:
        plot_photo_comparison(photo_img, photo_source, photo_metrics, output / "photo_comparison.png")

    report = json.dumps(metrics, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(
        description="FET311 Proje 02 — Uzamsal Frekans ve Çok Ölçekli Görüntüler Demosu"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Çıktı klasörü (varsayılan: outputs)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Opsiyonel gri tonlu fotoğraf yolu (varsayılan: assets/sample_scene.png varsa kullanılır)",
    )
    args = parser.parse_args()
    run(output=args.output, photo_path=args.image)


if __name__ == "__main__":
    main()
