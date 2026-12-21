"""İki boyutlu gri tonlu görüntüler için çok ölçekli işlemler."""

import cv2
import numpy as np


def checkerboard(height, width):
    if height < 1 or width < 1:
        raise ValueError("Boyutlar pozitif olmalı.")
    y, x = np.ogrid[:height, :width]
    return ((x + y) % 2).astype(np.float32) * 255


def downsample(image, filtered=False, origin=(0, 0)):
    """Tam görüntüyü isteğe bağlı filtrele, sonra (satır, sütun) ile başla."""
    row, col = origin
    if row not in (0, 1) or col not in (0, 1):
        raise ValueError("Başlangıç koordinatları 0 veya 1 olmalı.")
    source = np.asarray(image, dtype=np.float32)
    if filtered:
        source = cv2.GaussianBlur(source, (5, 5), 0, borderType=cv2.BORDER_REFLECT_101)
    return source[row::2, col::2].copy()


def expand(image, shape):
    height, width = shape
    return cv2.pyrUp(image, dstsize=(width, height))


def pyramids(image, levels):
    """Seviye sayısına giriş dahildir. Son Laplasyen katı kaba görüntüdür."""
    if levels < 1:
        raise ValueError("En az bir seviye gerekli.")
    gaussian = [np.asarray(image, dtype=np.float32)]
    laplacian = []
    for _ in range(levels - 1):
        fine = gaussian[-1]
        coarse = downsample(fine, filtered=True)
        gaussian.append(coarse)
        laplacian.append(fine - expand(coarse, fine.shape))
    laplacian.append(gaussian[-1].copy())
    return gaussian, laplacian


def reconstruct(laplacian):
    result = laplacian[-1].copy()
    for detail in reversed(laplacian[:-1]):
        result = expand(result, detail.shape) + detail
    return result


def reconstruction_errors(original, restored):
    if original.shape != restored.shape:
        raise ValueError("Girdi ve yeniden oluşturulan görüntü aynı boyutta olmalı.")
    errors = np.abs(np.subtract(original, restored, dtype=np.float64))
    return {"mae": float(errors.mean()), "max_abs_error": float(errors.max())}


def mae(original, restored):
    return reconstruction_errors(original, restored)["mae"]


def mean_abs_gradient(image):
    """Yatay ve dikey komşu piksel farklarının ortalama mutlak değeri."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return 0.0
    dx = np.abs(np.diff(arr, axis=1)).mean()
    dy = np.abs(np.diff(arr, axis=0)).mean()
    return float(0.5 * (dx + dy))


def upsample_from_level(gaussian, level_index):
    """Laplasyen ayrıntı katmanları olmadan yalnızca kaba Gauss seviyesinden büyüt."""
    if not (0 <= level_index < len(gaussian)):
        raise ValueError("Seviye indeksi piramit aralığında olmalı.")
    result = np.asarray(gaussian[level_index], dtype=np.float32).copy()
    for idx in range(level_index - 1, -1, -1):
        result = expand(result, gaussian[idx].shape)
    return result
