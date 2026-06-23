"""Выделение зоны МЧЗ на выровненном изображении внутреннего паспорта РФ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

# Доля высоты документа для поиска МЧЗ (3-я страница, нижняя четверть)
DEFAULT_SEARCH_BOTTOM_FRACTION = 0.25
# MVP-обрезка, если морфология не нашла две строки
DEFAULT_FALLBACK_BOTTOM_FRACTION = 0.15
DEFAULT_PADDING_PX = 4

BBox = Tuple[int, int, int, int]


@dataclass(frozen=True)
class MRZDetection:
    crop: np.ndarray
    bbox: BBox
    method: str


def detect_mrz_zone(
    image: np.ndarray,
    *,
    search_bottom_fraction: float = DEFAULT_SEARCH_BOTTOM_FRACTION,
    fallback_bottom_fraction: float = DEFAULT_FALLBACK_BOTTOM_FRACTION,
    padding_px: int = DEFAULT_PADDING_PX,
) -> Optional[np.ndarray]:
    """Возвращает crop с двумя строками МЧЗ или None."""
    detection = detect_mrz_zone_with_bbox(
        image,
        search_bottom_fraction=search_bottom_fraction,
        fallback_bottom_fraction=fallback_bottom_fraction,
        padding_px=padding_px,
    )
    return detection.crop if detection else None


def detect_mrz_zone_with_bbox(
    image: np.ndarray,
    *,
    search_bottom_fraction: float = DEFAULT_SEARCH_BOTTOM_FRACTION,
    fallback_bottom_fraction: float = DEFAULT_FALLBACK_BOTTOM_FRACTION,
    padding_px: int = DEFAULT_PADDING_PX,
) -> Optional[MRZDetection]:
    """Ищет зону МЧЗ; при неудаче — обрезка нижней части документа."""
    if image is None or image.size == 0:
        return None

    h, w = image.shape[:2]
    if h < 20 or w < 20:
        return None

    if h <= max(150, int(w * 0.2)):
        crop = image
        return MRZDetection(crop=crop, bbox=(0, 0, w, h), method="passthrough")

    roi_y0 = int(h * (1.0 - search_bottom_fraction))
    roi = image[roi_y0:, :]

    bands = _find_horizontal_bands(roi)
    pair = _select_mrz_pair(bands)
    if pair:
        x0, y0, x1, y1 = _merge_band_pair(pair, roi.shape[:2], padding_px)
        y0 += roi_y0
        y1 += roi_y0
        crop = image[y0:y1, x0:x1]
        if crop.size:
            return MRZDetection(crop=crop, bbox=(x0, y0, x1, y1), method="morphology")

    return _fallback_bottom_crop(
        image,
        bottom_fraction=fallback_bottom_fraction,
    )


def crop_mrz_zone_bottom(
    image: np.ndarray,
    bottom_fraction: float = DEFAULT_FALLBACK_BOTTOM_FRACTION,
) -> Optional[MRZDetection]:
    """MVP: обрезка нижних bottom_fraction долей изображения."""
    return _fallback_bottom_crop(image, bottom_fraction=bottom_fraction)


def _fallback_bottom_crop(
    image: np.ndarray,
    *,
    bottom_fraction: float,
) -> Optional[MRZDetection]:
    h, w = image.shape[:2]
    if h < 20 or w < 20:
        return None

    crop_h = max(int(h * bottom_fraction), 1)
    y0 = max(h - crop_h, 0)
    y1 = h
    x0 = 0
    x1 = w
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return MRZDetection(crop=crop, bbox=(x0, y0, x1, y1), method="fallback")


def _find_horizontal_bands(roi: np.ndarray) -> Sequence[BBox]:
    h, w = roi.shape[:2]
    if h < 10 or w < 50:
        return []

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) if roi.ndim == 3 else roi
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel_w = max(w // 25, 15)
    kernel_h = max(h // 80, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bands = []
    min_width = w * 0.45
    max_height = h * 0.35
    min_height = max(5, int(h * 0.02))

    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < min_width or bh < min_height or bh > max_height:
            continue
        if bw / max(bh, 1) < 4:
            continue
        bands.append((x, y, bw, bh))

    return bands


def _select_mrz_pair(bands: Sequence[BBox]) -> Optional[Tuple[BBox, BBox]]:
    if len(bands) < 2:
        return None

    sorted_bands = sorted(bands, key=lambda band: band[1])
    best_pair: Optional[Tuple[BBox, BBox]] = None
    best_score = -1.0

    for i, upper in enumerate(sorted_bands):
        for lower in sorted_bands[i + 1 :]:
            width_ratio = min(upper[2], lower[2]) / max(upper[2], lower[2])
            if width_ratio < 0.6:
                continue

            gap = lower[1] - (upper[1] + upper[3])
            avg_line_h = (upper[3] + lower[3]) / 2
            if gap < 0 or gap > avg_line_h * 2.5:
                continue

            score = lower[1] + width_ratio * 1000
            if score > best_score:
                best_score = score
                best_pair = (upper, lower)

    return best_pair


def _merge_band_pair(
    pair: Tuple[BBox, BBox],
    roi_shape: Tuple[int, int],
    padding_px: int,
) -> BBox:
    roi_h, roi_w = roi_shape
    upper, lower = pair

    x0 = min(upper[0], lower[0])
    y0 = upper[1]
    x1 = max(upper[0] + upper[2], lower[0] + lower[2])
    y1 = lower[1] + lower[3]

    x0 = max(x0 - padding_px, 0)
    y0 = max(y0 - padding_px, 0)
    x1 = min(x1 + padding_px, roi_w)
    y1 = min(y1 + padding_px, roi_h)

    return x0, y0, x1, y1
