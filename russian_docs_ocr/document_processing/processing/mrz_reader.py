"""OCR строк МЧЗ внутреннего паспорта РФ."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol, Sequence, Tuple, Union

import cv2
import numpy as np

from .mrz_parser import (
    MRZ_LINE_COUNT,
    MRZ_LINE_LENGTH,
    _normalize_lower_line,
    normalize_mrz_line,
)

DEFAULT_LINE_CHUNKS = 4
DEFAULT_LINE_GAP_RATIO = 0.15

# Типичные подмены при OCR МЧЗ
_CHAR_FIXES = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "S": "5",
    "B": "8",
}
_FILLER_LIKE = set(".:;|'\"%")

# Нижняя строка: диапазоны позиций (0-based, end exclusive) для цифровых подмен
_LOWER_NUMERIC_RANGES = (
    (0, 10),   # 1–10 серия/номер
    (13, 20),  # 14–20 дата рождения и КЦ
    (28, 42),  # 29–42 доп. данные
    (42, 44),  # 43–44 контрольные цифры
)

BBox = Tuple[int, int, int, int]


class _OCRPredictor(Protocol):
    def predict(self, img: np.ndarray) -> dict:
        ...


@dataclass(frozen=True)
class MRZReadResult:
    lines: List[str]
    raw_ocr: List[str]


def postprocess_mrz_text(text: str, *, line_index: int = 0) -> str:
    """Постобработка OCR: подмены символов и фильтр допустимых знаков МЧЗ."""
    normalized = text.upper().replace(" ", "")
    chars = []
    for char in normalized:
        if char in _FILLER_LIKE:
            chars.append("<")
        elif char.isalnum() or char == "<":
            chars.append(char)

    if line_index == 1:
        for start, end in _LOWER_NUMERIC_RANGES:
            for index in range(start, min(end, len(chars))):
                char = chars[index]
                if char in _CHAR_FIXES:
                    chars[index] = _CHAR_FIXES[char]

    return "".join(chars)


def normalize_ocr_to_mrz_line(text: str, *, line_index: int = 0) -> str:
    """Постобработка и приведение к 44 символам."""
    cleaned = postprocess_mrz_text(text, line_index=line_index)
    if line_index == 0:
        return normalize_mrz_line(cleaned)
    return _normalize_lower_line(cleaned)


def split_mrz_crop(crop: np.ndarray) -> List[np.ndarray]:
    """Разбивает crop зоны МЧЗ на два изображения строк."""
    if crop is None or crop.size == 0:
        return []

    h, w = crop.shape[:2]
    if h < 4 or w < 20:
        return []

    bands = _find_horizontal_bands(crop)
    if len(bands) >= 2:
        pair = _select_mrz_pair(bands)
        if pair:
            return [_crop_band(crop, pair[0]), _crop_band(crop, pair[1])]

    split_y = _find_line_split_y(crop)
    if split_y is not None:
        return [crop[:split_y, :], crop[split_y:, :]]

    mid = h // 2
    return [crop[:mid, :], crop[mid:, :]]


def read_mrz(
    crop: np.ndarray,
    ocr_engine: Optional[_OCRPredictor] = None,
    *,
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
    model_format: str = "ONNX",
    device: str = "cpu",
    num_chunks: int = DEFAULT_LINE_CHUNKS,
) -> Optional[MRZReadResult]:
    """Распознаёт две строки МЧЗ из crop-а."""
    line_images = split_mrz_crop(crop)
    if len(line_images) != MRZ_LINE_COUNT:
        return None

    if ocr_fn is None:
        if ocr_engine is None:
            from ..pipeline_modules.ocr_engnums.ocr_engnums import OCREngNums

            ocr_engine = OCREngNums(model_format=model_format, device=device, verbose=False)
        ocr_fn = _make_engine_ocr_fn(ocr_engine)

    raw_lines = [_ocr_line_image(line_img, ocr_fn, num_chunks=num_chunks) for line_img in line_images]
    normalized = [
        normalize_ocr_to_mrz_line(line, line_index=index)
        for index, line in enumerate(raw_lines)
    ]
    return MRZReadResult(lines=normalized, raw_ocr=raw_lines)


def _make_engine_ocr_fn(ocr_engine: _OCRPredictor) -> Callable[[np.ndarray], str]:
    model_name = getattr(ocr_engine, "model_name", "OCREngNums")

    def _predict(img: np.ndarray) -> str:
        result = ocr_engine.predict(img)
        return result[model_name]["ocr_output"]

    return _predict


def _ocr_line_image(
    line_img: np.ndarray,
    ocr_fn: Callable[[np.ndarray], str],
    *,
    num_chunks: int,
) -> str:
    prepared = _prepare_line_for_ocr(line_img)
    chunks = _split_line_horizontally(prepared, num_chunks=num_chunks)
    return "".join(ocr_fn(chunk) for chunk in chunks)


def _prepare_line_for_ocr(line_img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(line_img, cv2.COLOR_RGB2GRAY) if line_img.ndim == 3 else line_img
    if float(np.mean(gray)) < 127:
        gray = 255 - gray
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)


def _split_line_horizontally(line_img: np.ndarray, *, num_chunks: int) -> List[np.ndarray]:
    if num_chunks <= 1:
        return [line_img]

    _, width = line_img.shape[:2]
    chunk_w = max(width // num_chunks, 1)
    chunks = []
    for index in range(num_chunks):
        x0 = index * chunk_w
        x1 = width if index == num_chunks - 1 else (index + 1) * chunk_w
        chunks.append(line_img[:, x0:x1])
    return chunks


def _crop_band(image: np.ndarray, band: BBox) -> np.ndarray:
    x, y, bw, bh = band
    return image[y : y + bh, x : x + bw]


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
    max_height = h * 0.55
    min_height = max(5, int(h * 0.08))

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


def _find_line_split_y(crop: np.ndarray) -> Optional[int]:
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
    inverted = 255 - gray if float(np.mean(gray)) > 127 else gray
    projection = np.sum(inverted > 128, axis=1)

    if projection.size < 4:
        return None

    threshold = float(projection.max()) * 0.2
    text_rows = np.where(projection > threshold)[0]
    if text_rows.size < 2:
        return None

    gaps = []
    start = text_rows[0]
    prev = text_rows[0]
    for row in text_rows[1:]:
        if row - prev > 1:
            gaps.append((start, prev, row))
            start = row
        prev = row

    if not gaps:
        return None

    _, upper_end, lower_start = max(gaps, key=lambda gap: gap[2] - gap[1])
    gap_size = lower_start - upper_end
    if gap_size < 2 or gap_size > crop.shape[0] * DEFAULT_LINE_GAP_RATIO:
        return None

    return (upper_end + lower_start) // 2
