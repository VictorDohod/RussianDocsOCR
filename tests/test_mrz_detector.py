import cv2
import numpy as np
import pytest

from russian_docs_ocr.document_processing.processing.mrz_detector import (
    DEFAULT_FALLBACK_BOTTOM_FRACTION,
    crop_mrz_zone_bottom,
    detect_mrz_zone,
    detect_mrz_zone_with_bbox,
)


def _make_passport_page(
    width: int = 1000,
    height: int = 1400,
    *,
    line_height: int = 28,
    line_gap: int = 8,
    bottom_margin: int = 60,
    side_margin: int = 50,
) -> np.ndarray:
    img = np.full((height, width, 3), 240, dtype=np.uint8)

    y2 = height - bottom_margin
    y1 = y2 - line_height
    y0 = y1 - line_gap - line_height

    cv2.rectangle(img, (side_margin, y0), (width - side_margin, y0 + line_height), (20, 20, 20), -1)
    cv2.rectangle(img, (side_margin, y1), (width - side_margin, y2), (20, 20, 20), -1)
    return img


class TestMRZDetector:
    def test_detect_mrz_zone_none_on_empty(self):
        assert detect_mrz_zone(np.array([])) is None
        assert detect_mrz_zone(None) is None

    def test_fallback_bottom_crop(self):
        img = np.zeros((1000, 800, 3), dtype=np.uint8)
        detection = crop_mrz_zone_bottom(img, bottom_fraction=0.15)

        assert detection is not None
        assert detection.method == "fallback"
        assert detection.crop.shape[0] == 150
        assert detection.crop.shape[1] == 800

    def test_morphology_finds_two_lines(self):
        img = _make_passport_page()
        detection = detect_mrz_zone_with_bbox(img)

        assert detection is not None
        assert detection.method == "morphology"
        assert detection.crop.ndim == 3
        assert detection.crop.shape[1] >= int(img.shape[1] * 0.8)

        expected_h = 28 + 8 + 28
        assert detection.crop.shape[0] <= expected_h + 20
        assert detection.crop.shape[0] >= expected_h - 10

    def test_morphology_tighter_than_fallback(self):
        img = _make_passport_page()
        morph = detect_mrz_zone_with_bbox(img)
        fallback = crop_mrz_zone_bottom(img, bottom_fraction=DEFAULT_FALLBACK_BOTTOM_FRACTION)

        assert morph is not None and fallback is not None
        assert morph.crop.shape[0] < fallback.crop.shape[0]

    def test_detect_mrz_zone_wrapper(self):
        img = _make_passport_page()
        crop = detect_mrz_zone(img)

        assert crop is not None
        assert crop.shape[0] > 0

    def test_bbox_contains_both_lines(self):
        img = _make_passport_page()
        detection = detect_mrz_zone_with_bbox(img)

        assert detection is not None
        x0, y0, x1, y1 = detection.bbox
        assert x0 <= 50
        assert x1 >= img.shape[1] - 50
        assert y1 >= 1340
        assert y1 <= img.shape[0]
        assert y1 - y0 < int(img.shape[0] * DEFAULT_FALLBACK_BOTTOM_FRACTION)

    def test_no_mrz_uses_fallback(self):
        img = np.full((800, 600, 3), 250, dtype=np.uint8)
        detection = detect_mrz_zone_with_bbox(img)

        assert detection is not None
        assert detection.method == "fallback"
        assert detection.crop.shape[0] == int(800 * DEFAULT_FALLBACK_BOTTOM_FRACTION)
