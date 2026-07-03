import cv2
import numpy as np
import pytest

from russian_docs_ocr.document_processing.processing.mrz_parser import MRZ_LINE_LENGTH
from russian_docs_ocr.document_processing.processing.mrz_reader import (
    MRZReadResult,
    normalize_ocr_to_mrz_line,
    postprocess_mrz_text,
    read_mrz,
    split_mrz_crop,
)

FMS_LINE1 = "PNRUSIVANOV<<IVAN<SERGEEVICH<<<<<<<<<<<<<<"
FMS_LINE2 = "4601234561RUS5105092M<<<<<<1100620770120<34"


def _make_mrz_crop(
    line1: str = FMS_LINE1,
    line2: str = FMS_LINE2,
    width: int = 1200,
    line_height: int = 36,
    line_gap: int = 10,
    padding: int = 8,
) -> np.ndarray:
    height = line_height * 2 + line_gap + padding * 2
    img = np.full((height, width, 3), 245, dtype=np.uint8)

    y0 = padding
    y1 = y0 + line_height + line_gap
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2

    for index, text in enumerate((line1, line2)):
        y = y0 if index == 0 else y1
        cv2.putText(
            img,
            text,
            (20, y + line_height - 8),
            font,
            scale,
            (15, 15, 15),
            thickness,
            cv2.LINE_AA,
        )

    return img


class TestMRZReaderPostprocess:
    def test_char_substitutions_on_lower_line(self):
        assert postprocess_mrz_text("460 OI8S", line_index=1) == "4600185"
        assert postprocess_mrz_text("PNRUS OIVAN", line_index=0) == "PNRUSOIVAN"
        assert postprocess_mrz_text("4601234561RUS510509", line_index=1) == "4601234561RUS510509"
        assert postprocess_mrz_text("ABC..DEF") == "ABC<<DEF"

    def test_normalize_to_44_chars(self):
        short = "PNRUSIVANOV<<IVAN"
        normalized = normalize_ocr_to_mrz_line(short)
        assert len(normalized) == MRZ_LINE_LENGTH
        assert normalized.endswith("<")

    def test_lower_line_required_fillers_from_ocr(self):
        corrupted = list(FMS_LINE2)
        for index in range(21, 27):
            corrupted[index] = "0"
        corrupted[27] = "1"
        corrupted[41] = "O"

        normalized = normalize_ocr_to_mrz_line("".join(corrupted), line_index=1)
        assert normalized[21:28] == "<<<<<<<"
        assert normalized[41] == "<"


class TestMRZReaderSplit:
    def test_split_returns_two_lines(self):
        crop = _make_mrz_crop()
        lines = split_mrz_crop(crop)

        assert len(lines) == 2
        assert lines[0].shape[0] > 0
        assert lines[1].shape[0] > 0
        assert lines[0].shape[0] + lines[1].shape[0] <= crop.shape[0]

    def test_split_empty_crop(self):
        assert split_mrz_crop(np.array([])) == []


class TestMRZReaderOCR:
    def test_read_mrz_with_mock_ocr(self):
        crop = _make_mrz_crop()
        calls = {"count": 0}

        def mock_ocr(_img: np.ndarray) -> str:
            index = calls["count"]
            calls["count"] += 1
            source = FMS_LINE1 if index < 4 else FMS_LINE2
            chunk_index = index % 4
            chunk_size = len(source) // 4
            start = chunk_index * chunk_size
            end = len(source) if chunk_index == 3 else (chunk_index + 1) * chunk_size
            return source[start:end]

        result = read_mrz(crop, ocr_fn=mock_ocr, num_chunks=4)

        assert isinstance(result, MRZReadResult)
        assert len(result.lines) == 2
        assert len(result.lines[0]) == MRZ_LINE_LENGTH
        assert len(result.lines[1]) == MRZ_LINE_LENGTH
        assert result.lines[0].startswith("PNRUS")
        assert result.lines[1].startswith("460123456")

    def test_read_mrz_invalid_crop(self):
        assert read_mrz(np.zeros((2, 2, 3), dtype=np.uint8), ocr_fn=lambda _img: "") is None

    def test_read_mrz_with_engnums_model(self):
        pytest.importorskip("onnxruntime")
        from russian_docs_ocr.document_processing.pipeline_modules.ocr_engnums.ocr_engnums import OCREngNums

        crop = _make_mrz_crop()
        ocr = OCREngNums(model_format="ONNX", device="cpu", verbose=False)
        result = read_mrz(crop, ocr_engine=ocr, num_chunks=4)

        assert result is not None
        assert len(result.lines) == 2
        assert all(len(line) == MRZ_LINE_LENGTH for line in result.lines)
