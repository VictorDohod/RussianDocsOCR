import numpy as np

from russian_docs_ocr.document_processing.processing.mrz_detector import detect_mrz_zone
from russian_docs_ocr.document_processing.processing.mrz_parser import parse_mrz
from russian_docs_ocr.document_processing.processing.mrz_reader import read_mrz

FMS_LINE1 = "PNRUSIVANOV<<IVAN<SERGEEVICH<<<<<<<<<<<<<<"
FMS_LINE2 = "4601234561RUS5105092M<<<<<<1100620770120<34"


class TestMRZIntegration:
    def test_detector_reader_parser_chain_with_mock_ocr(self):
        from tests.test_mrz_reader import _make_mrz_crop

        page = np.full((1400, 1000, 3), 245, dtype=np.uint8)
        crop = _make_mrz_crop(width=1000)
        y0 = page.shape[0] - crop.shape[0]
        page[y0:, : crop.shape[1]] = crop

        zone = detect_mrz_zone(page)
        assert zone is not None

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

        read_result = read_mrz(zone, ocr_fn=mock_ocr, num_chunks=4)
        assert read_result is not None

        parsed = parse_mrz(read_result.lines)
        assert parsed.checksum_valid is True
        assert parsed.parsed.surname == "ИВАНОВ"

    def test_pipeline_mrz_stage(self):
        from unittest.mock import patch

        from tests.test_mrz_reader import _make_mrz_crop

        from russian_docs_ocr.document_processing.pipeline.pipeline import Pipeline, PipelineResults

        pipeline = Pipeline.__new__(Pipeline)
        pipeline.results = PipelineResults()
        pipeline.ocr_en = None
        img = _make_mrz_crop(width=1000, line_height=36)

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

        with patch(
            "russian_docs_ocr.document_processing.pipeline.pipeline.read_mrz",
            side_effect=lambda crop, ocr_engine=None, **kwargs: read_mrz(crop, ocr_fn=mock_ocr, num_chunks=4),
        ):
            pipeline._mrz(img)

        mrz = pipeline.results.mrz
        assert mrz is not None
        assert mrz["checksum_valid"] is True
        assert mrz["parsed"]["surname"] == "ИВАНОВ"
        assert "raw_ocr" in mrz
        assert mrz["status"] == "ok"

        pipeline.results.meta_results["OCR"] = {
            "Licence_number": "4601123456",
            "Birth_date": "09.05.1951",
            "Issue_date": "20.06.2010",
            "Issue_organisation_code": "770-120",
        }
        pipeline._finalize_mrz()
        assert pipeline.results.mrz["mrz_ocr_match"] is True

        pipeline.results.meta_results["OCR"]["Licence_number"] = "4699999999"
        pipeline._finalize_mrz()
        assert pipeline.results.mrz["mrz_ocr_match"] is False
