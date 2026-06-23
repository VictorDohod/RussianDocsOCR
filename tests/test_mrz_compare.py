from russian_docs_ocr.document_processing.processing.mrz_compare import (
    apply_ocr_comparison,
    compare_mrz_with_ocr,
)


def _mrz_parsed(**overrides):
    base = {
        "passport_series": "4601",
        "passport_number": "123456",
        "birth_date": "1990-01-01",
        "issue_date": "2010-06-20",
        "department_code": "770-120",
        "sex": "M",
        "surname": "ИВАНОВ",
        "given_names": "ИВАН СЕРГЕЕВИЧ",
    }
    base.update(overrides)
    return {"parsed": base, "checksum_valid": True, "errors": []}


class TestMRZCompare:
    def test_full_match(self):
        result = compare_mrz_with_ocr(
            _mrz_parsed(),
            {
                "Licence_number": "46 01 123456",
                "Birth_date": "01.01.1990",
                "Issue_date": "20.06.2010",
                "Issue_organisation_code": "770-120",
                "Sex_ru": "МУЖ.",
                "Last_name_ru": "ИВАНОВ",
                "First_name_ru": "ИВАН",
                "Middle_name_ru": "СЕРГЕЕВИЧ",
            },
        )

        assert result["mrz_ocr_match"] is True
        assert result["fields"]["licence_number"]["match"] is True
        assert result["fields"]["birth_date"]["match"] is True

    def test_mismatch_number(self):
        result = compare_mrz_with_ocr(
            _mrz_parsed(),
            {
                "Licence_number": "46 01 999999",
                "Birth_date": "01.01.1990",
                "Issue_date": "20.06.2010",
                "Issue_organisation_code": "770-120",
            },
        )

        assert result["mrz_ocr_match"] is False
        assert result["fields"]["licence_number"]["match"] is False

    def test_missing_mrz_parsed(self):
        result = compare_mrz_with_ocr({"parsed": None, "errors": ["checksum"]}, {"Licence_number": "1"})
        assert result["mrz_ocr_match"] is False
        assert result["errors"] == ["checksum"]

    def test_apply_ocr_comparison(self):
        mrz = _mrz_parsed()
        apply_ocr_comparison(
            mrz,
            {
                "Licence_number": "4601123456",
                "Birth_date": "01.01.1990",
                "Issue_date": "20.06.2010",
                "Issue_organisation_code": "770120",
            },
        )

        assert mrz["mrz_ocr_match"] is True
        assert "ocr_comparison" in mrz
