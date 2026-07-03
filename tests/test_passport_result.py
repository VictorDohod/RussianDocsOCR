from russian_docs_ocr.document_processing.processing.passport_result import build_passport_result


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
    return {"parsed": base, "checksum_valid": True, "errors": [], "status": "ok"}


def _full_ocr(**overrides):
    base = {
        "Licence_number": "46 01 123456",
        "Birth_date": "01.01.1990",
        "Issue_date": "20.06.2010",
        "Issue_organisation_code": "770-120",
        "Sex_ru": "МУЖ.",
        "Last_name_ru": "ИВАНОВ",
        "First_name_ru": "ИВАН",
        "Middle_name_ru": "СЕРГЕЕВИЧ",
        "Issue_organization_ru": "ОТДЕЛ УФМС РОССИИ",
        "Birth_place_ru": "Г. МОСКВА",
    }
    base.update(overrides)
    return base


class TestPassportResult:
    def test_full_match(self):
        result = build_passport_result(_mrz_parsed(), _full_ocr())

        assert result is not None
        assert result["validation"]["valid"] is True
        assert result["validation"]["mrz_ocr_match"] is True
        assert result["fields"]["серия"] == "4601"
        assert result["fields"]["номер"] == "123456"
        assert result["fields"]["фамилия"] == "ИВАНОВ"
        assert result["fields"]["имя"] == "ИВАН"
        assert result["fields"]["отчество"] == "СЕРГЕЕВИЧ"
        assert result["fields"]["пол"] == "М"
        assert result["fields"]["дата_рождения"] == "01.01.1990"
        assert result["fields"]["дата_выдачи"] == "20.06.2010"
        assert result["fields"]["код_подразделения"] == "770-120"
        assert result["fields"]["кем_выдан"] == "ОТДЕЛ УФМС РОССИИ"
        assert result["fields"]["место_рождения"] == "Г. МОСКВА"

    def test_prefers_mrz_on_conflict(self):
        result = build_passport_result(
            _mrz_parsed(),
            _full_ocr(Licence_number="46 01 999999"),
        )

        assert result["fields"]["номер"] == "123456"
        assert result["validation"]["details"]["номер"]["note"] == "conflict"

    def test_ocr_only_without_mrz(self):
        result = build_passport_result(None, _full_ocr())

        assert result["fields"]["серия"] == "4601"
        assert result["fields"]["номер"] == "123456"
        assert result["validation"]["mrz_trusted"] is False

    def test_missing_fields_not_valid(self):
        result = build_passport_result(_mrz_parsed(), {"Licence_number": "4601123456"})

        assert result["validation"]["valid"] is False
        assert any("кем_выдан" in err for err in result["validation"]["errors"])
