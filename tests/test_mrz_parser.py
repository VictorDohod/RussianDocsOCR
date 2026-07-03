import pytest

from russian_docs_ocr.document_processing.processing.mrz_parser import (
    MRZ_LINE_LENGTH,
    check_digit,
    normalize_mrz_line,
    parse_mrz,
    parse_rf_passport_mrz,
    transliterate_to_cyrillic,
)

# Пример нижней строки из приказа ФМС № 279 (§ 2.6), 43 символа в печати
FMS_LINE2_PRINTED = "4601234561RUS5105092M<<<<<<1100620770120<34"
FMS_BIRTH = "510509"
FMS_ISSUE = "100620"
FMS_DEPT = "770120"


def build_rf_line1(surname: str = "IVANOV", given: str = "IVAN<SERGEEVICH") -> str:
    value = f"PNRUS{surname}<<{given}"
    return value.ljust(MRZ_LINE_LENGTH, "<")[:MRZ_LINE_LENGTH]


def build_rf_line2(
    series_prefix: str,
    number: str,
    series_suffix: str,
    birth: str,
    sex: str,
    issue: str,
    department_code: str,
) -> str:
    number_field = f"{series_prefix}{number}"
    optional = f"{series_suffix}{issue}{department_code}<"
    assert len(optional) == 14

    partial = (
        f"{number_field}{check_digit(number_field)}"
        f"RUS"
        f"{birth}{check_digit(birth)}"
        f"{sex}"
        f"<<<<<<"
        f"<"
        f"{optional}{check_digit(optional)}"
    )
    composite = (
        partial[0:10]
        + partial[13:20]
        + partial[21:28]
        + partial[28:43]
    )
    return partial + str(check_digit(composite))


class TestMRZParser:
    def test_fms_official_printed_line2(self):
        """Пример из документации: 43 символа, «<» на поз. 28 восстанавливается."""
        result = parse_rf_passport_mrz([build_rf_line1(), FMS_LINE2_PRINTED])

        assert result.checksum_valid is True
        assert result.errors == []
        assert len(result.raw[1]) == 44
        assert result.parsed.passport_series == "4601"
        assert result.parsed.passport_number == "123456"
        assert result.parsed.birth_date == "1951-05-09"
        assert result.parsed.sex == "M"
        assert result.parsed.issue_date == "2010-06-20"
        assert result.parsed.department_code == "770-120"
        assert result.parsed.lower_line.expiry == "<<<<<<"
        assert result.parsed.lower_line.expiry_check == "<"
        assert result.parsed.lower_line.optional_data == "1100620770120<"

    def test_lower_line_positions(self):
        line2 = build_rf_line2("460", "123456", "1", FMS_BIRTH, "M", FMS_ISSUE, FMS_DEPT)
        result = parse_rf_passport_mrz([build_rf_line1(), line2])
        lower = result.parsed.lower_line

        assert lower.series_number == "460123456"
        assert lower.nationality == "RUS"
        assert lower.birth_date == FMS_BIRTH
        assert lower.sex == "M"
        assert lower.series_last_digit == "1"
        assert lower.issue_date == FMS_ISSUE
        assert lower.department_code == FMS_DEPT
        assert lower.optional_filler == "<"

    def test_full_example_from_normative_doc(self):
        line1 = build_rf_line1(given="IVAN<SERGEEVI3")
        line2 = build_rf_line2("460", "123456", "1", "900101", "M", "100620", "770120")

        result = parse_rf_passport_mrz([line1, line2])

        assert result.checksum_valid is True
        assert result.parsed.surname == "ИВАНОВ"
        assert result.parsed.given_names == "ИВАН СЕРГЕЕВИЧ"
        assert result.parsed.passport_series == "4601"
        assert result.parsed.birth_date == "1990-01-01"
        assert result.parsed.department_code == "770-120"

    def test_transliteration(self):
        assert transliterate_to_cyrillic("IVANOV") == "ИВАНОВ"
        assert transliterate_to_cyrillic("SERGEEVI3") == "СЕРГЕЕВИЧ"

    def test_invalid_expiry_fillers(self):
        line2 = build_rf_line2("460", "123456", "1", "900101", "M", "100620", "770120")
        bad = line2[:21] + "X<<<<<" + line2[27:]
        result = parse_rf_passport_mrz([build_rf_line1(), bad])
        assert result.raw[1][21:28] == "<<<<<<<"
        assert result.checksum_valid is True

    def test_invalid_checksum(self):
        line2 = build_rf_line2("460", "123456", "1", "900101", "M", "100620", "770120")
        bad_line2 = line2[:-1] + ("0" if line2[-1] != "0" else "1")
        result = parse_rf_passport_mrz([build_rf_line1(), bad_line2])
        assert result.checksum_valid is False

    def test_check_digit_birth_date_example(self):
        assert check_digit("510509") == 2

    def test_normalize_padding(self):
        short = "PNRUSIVANOV<<IVAN"
        assert len(normalize_mrz_line(short)) == MRZ_LINE_LENGTH

    def test_enforce_lower_required_fillers(self):
        corrupted = list("4601234561RUS5105092M<<<<<<1100620770120<34")
        for index in range(21, 27):
            corrupted[index] = "0"
        corrupted[27] = "1"
        corrupted[41] = "O"

        from russian_docs_ocr.document_processing.processing.mrz_parser import enforce_required_fillers

        fixed = enforce_required_fillers("".join(corrupted), upper=False)
        assert fixed[21:28] == "<<<<<<<"
        assert fixed[41] == "<"

    def test_enforce_upper_trailing_fillers(self):
        from russian_docs_ocr.document_processing.processing.mrz_parser import enforce_required_fillers

        line = "PNRUSIVANOV<<IVAN<SERGEEVICH" + "0" * 16
        fixed = enforce_required_fillers(line, upper=True)
        assert fixed[28:] == "<" * 16
