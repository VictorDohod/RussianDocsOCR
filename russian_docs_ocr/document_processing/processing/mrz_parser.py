"""Парсинг МЧЗ внутреннего паспорта РФ (формат PN, приказ ФМС № 279 / МВД № 773)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Sequence, Union


MRZ_LINE_LENGTH = 44
MRZ_LINE_COUNT = 2
_WEIGHTS = (7, 3, 1)

# Нижняя строка — позиции по таблице № 2 (1-based, включительно)
LOWER_SERIES_NUMBER = (1, 9)
LOWER_SERIES_NUMBER_CD = 10
LOWER_NATIONALITY = (11, 13)
LOWER_BIRTH_DATE = (14, 19)
LOWER_BIRTH_DATE_CD = 20
LOWER_SEX = 21
LOWER_EXPIRY = (22, 27)
LOWER_EXPIRY_CD = 28
LOWER_OPTIONAL = (29, 42)
LOWER_OPTIONAL_CD = 43
LOWER_FINAL_CD = 44

# Доп. данные внутри позиций 29–42
OPTIONAL_SERIES_LAST = 29
OPTIONAL_ISSUE_DATE = (30, 35)
OPTIONAL_DEPT_CODE = (36, 41)
OPTIONAL_FILLER = 42

# Позиции (1-based), где по таблице № 2 обязан стоять знак-заполнитель «<»
LOWER_REQUIRED_FILLER_POSITIONS = frozenset(range(22, 29)) | {OPTIONAL_FILLER}

# Типичные ошибки OCR вместо «<» в зоне заполнителей верхней строки
_UPPER_FILLER_MISREADS = set("0OQDIl1.:;|'\"%")

# Таблица «модернизированный клер» (латиница → кириллица)
_CLER_REVERSE: Dict[str, str] = {
    "A": "А",
    "B": "Б",
    "V": "В",
    "G": "Г",
    "D": "Д",
    "E": "Е",
    "2": "Ё",
    "J": "Ж",
    "Z": "З",
    "I": "И",
    "Q": "Й",
    "K": "К",
    "L": "Л",
    "M": "М",
    "N": "Н",
    "O": "О",
    "P": "П",
    "R": "Р",
    "S": "С",
    "T": "Т",
    "U": "У",
    "F": "Ф",
    "H": "Х",
    "C": "Ц",
    "3": "Ч",
    "4": "Ш",
    "W": "Щ",
    "X": "Ъ",
    "Y": "Ы",
    "9": "Ь",
    "6": "Э",
    "7": "Ю",
    "8": "Я",
}


@dataclass(frozen=True)
class LowerLineParsed:
    series_number: str
    series_number_check: str
    nationality: str
    birth_date: str
    birth_date_check: str
    sex: str
    expiry: str
    expiry_check: str
    optional_data: str
    optional_check: str
    final_check: str
    series_last_digit: str
    issue_date: str
    department_code: str
    optional_filler: str


@dataclass(frozen=True)
class MRZParsed:
    document_type: str
    country: str
    surname: str
    given_names: str
    passport_series: str
    passport_number: str
    nationality: str
    birth_date: Optional[str]
    sex: str
    issue_date: Optional[str]
    department_code: str
    lower_line: LowerLineParsed


@dataclass(frozen=True)
class MRZResult:
    raw: List[str]
    parsed: Optional[MRZParsed]
    checksum_valid: bool
    errors: List[str]


def _slice_pos(line: str, start: int, end: int) -> str:
    """Извлечь подстроку по позициям таблицы (1-based, end включительно)."""
    return line[start - 1 : end]


def _slice_pos_single(line: str, position: int) -> str:
    return line[position - 1]


def _clean_mrz_line(line: str) -> str:
    normalized = line.upper().strip().replace(" ", "")
    return "".join(c for c in normalized if c.isalnum() or c == "<")


def normalize_mrz_line(line: str) -> str:
    normalized = _clean_mrz_line(line)
    normalized = enforce_required_fillers(normalized, upper=True)
    if len(normalized) < MRZ_LINE_LENGTH:
        normalized = normalized.ljust(MRZ_LINE_LENGTH, "<")
    return normalized[:MRZ_LINE_LENGTH]


def enforce_required_fillers(line: str, *, upper: bool) -> str:
    """Заменяет символы на «<» в позициях, где по НПА обязан быть заполнитель."""
    padded = line.ljust(MRZ_LINE_LENGTH, "<")[:MRZ_LINE_LENGTH]
    chars = list(padded)

    if upper:
        for index in range(MRZ_LINE_LENGTH - 1, 4, -1):
            char = chars[index]
            if char == "<":
                continue
            if char in _UPPER_FILLER_MISREADS:
                chars[index] = "<"
                continue
            break
        return "".join(chars)

    for position in LOWER_REQUIRED_FILLER_POSITIONS:
        chars[position - 1] = "<"
    return "".join(chars)


def _normalize_lower_line(line: str) -> str:
    """
    Приводит нижнюю строку к 44 символам.

    В печатных примерах приказа иногда отсутствует «<» на позиции 28
    (43 символа): после 6 заполнителей срока (поз. 22–27) сразу идёт цифра серии.
    """
    line = _clean_mrz_line(line)

    if len(line) == 43 and line[21:27] == "<<<<<<" and line[27].isdigit():
        line = line[:27] + "<" + line[27:]

    if len(line) < MRZ_LINE_LENGTH:
        line = line.ljust(MRZ_LINE_LENGTH, "<")
    line = line[:MRZ_LINE_LENGTH]
    return enforce_required_fillers(line, upper=False)


def normalize_mrz_lines(lines: Sequence[str]) -> List[str]:
    if len(lines) != MRZ_LINE_COUNT:
        raise ValueError(f"Ожидается {MRZ_LINE_COUNT} строки МЧЗ, получено {len(lines)}")
    upper = normalize_mrz_line(lines[0])
    lower = _normalize_lower_line(lines[1])
    return [upper, lower]


def _char_value(char: str) -> int:
    if char == "<":
        return 0
    if char.isdigit():
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    raise ValueError(f"Недопустимый символ МЧЗ: {char!r}")


def check_digit(data: str) -> int:
    total = sum(_char_value(c) * _WEIGHTS[i % 3] for i, c in enumerate(data))
    return total % 10


def transliterate_to_cyrillic(text: str) -> str:
    result: List[str] = []
    for char in text:
        if char == "<":
            result.append(" ")
        elif char in _CLER_REVERSE:
            result.append(_CLER_REVERSE[char])
        else:
            result.append(char)
    return " ".join("".join(result).split())


def _parse_yyMMdd(value: str, *, is_birth: bool) -> Optional[str]:
    if len(value) != 6 or not all(c.isdigit() for c in value):
        return None

    yy, mm, dd = int(value[0:2]), int(value[2:4]), int(value[4:6])
    century = 1900 if (is_birth and yy >= 50) else 2000

    if mm == 0 and dd == 0:
        return f"{century + yy:04d}-00-00"
    if mm == 0:
        return None
    if dd == 0:
        return f"{century + yy:04d}-{mm:02d}-00"

    try:
        return date(century + yy, mm, dd).isoformat()
    except ValueError:
        return None


def _format_department_code(code: str) -> str:
    digits = code.replace("<", "")
    if len(digits) == 6 and digits.isdigit():
        return f"{digits[:3]}-{digits[3:]}"
    return digits


def _parse_names(names_field: str) -> tuple[str, str]:
    if "<<" in names_field:
        surname_raw, given_raw = names_field.split("<<", 1)
    else:
        surname_raw, given_raw = names_field, ""

    surname = transliterate_to_cyrillic(surname_raw.rstrip("<"))
    given_names = transliterate_to_cyrillic(given_raw.strip("<"))
    return surname, given_names


def _parse_lower_line(line2: str) -> tuple[LowerLineParsed, List[str]]:
    errors: List[str] = []

    series_number = _slice_pos(line2, *LOWER_SERIES_NUMBER)
    series_number_check = _slice_pos_single(line2, LOWER_SERIES_NUMBER_CD)
    nationality = _slice_pos(line2, *LOWER_NATIONALITY)
    birth_date = _slice_pos(line2, *LOWER_BIRTH_DATE)
    birth_date_check = _slice_pos_single(line2, LOWER_BIRTH_DATE_CD)
    sex = _slice_pos_single(line2, LOWER_SEX)
    expiry = _slice_pos(line2, *LOWER_EXPIRY)
    expiry_check = _slice_pos_single(line2, LOWER_EXPIRY_CD)
    optional_data = _slice_pos(line2, *LOWER_OPTIONAL)
    optional_check = _slice_pos_single(line2, LOWER_OPTIONAL_CD)
    final_check = _slice_pos_single(line2, LOWER_FINAL_CD)

    series_last_digit = _slice_pos_single(line2, OPTIONAL_SERIES_LAST)
    issue_date = _slice_pos(line2, *OPTIONAL_ISSUE_DATE)
    department_code = _slice_pos(line2, *OPTIONAL_DEPT_CODE)
    optional_filler = _slice_pos_single(line2, OPTIONAL_FILLER)

    if not series_number.isdigit():
        errors.append("Позиции 1–9 должны содержать 9 цифр серии и номера")
    if nationality != "RUS":
        errors.append("Позиции 11–13 должны содержать 'RUS'")
    if sex not in ("M", "F"):
        errors.append("Позиция 21 должна содержать 'M' или 'F'")
    if expiry != "<<<<<<":
        errors.append("Позиции 22–27 должны содержать знаки-заполнители '<<<<<<'")
    if expiry_check != "<":
        errors.append("Позиция 28 должна содержать знак-заполнитель '<'")
    if optional_filler != "<":
        errors.append("Позиция 42 должна содержать знак-заполнитель '<'")
    if not series_last_digit.isdigit():
        errors.append("Позиция 29 должна содержать последнюю цифру серии")
    if not issue_date.isdigit():
        errors.append("Позиции 30–35 должны содержать дату выдачи YYMMDD")
    if not department_code.isdigit():
        errors.append("Позиции 36–41 должны содержать 6 цифр кода подразделения")

    lower = LowerLineParsed(
        series_number=series_number,
        series_number_check=series_number_check,
        nationality=nationality,
        birth_date=birth_date,
        birth_date_check=birth_date_check,
        sex=sex,
        expiry=expiry,
        expiry_check=expiry_check,
        optional_data=optional_data,
        optional_check=optional_check,
        final_check=final_check,
        series_last_digit=series_last_digit,
        issue_date=issue_date,
        department_code=department_code,
        optional_filler=optional_filler,
    )
    return lower, errors


def _verify_checksums(lower: LowerLineParsed) -> tuple[bool, List[str]]:
    errors: List[str] = []

    checks = (
        ("series_number", lower.series_number, lower.series_number_check),
        ("birth_date", lower.birth_date, lower.birth_date_check),
        ("optional_data", lower.optional_data, lower.optional_check),
    )
    for field_name, data, expected in checks:
        if expected.isdigit() and check_digit(data) != int(expected):
            errors.append(f"Неверная контрольная цифра: {field_name}")

    composite = (
        lower.series_number + lower.series_number_check
        + lower.birth_date + lower.birth_date_check
        + lower.expiry + lower.expiry_check
        + lower.optional_data + lower.optional_check
    )
    if lower.final_check.isdigit() and check_digit(composite) != int(lower.final_check):
        errors.append("Неверная заключительная контрольная цифра")

    return not errors, errors


def parse_rf_passport_mrz(lines: Sequence[str]) -> MRZResult:
    """Парсит МЧЗ внутреннего паспорта РФ (формат PN)."""
    errors: List[str] = []
    try:
        normalized = normalize_mrz_lines(lines)
    except ValueError as exc:
        return MRZResult(raw=list(lines), parsed=None, checksum_valid=False, errors=[str(exc)])

    line1, line2 = normalized

    if not line1.startswith("PNRUS"):
        errors.append("Верхняя строка должна начинаться с 'PNRUS'")

    lower, lower_errors = _parse_lower_line(line2)
    errors.extend(lower_errors)

    checksum_valid, checksum_errors = _verify_checksums(lower)
    errors.extend(checksum_errors)

    surname, given_names = _parse_names(line1[5:44])

    passport_series = lower.series_number[:3] + lower.series_last_digit
    passport_number = lower.series_number[3:9]

    parsed = MRZParsed(
        document_type=line1[0:2],
        country=line1[2:5],
        surname=surname,
        given_names=given_names,
        passport_series=passport_series,
        passport_number=passport_number,
        nationality=lower.nationality,
        birth_date=_parse_yyMMdd(lower.birth_date, is_birth=True),
        sex=lower.sex,
        issue_date=_parse_yyMMdd(lower.issue_date, is_birth=False),
        department_code=_format_department_code(lower.department_code),
        lower_line=lower,
    )

    return MRZResult(
        raw=normalized,
        parsed=parsed,
        checksum_valid=checksum_valid and not errors,
        errors=errors,
    )


def parse_mrz(lines: Union[str, Sequence[str]]) -> MRZResult:
    if isinstance(lines, str):
        split = [line for line in lines.strip().splitlines() if line.strip()]
        return parse_rf_passport_mrz(split)
    return parse_rf_passport_mrz(lines)


def mrz_to_dict(result: MRZResult) -> dict:
    payload = {
        "raw": result.raw,
        "checksum_valid": result.checksum_valid,
        "errors": result.errors,
    }
    if result.parsed:
        lower = result.parsed.lower_line
        payload["parsed"] = {
            "document_type": result.parsed.document_type,
            "country": result.parsed.country,
            "surname": result.parsed.surname,
            "given_names": result.parsed.given_names,
            "passport_series": result.parsed.passport_series,
            "passport_number": result.parsed.passport_number,
            "nationality": result.parsed.nationality,
            "birth_date": result.parsed.birth_date,
            "sex": result.parsed.sex,
            "issue_date": result.parsed.issue_date,
            "department_code": result.parsed.department_code,
            "lower_line": {
                "series_number": lower.series_number,
                "series_number_check": lower.series_number_check,
                "nationality": lower.nationality,
                "birth_date": lower.birth_date,
                "birth_date_check": lower.birth_date_check,
                "sex": lower.sex,
                "expiry": lower.expiry,
                "expiry_check": lower.expiry_check,
                "optional_data": lower.optional_data,
                "optional_check": lower.optional_check,
                "final_check": lower.final_check,
                "series_last_digit": lower.series_last_digit,
                "issue_date": lower.issue_date,
                "department_code": lower.department_code,
                "optional_filler": lower.optional_filler,
            },
        }
    else:
        payload["parsed"] = None
    return payload
