"""Сводный результат распознавания паспорта: лучшее значение по каждому полю."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .mrz_compare import (
    _digits_only,
    _normalize_mrz_sex,
    _normalize_ocr_sex,
    compare_mrz_with_ocr,
)

_FIELD_SERIES = "серия"
_FIELD_NUMBER = "номер"
_FIELD_ISSUED_BY = "кем_выдан"
_FIELD_ISSUE_DATE = "дата_выдачи"
_FIELD_DEPT_CODE = "код_подразделения"
_FIELD_SURNAME = "фамилия"
_FIELD_FIRST_NAME = "имя"
_FIELD_PATRONYMIC = "отчество"
_FIELD_SEX = "пол"
_FIELD_BIRTH_DATE = "дата_рождения"
_FIELD_BIRTH_PLACE = "место_рождения"

_RESULT_FIELDS = (
    _FIELD_SERIES,
    _FIELD_NUMBER,
    _FIELD_ISSUED_BY,
    _FIELD_ISSUE_DATE,
    _FIELD_DEPT_CODE,
    _FIELD_SURNAME,
    _FIELD_FIRST_NAME,
    _FIELD_PATRONYMIC,
    _FIELD_SEX,
    _FIELD_BIRTH_DATE,
    _FIELD_BIRTH_PLACE,
)


def build_passport_result(
    mrz: Optional[Dict[str, Any]],
    ocr: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Формирует лучший результат и блок валидации по MRZ и визуальному OCR."""
    if not ocr and not (mrz and mrz.get("parsed")):
        return None

    comparison = compare_mrz_with_ocr(mrz, ocr)
    compared = comparison.get("fields") or {}
    parsed = (mrz or {}).get("parsed") or {}
    mrz_trusted = bool(mrz and mrz.get("checksum_valid") and parsed)

    ocr_series, ocr_number = _split_ocr_passport(ocr.get("Licence_number", "") if ocr else "")
    mrz_series = parsed.get("passport_series", "")
    mrz_number = parsed.get("passport_number", "")
    given_names = (parsed.get("given_names") or "").split()
    mrz_first_name = given_names[0] if given_names else ""
    mrz_patronymic = " ".join(given_names[1:]) if len(given_names) > 1 else ""

    candidates = {
        _FIELD_SERIES: (mrz_series, ocr_series, compared.get("licence_number")),
        _FIELD_NUMBER: (mrz_number, ocr_number, compared.get("licence_number")),
        _FIELD_ISSUED_BY: ("", (ocr or {}).get("Issue_organization_ru", ""), None),
        _FIELD_ISSUE_DATE: (
            _format_iso_to_display(parsed.get("issue_date")),
            (ocr or {}).get("Issue_date", ""),
            compared.get("issue_date"),
        ),
        _FIELD_DEPT_CODE: (
            parsed.get("department_code", ""),
            _format_department_code((ocr or {}).get("Issue_organisation_code", "")),
            compared.get("department_code"),
        ),
        _FIELD_SURNAME: (
            parsed.get("surname", ""),
            (ocr or {}).get("Last_name_ru", ""),
            compared.get("full_name"),
        ),
        _FIELD_FIRST_NAME: (
            mrz_first_name,
            (ocr or {}).get("First_name_ru", ""),
            compared.get("full_name"),
        ),
        _FIELD_PATRONYMIC: (
            mrz_patronymic,
            (ocr or {}).get("Middle_name_ru", ""),
            compared.get("full_name"),
        ),
        _FIELD_SEX: (
            _format_sex_display(parsed.get("sex", "")),
            _format_sex_display((ocr or {}).get("Sex_ru", "")),
            compared.get("sex"),
        ),
        _FIELD_BIRTH_DATE: (
            _format_iso_to_display(parsed.get("birth_date")),
            (ocr or {}).get("Birth_date", ""),
            compared.get("birth_date"),
        ),
        _FIELD_BIRTH_PLACE: ("", (ocr or {}).get("Birth_place_ru", ""), None),
    }

    fields: Dict[str, Optional[str]] = {}
    details: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    for field_name in _RESULT_FIELDS:
        mrz_value, ocr_value, match_info = candidates[field_name]
        value, source, note = _pick_best_value(
            mrz_value,
            ocr_value,
            prefer_mrz=mrz_trusted and field_name not in (_FIELD_ISSUED_BY, _FIELD_BIRTH_PLACE),
            match=match_info.get("match") if match_info else None,
        )
        fields[field_name] = value or None
        valid, field_errors = _validate_field(field_name, value)
        details[field_name] = {
            "valid": valid,
            "source": source,
            "mrz": mrz_value or None,
            "ocr": ocr_value or None,
            "match": match_info.get("match") if match_info else None,
            "note": note,
        }
        errors.extend(field_errors)

    if mrz and not mrz_trusted:
        errors.append("МЧЗ не прошла проверку контрольных цифр")
    if comparison.get("errors"):
        errors.extend(comparison["errors"])

    return {
        "fields": fields,
        "validation": {
            "valid": len(errors) == 0,
            "mrz_trusted": mrz_trusted,
            "mrz_ocr_match": comparison.get("mrz_ocr_match", False),
            "details": details,
            "errors": errors,
        },
    }


def _pick_best_value(
    mrz_value: str,
    ocr_value: str,
    *,
    prefer_mrz: bool,
    match: Optional[bool],
) -> Tuple[str, Optional[str], Optional[str]]:
    mrz_value = (mrz_value or "").strip()
    ocr_value = (ocr_value or "").strip()

    if mrz_value and ocr_value:
        if match is True:
            return mrz_value, "mrz+ocr", "match"
        if prefer_mrz:
            return mrz_value, "mrz", "conflict" if match is False else "mrz_preferred"
        return ocr_value, "ocr", "conflict" if match is False else "ocr_preferred"

    if mrz_value:
        return mrz_value, "mrz", None
    if ocr_value:
        return ocr_value, "ocr", None
    return "", None, "missing"


def _split_ocr_passport(licence: str) -> Tuple[str, str]:
    digits = _digits_only(licence)
    if len(digits) >= 10:
        return digits[:4], digits[4:10]
    return "", ""


def _format_iso_to_display(value: Optional[str]) -> str:
    if not value:
        return ""
    parts = value.split("-")
    if len(parts) != 3:
        return value
    year, month, day = parts
    if day == "00" or month == "00":
        return value
    return f"{day}.{month}.{year}"


def _format_department_code(value: str) -> str:
    digits = _digits_only(value)
    if len(digits) == 6:
        return f"{digits[:3]}-{digits[3:]}"
    return value.strip()


def _format_sex_display(value: str) -> str:
    normalized = _normalize_ocr_sex(value) if any(ch in value for ch in "МЖмужжен") else _normalize_mrz_sex(value)
    if normalized == "M":
        return "М"
    if normalized == "F":
        return "Ж"
    return value.strip()


def _validate_field(field_name: str, value: Optional[str]) -> Tuple[bool, List[str]]:
    if not value:
        return False, [f"Поле «{field_name}» не заполнено"]

    if field_name == _FIELD_SERIES:
        valid = len(value) == 4 and value.isdigit()
        return valid, [] if valid else [f"Некорректная серия: {value}"]

    if field_name == _FIELD_NUMBER:
        valid = len(value) == 6 and value.isdigit()
        return valid, [] if valid else [f"Некорректный номер: {value}"]

    if field_name == _FIELD_DEPT_CODE:
        valid = bool(re.fullmatch(r"\d{3}-\d{3}", value)) or (len(_digits_only(value)) == 6)
        return valid, [] if valid else [f"Некорректный код подразделения: {value}"]

    if field_name in (_FIELD_ISSUE_DATE, _FIELD_BIRTH_DATE):
        digits = _digits_only(value)
        valid = len(digits) == 8
        return valid, [] if valid else [f"Некорректная дата в поле «{field_name}»: {value}"]

    if field_name == _FIELD_SEX:
        valid = value in ("М", "Ж", "M", "F")
        return valid, [] if valid else [f"Некорректный пол: {value}"]

    return True, []
