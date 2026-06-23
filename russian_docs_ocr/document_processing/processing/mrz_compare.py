"""Сверка полей МЧЗ с результатами визуального OCR."""

from __future__ import annotations

from typing import Any, Dict, Optional


def _digits_only(value: str) -> str:
    return "".join(char for char in value if char.isdigit())


def _normalize_name(value: str) -> str:
    return " ".join(value.upper().replace("Ё", "Е").split())


def _iso_date_to_digits(value: Optional[str]) -> str:
    if not value:
        return ""
    parts = value.split("-")
    if len(parts) != 3:
        return _digits_only(value)
    year, month, day = parts
    return f"{day}{month}{year}"


def _normalize_ocr_date(value: str) -> str:
    return _digits_only(value)


def _normalize_passport_number(series: str, number: str) -> str:
    return _digits_only(series) + _digits_only(number)


def _normalize_ocr_passport(value: str) -> str:
    return _digits_only(value)


def _normalize_department_code(value: str) -> str:
    return _digits_only(value)


def _normalize_mrz_sex(value: str) -> str:
    return value.strip().upper()


def _normalize_ocr_sex(value: str) -> str:
    normalized = value.upper().strip()
    if "МУЖ" in normalized or normalized.startswith("М"):
        return "M"
    if "ЖЕН" in normalized or normalized.startswith("Ж"):
        return "F"
    if normalized in {"M", "F"}:
        return normalized
    return normalized


def _compare_field(
    field: str,
    mrz_value: Optional[str],
    ocr_value: Optional[str],
    *,
    mrz_normalizer=None,
    ocr_normalizer=None,
) -> Dict[str, Any]:
    left = mrz_value or ""
    right = ocr_value or ""
    if mrz_normalizer and left:
        left = mrz_normalizer(left)
    if ocr_normalizer and right:
        right = ocr_normalizer(right)

    comparable = bool(left) and bool(right)
    return {
        "field": field,
        "mrz_value": mrz_value,
        "ocr_value": ocr_value,
        "match": left == right if comparable else None,
    }


def compare_mrz_with_ocr(mrz: Optional[Dict[str, Any]], ocr: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Сравнивает распознанную МЧЗ с полями визуального OCR."""
    if not mrz:
        return {"mrz_ocr_match": False, "fields": {}, "errors": ["MRZ data missing"]}

    parsed = mrz.get("parsed")
    if not parsed:
        return {
            "mrz_ocr_match": False,
            "fields": {},
            "errors": list(mrz.get("errors") or ["MRZ not parsed"]),
        }

    if not ocr:
        return {"mrz_ocr_match": False, "fields": {}, "errors": ["OCR data missing"]}

    fields = {
        "licence_number": _compare_field(
            "licence_number",
            _normalize_passport_number(parsed.get("passport_series", ""), parsed.get("passport_number", "")),
            _normalize_ocr_passport(ocr.get("Licence_number", "")),
        ),
        "birth_date": _compare_field(
            "birth_date",
            _iso_date_to_digits(parsed.get("birth_date")),
            _normalize_ocr_date(ocr.get("Birth_date", "")),
        ),
        "issue_date": _compare_field(
            "issue_date",
            _iso_date_to_digits(parsed.get("issue_date")),
            _normalize_ocr_date(ocr.get("Issue_date", "")),
        ),
        "department_code": _compare_field(
            "department_code",
            _normalize_department_code(parsed.get("department_code", "")),
            _normalize_department_code(ocr.get("Issue_organisation_code", "")),
        ),
        "sex": _compare_field(
            "sex",
            parsed.get("sex"),
            ocr.get("Sex_ru"),
            mrz_normalizer=_normalize_mrz_sex,
            ocr_normalizer=_normalize_ocr_sex,
        ),
        "full_name": _compare_field(
            "full_name",
            _normalize_name(f"{parsed.get('surname', '')} {parsed.get('given_names', '')}"),
            _normalize_name(
                " ".join(
                    part
                    for part in (
                        ocr.get("Last_name_ru", ""),
                        ocr.get("First_name_ru", ""),
                        ocr.get("Middle_name_ru", ""),
                    )
                    if part
                )
            ),
        ),
    }

    key_fields = ("licence_number", "birth_date", "issue_date", "department_code")
    compared = [fields[name] for name in key_fields if fields[name]["match"] is not None]
    mrz_ocr_match = bool(compared) and all(item["match"] for item in compared)

    return {
        "mrz_ocr_match": mrz_ocr_match,
        "fields": fields,
        "errors": [],
    }


def apply_ocr_comparison(mrz: Dict[str, Any], ocr: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Дополняет блок MRZ результатами сверки с OCR."""
    comparison = compare_mrz_with_ocr(mrz, ocr)
    mrz["mrz_ocr_match"] = comparison["mrz_ocr_match"]
    mrz["ocr_comparison"] = comparison["fields"]
    if comparison["errors"]:
        mrz["errors"] = list(mrz.get("errors") or []) + comparison["errors"]
    return mrz
