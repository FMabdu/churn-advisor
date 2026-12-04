"""التحقق من صحة البيانات (Validate).

الدالة الرئيسية: validate_data(df, config) -> dict
- الأخطاء القاتلة (errors): ملف فارغ، أعمدة ناقصة  => البيانات غير صالحة.
- التحذيرات (warnings): قيم مفقودة، تكرار، قيم خارج المدى... => نكملها وسيعالجها التنظيف.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


class ValidationError(Exception):
    """يُرفع عند وجود أخطاء قاتلة في البيانات."""


def _as_missing(series: pd.Series) -> pd.Series:
    """يعتبر النص الفارغ أو المسافات 'قيمة مفقودة' (مثل TotalCharges في Telco)."""
    if series.dtype == object or str(series.dtype).startswith("str"):
        return series.isna() | series.astype(str).str.strip().eq("")
    return series.isna()


def check_required_columns(df: pd.DataFrame, schema: dict) -> list[str]:
    """يرجع قائمة الأعمدة المطلوبة غير الموجودة."""
    return [c for c in schema if c not in df.columns]


def check_missing_values(df: pd.DataFrame) -> dict[str, int]:
    """عدد القيم المفقودة لكل عمود (فقط الأعمدة التي فيها نقص)."""
    result = {c: int(_as_missing(df[c]).sum()) for c in df.columns}
    return {c: n for c, n in result.items() if n > 0}


def check_duplicates(df: pd.DataFrame, id_column: str | None = None) -> dict:
    """عدد الصفوف المكررة، وتكرار معرّف العميل إن وُجد."""
    out = {"duplicate_rows": int(df.duplicated().sum())}
    if id_column and id_column in df.columns:
        out["duplicate_ids"] = int(df[id_column].duplicated().sum())
    return out


def check_types(df: pd.DataFrame, schema: dict) -> dict[str, int]:
    """الأعمدة الرقمية: كم قيمة غير مفقودة لا يمكن تحويلها لرقم؟"""
    bad = {}
    for col, kind in schema.items():
        if kind != "numeric" or col not in df.columns:
            continue
        present = df[col][~_as_missing(df[col])]
        converted = pd.to_numeric(present, errors="coerce")
        n_bad = int(converted.isna().sum())
        if n_bad:
            bad[col] = n_bad
    return bad


def check_ranges(df: pd.DataFrame, ranges: dict) -> dict[str, int]:
    """كم قيمة خارج المدى المنطقي (مثل عمر سالب أو رسوم سالبة)."""
    out = {}
    for col, rule in ranges.items():
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        lo, hi = rule.get("min"), rule.get("max")
        mask = pd.Series(False, index=values.index)
        if lo is not None:
            mask |= values < lo
        if hi is not None:
            mask |= values > hi
        if int(mask.sum()):
            out[col] = int(mask.sum())
    return out


def check_allowed_values(df: pd.DataFrame, allowed: dict) -> dict[str, list]:
    """قيم غير متوقعة في الأعمدة المحدودة (مثل Contract = 'Weekly')."""
    out = {}
    for col, valid in allowed.items():
        if col not in df.columns:
            continue
        values = df[col][~_as_missing(df[col])].astype(str).str.strip()
        unexpected = sorted(set(values) - set(valid))
        if unexpected:
            out[col] = unexpected
    return out


def validate_data(df: pd.DataFrame, config: dict, raise_on_error: bool = False) -> dict:
    """يشغّل كل الفحوصات ويرجع تقرير.

    التقرير: {"is_valid", "errors", "warnings", "details"}
    raise_on_error=True يرفع ValidationError إذا فيه أخطاء قاتلة.
    """
    errors: list[str] = []
    warnings: list[str] = []
    details: dict = {"n_rows": int(len(df)), "n_columns": int(df.shape[1])}

    if df is None or df.empty:
        errors.append("البيانات فارغة.")
    else:
        schema = config.get("schema", {})
        missing_cols = check_required_columns(df, schema)
        if missing_cols:
            errors.append(f"أعمدة مطلوبة ناقصة: {', '.join(missing_cols)}")
            details["missing_columns"] = missing_cols

        details["missing_values"] = check_missing_values(df)
        details["duplicates"] = check_duplicates(df, config.get("dataset", {}).get("id_column"))
        details["bad_types"] = check_types(df, schema)
        details["out_of_range"] = check_ranges(df, config.get("ranges", {}))
        details["unexpected_values"] = check_allowed_values(df, config.get("allowed_values", {}))

        if details["missing_values"]:
            warnings.append(f"قيم مفقودة في: {details['missing_values']}")
        if any(details["duplicates"].values()):
            warnings.append(f"صفوف/معرفات مكررة: {details['duplicates']}")
        if details["bad_types"]:
            warnings.append(f"قيم غير رقمية في أعمدة رقمية: {details['bad_types']}")
        if details["out_of_range"]:
            warnings.append(f"قيم خارج المدى المنطقي: {details['out_of_range']}")
        if details["unexpected_values"]:
            warnings.append(f"قيم غير متوقعة: {details['unexpected_values']}")

    report = {"is_valid": not errors, "errors": errors, "warnings": warnings, "details": details}
    logger.info("Validation finished: valid=%s, %d errors, %d warnings",
                report["is_valid"], len(errors), len(warnings))
    if errors and raise_on_error:
        raise ValidationError("; ".join(errors))
    return report


def save_validation_report(report: dict, path: str) -> None:
    """يحفظ التقرير كملف JSON (للتقرير النهائي والـ README)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info("Validation report saved to %s", path)
