"""تحميل الإعدادات والبيانات من ملف CSV."""
from __future__ import annotations

import pandas as pd
import yaml

from src.logger import get_logger

logger = get_logger(__name__)


class DataLoadError(Exception):
    """يُرفع عندما يفشل تحميل الملف (غير موجود، فارغ، تالف...)."""


def load_config(path: str = "config.yaml") -> dict:
    """يقرأ ملف config.yaml ويرجعه كـ dictionary."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise DataLoadError(f"ملف الإعدادات غير موجود: {path}") from exc
    except yaml.YAMLError as exc:
        raise DataLoadError(f"ملف الإعدادات فيه خطأ في الصياغة: {exc}") from exc
    logger.info("Config loaded from %s", path)
    return config


def load_data(source) -> pd.DataFrame:
    """يحمل ملف CSV ويرجع DataFrame.

    source: مسار الملف (نص) أو ملف مرفوع من Streamlit (file-like object).
    يرفع DataLoadError برسالة واضحة عند أي مشكلة.
    """
    try:
        df = pd.read_csv(source)
    except FileNotFoundError as exc:
        logger.error("File not found: %s", source)
        raise DataLoadError(f"الملف غير موجود: {source}") from exc
    except pd.errors.EmptyDataError as exc:
        logger.error("Empty file: %s", source)
        raise DataLoadError("الملف فارغ.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        logger.error("Cannot parse file: %s", exc)
        raise DataLoadError("تعذر قراءة الملف. تأكد أنه CSV صحيح.") from exc

    if df.empty:
        raise DataLoadError("الملف يحتوي على عناوين أعمدة فقط بدون صفوف.")

    # تنظيف مسافات زائدة في أسماء الأعمدة
    df.columns = df.columns.str.strip()
    logger.info("Loaded data: %d rows, %d columns", *df.shape)
    return df
