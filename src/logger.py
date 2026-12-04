"""إعداد الـ logging المشترك لكل المشروع.

الاستخدام في أي ملف:
    from src.logger import get_logger
    logger = get_logger(__name__)
    logger.info("رسالة")
"""
import logging
import os

_CONFIGURED = False


def setup_logging(level: str = "INFO", log_file: str | None = "logs/app.log") -> None:
    """يضبط الـ logging مرة وحدة: يطبع في الشاشة ويحفظ في ملف."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    handlers = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=handlers,
    )
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """يرجع logger باسم الملف."""
    return logging.getLogger(name)
