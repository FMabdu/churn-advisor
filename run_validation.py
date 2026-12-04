"""تشغيل مرحلتي Load + Validate من سطر الأوامر.

    python run_validation.py                 # يستخدم ملف Kaggle في data/raw
    python run_validation.py path/to/file.csv
"""
import os
import sys

from src.load_data import DataLoadError, load_config, load_data
from src.logger import setup_logging
from src.validation import save_validation_report, validate_data


def main() -> int:
    config = load_config()
    setup_logging(config["logging"]["level"], config["paths"]["log_file"])

    path = sys.argv[1] if len(sys.argv) > 1 else config["paths"]["raw_data"]
    if not os.path.exists(path):
        print(f"الملف غير موجود: {path}\nسنستخدم ملف العينة بدلًا منه.")
        path = config["paths"]["sample_data"]

    try:
        df = load_data(path)
    except DataLoadError as exc:
        print(f"خطأ في التحميل: {exc}")
        return 1

    report = validate_data(df, config)
    save_validation_report(report, config["paths"]["validation_report"])

    print(f"\nالصفوف: {report['details']['n_rows']} | الأعمدة: {report['details']['n_columns']}")
    print("صالحة؟", report["is_valid"])
    for e in report["errors"]:
        print("خطأ:", e)
    for w in report["warnings"]:
        print("تحذير:", w)
    return 0 if report["is_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
