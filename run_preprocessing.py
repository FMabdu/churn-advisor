"""تشغيل Clean + Transform + Export + Summary من سطر الأوامر.

    python run_preprocessing.py                 # يستخدم ملف Kaggle في data/raw
    python run_preprocessing.py path/to/file.csv
"""
import json
import os
import sys

from src.load_data import DataLoadError, load_config, load_data
from src.logger import setup_logging
from src.preprocessing import run_preprocessing


def main() -> int:
    config = load_config()
    setup_logging(config["logging"]["level"], config["paths"]["log_file"])

    path = sys.argv[1] if len(sys.argv) > 1 else config["paths"]["raw_data"]
    if not os.path.exists(path):
        print(f"File not found: {path}\nUsing the sample file instead.")
        path = config["paths"]["sample_data"]

    try:
        summary = run_preprocessing(load_data(path), config)
    except (DataLoadError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
