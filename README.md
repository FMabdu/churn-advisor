# Customer Churn Prediction & Retention Offer Advisor

ARTI303 Final Project – Programming for Artificial Intelligence.

An application for sales teams that loads and validates customer subscription/billing data,
predicts churn risk (classification), segments customers (clustering), and recommends
tailored retention offers through an interactive Streamlit dashboard.

## Team
| Member | Role |
|---|---|
| Member 1 | Data collection & validation, repo, config, README |
| Member 2 | Data cleaning & preprocessing |
| Member 3 | EDA & visualization |
| Member 4 | AI models (classification + clustering) & recommender |
| Member 5 | Streamlit app & integration |

## Dataset
**Telco Customer Churn** (IBM sample data) – https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it in `data/raw/`.
A small synthetic sample (`data/sample/sample_customers.csv`) is included so the project runs without the download.

## Project structure
```
app.py                 Streamlit entry point
config.yaml            paths, schema, validation rules, thresholds
run_validation.py      runs Load + Validate from the command line
requirements.txt
src/
  logger.py            shared logging setup
  load_data.py         load config + CSV
  validation.py        validation checks and report
  preprocessing.py     cleaning / encoding / export
  eda.py               statistics and plots
  classification.py    churn classifier
  clustering.py        customer segmentation
  recommender.py       retention offer rules
tests/                 pytest tests
data/                  raw/, sample/, processed/, reports/
models/                saved models (joblib)
docs/                  AI usage report, notes
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run
```bash
python run_validation.py         # Load + Validate, saves data/reports/validation_report.json
pytest -v                        # run all tests
streamlit run app.py             # launch the app (once app.py exists)
```

## Workflow
Load → Validate → Clean → Explore → Visualize → Transform → Export → Summary

## Shared naming conventions
- Target column: `Churn` (Yes/No). ID column: `customerID`.
- Every cleaning/processing function takes a DataFrame and returns a DataFrame: `clean_data(df) -> df`.
- Use `from src.logger import get_logger` for logging; never use `print` inside `src/`.
- Paths and thresholds live in `config.yaml`, not in the code.

## Limitations
Single telecom dataset, no time dimension; recommended offers are rule-based heuristics and have not been tested on real customers.

## AI usage
See `docs/AI_Usage_Report.md`.
