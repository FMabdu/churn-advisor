# Customer Churn Prediction & Retention Offer Advisor

ARTI303 Final Project – Programming for Artificial Intelligence.

An application for sales teams that loads and validates customer subscription/billing data,
predicts churn risk (classification), segments customers (clustering), and recommends
tailored retention offers through an interactive Streamlit dashboard.

## Team
| Member | Role |
|---|---|
| [Fatma Abdu] | Data collection & validation, repository, config, README |
| [Munyah Alhajri] | Data cleaning & preprocessing |
| [Rana Althobaiti] | EDA & visualization |
| [Zahraa Almahasnah] | AI models (classification + clustering) & recommender |
| [Jumanah Alsaiari] | Streamlit app & integration |

## Dataset
**Telco Customer Churn** (IBM sample data) – https://www.kaggle.com/datasets/blastchar/telco-customer-churn
License on the Kaggle page: "Data files © Original Authors". Used for educational purposes only.
Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it in `data/raw/` (the file is not
included in this repository). A small synthetic sample (`data/sample/sample_customers.csv`)
is included so the project can start without the download.

## Requirements
Python 3.12 (tested with 3.12.10) and the packages in `requirements.txt`.

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # macOS / Linux
python -m pip install -r requirements.txt
```

## Run
```bash
python run_validation.py         # Load + Validate, saves data/reports/validation_report.json
python run_preprocessing.py      # Clean, transform and export the processed data
python -m pytest -v              # run all tests
streamlit run app.py             # launch the app
```
The app trains the model the first time it is needed, and the "Churn Prediction" page shows
which data it was trained on. For meaningful results, place the Kaggle file in `data/raw/` first.

## App pages
| Page | What it does |
|---|---|
| Upload CSV | Upload a file or use the sample; the file is validated and clear errors are shown |
| Dashboard | Churn rate, tenure and category charts |
| Churn Prediction | Risk level per customer, recommended offers, model metrics, confusion matrix, ROC curve |
| Clustering | Customer segments and their profiles |
| Single Customer Simulator | Enter one customer and get risk and a suggested offer |
| Export | Download the results as CSV |

## Project structure
```
app.py                 Streamlit entry point
config.yaml            paths, schema, validation rules, model and recommender settings
run_validation.py      runs Load + Validate from the command line
run_preprocessing.py   runs the cleaning / transformation pipeline
requirements.txt
src/
  logger.py            shared logging setup
  load_data.py         load config + CSV
  validation.py        validation checks and report
  preprocessing.py     cleaning / feature engineering / encoding / export
  eda.py               statistics and plots
  classification.py    churn classifier and evaluation
  clustering.py        customer segmentation
  recommender.py       rule-based retention offers
  app_pipeline.py      connects the modules for the app
tests/                 pytest tests
data/                  raw/, sample/, processed/, reports/
models/                saved models
docs/                  AI usage reports, data source section
```

## Workflow
Load → Validate → Clean → Explore → Visualize → Transform → Export → Summary

## Conventions
- Target column: `Churn` (Yes/No). ID column: `customerID`.
- Cleaning functions take a DataFrame and return a DataFrame: `clean_data(df) -> df`.
- Use `from src.logger import get_logger` for logging; no `print` inside `src/`.
- Paths and thresholds live in `config.yaml`, not in the code.

## Fairness
Gender and senior-citizen status are excluded from the model (`exclude_features` in `config.yaml`).

## Limitations
Single telecom dataset with no time dimension. Recommended offers are rule-based heuristics
and have not been tested on real customers.

## AI usage
See `docs/AI_Usage_Report.md` and the per-member logs in `docs/`.