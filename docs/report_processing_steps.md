## Data Cleaning and Preprocessing

**Input:** IBM Telco Customer Churn dataset, 7,043 rows and 21 columns. About 26.5% of customers churned, so the classes are imbalanced.

### 1. Cleaning
| Issue / check | Action | Found in this dataset |
|---|---|---|
| Blank `TotalCharges` (stored as text) | Converted to numeric; 0 when tenure is 0, otherwise tenure x MonthlyCharges | 11 blanks, all with tenure 0 |
| Exact duplicate rows or repeated `customerID` | Removed (training data only) | 0 |
| Identical values but different `customerID` | Kept, as they can be different customers | 22 |
| Extra spaces, inconsistent letter case | Normalized | Safeguard for uploaded files |
| Out-of-range or non-numeric numbers, unknown categories | Set to missing | Safeguard for uploaded files |
| Rows without a valid `Churn` label | Removed (training data only) | 0 |

Any remaining missing values are imputed by the transformer (median for numbers, most frequent value for categories).

### 2. Feature engineering
- `num_services`: number of the six optional internet services the customer has (0 to 6).
- `tenure_group`: 0-12, 13-24, 25-48 or 49+ months.

### 3. Transformation
- `tenure`, `MonthlyCharges`, `TotalCharges`, `num_services`: standard scaling.
- Text columns: one-hot encoding (one column only for two-value features; unknown values are ignored).
- `SeniorCitizen`: already 0/1.
- `Churn` stays Yes/No in the exported files; the model stage maps it to 1/0. `customerID` is not used as a feature.

### 4. Export and summary
The processed files are not committed to the repository because they are derived from the original dataset.

| File | Content |
|---|---|
| `churn_clean.csv` | 7,043 rows, 23 readable columns (for EDA) |
| `churn_features.csv` | 7,043 rows, 45 numeric features plus `Churn` |
| `processing_summary.json` | Before/after counts |

**Data leakage:** `churn_features.csv` is fitted on the whole dataset and is meant for inspection. For model evaluation, the imputer, scaler and encoder must be fitted on the training split only.

### 5. Reliability
Settings come from `config.yaml`, processing steps are logged, invalid input (empty data, missing columns) raises a clear error, and 12 pytest tests cover the cleaning, transformation and export functions.

### Limitations
- Estimating a blank `TotalCharges` as tenure x MonthlyCharges ignores past price changes.
- Invalid values are replaced rather than corrected from the original source.
