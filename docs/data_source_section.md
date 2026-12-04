# Data Source and Ethics (draft for the report)

**Dataset.** Telco Customer Churn, a sample dataset published by IBM and hosted on Kaggle
(https://www.kaggle.com/datasets/blastchar/telco-customer-churn). It contains about 7,043 customer
records and 21 columns covering demographics, subscribed services, contract and billing details, and a
`Churn` label showing whether the customer left in the last month.

**License / usage conditions.** The Kaggle page lists the license as "Data files © Original Authors". This is not an open license, so we use the data only for this educational project, cite the source, and do not redistribute the original file: the raw CSV is excluded from the GitHub repository (via `.gitignore`) and must be downloaded from Kaggle. The repository includes only a small synthetic sample file created by the team.

**Ethics.** The dataset is public and anonymized (customer IDs are not linked to real people). No personal
or confidential data is uploaded in this project. Sensitive attributes such as gender and senior-citizen
status are not used to decide retention offers, to avoid unfair treatment. 

**Limitations.** (1) Data comes from one telecom company, so results may not generalize. (2) It is a single
snapshot with no time dimension. (3) The classes are imbalanced (about 27% churn). (4) `TotalCharges` is stored
as text and is blank for customers with zero tenure.

**Validation findings.** The raw file contains 7,043 rows and 21 columns. Our validation step (`src/validation.py`) found no fatal errors: all required columns are present, there are no duplicate rows or customer IDs, no non-numeric text in numeric columns, no values outside the expected ranges, and no unexpected category values. One issue was detected: `TotalCharges` contains 11 blank values (stored as a space), all for customers with zero tenure. This is handled in the cleaning step by the Data Cleaning member. The full output is saved in `data/reports/validation_report.json`.