## 10. Streamlit Application and Screenshots

The application (`app.py`) is the interface of Churn Advisor. A user uploads a customer CSV file, and the app validates it, shows the data, predicts which customers are likely to leave, groups customers into segments, and suggests a retention offer for each customer. The app does not contain the AI logic itself. It calls the team's modules: `load_data`, `validation`, `preprocessing`, `classification`, `clustering` and `recommender`. A small module, `src/app_pipeline.py`, connects them. All paths and thresholds are read from `config.yaml`.

**How the workflow runs inside the app**

1. The uploaded file is loaded with `load_data()` and checked with `validate_data()`. A file with fatal problems is rejected with a clear message, and no old results are kept.
2. The first time the Prediction page is opened, the app trains the model once on the Telco Customer Churn dataset (`data/raw/`). The data is cleaned, split into training and test sets, and the preprocessor is fitted on the training part only, to avoid data leakage. The trained objects are cached, so later pages open quickly.
3. Uploaded customers are cleaned with `clean_data(df, training=False)`, so every uploaded row is kept and scored. Each customer gets a churn probability, a segment, a risk level and a recommended offer.
4. The results are stored in the session and reused by the Clustering and Export pages.

### 10.1 Upload page and invalid input handling

The Upload page accepts a CSV file or the built-in sample file. It lists the required columns and shows the number of rows, the number of columns, the validation warnings and a preview of the data. Invalid input is handled without crashing:

- a file with missing columns is rejected, and the missing column names are listed;
- an empty file is rejected with an "empty file" message;
- a file with only warnings (for example, a blank `TotalCharges` value) is accepted, and the warnings are shown, because the cleaning step handles them;
- opening any other page without a valid file shows a warning asking the user to upload one first.

![Missing columns error](screenshots/01_missing_columns_error.png)
*Figure 1. A file with missing columns is rejected and the missing columns are listed.*

![Empty file error](screenshots/02_empty_file_error.png)
*Figure 2. An empty file is rejected with a clear message.*

![Dashboard warning](screenshots/03_dashboard_warning.png)
*Figure 3. Pages that need data show a warning when no valid file is loaded.*

### 10.2 Dashboard

The Dashboard summarizes the uploaded data: the number of customers, the churn rate, the average tenure and the average monthly charges. Three charts show the churn split, the churn rate by a category chosen by the user (for example, contract type), and the churn rate by tenure group.

![Dashboard summary](screenshots/05_dashboard_top.png)
*Figure 4. Dashboard summary numbers and the churn split.*

![Dashboard category chart](screenshots/06_dashboard_category.png)
*Figure 5. Churn rate by category, selected from a drop-down list.*

![Dashboard tenure chart](screenshots/07_dashboard_tenure.png)
*Figure 6. Churn rate by tenure group.*

### 10.3 Churn Prediction

The Prediction page shows the AI results for the uploaded customers.

- A fairness note states that the model does not use `gender` and `SeniorCitizen`, and that these attributes play no role in the retention offers. These attributes are excluded in `config.yaml` (`model.exclude_features`), and the recommender does not receive them.
- The customers are grouped into high, medium and low risk, using the thresholds in `config.yaml`.
- A table lists each customer with the churn probability, the risk level, the segment and the recommended offer, sorted from the highest risk.
- The model quality is shown on a held-out test set (20% of the data, stratified): accuracy, precision, recall, F1 and ROC-AUC, with the confusion matrix, the ROC curve and the most influential features.

**Evaluation results** (Logistic Regression with balanced class weights, trained on the Telco dataset of 7,043 customers, 1,409 test customers):

| Metric | Value |
|---|---|
| Accuracy | 0.74 |
| Precision | 0.50 |
| Recall | 0.80 |
| F1 | 0.62 |
| ROC-AUC | 0.84 |

The confusion matrix on the test set is: 738 customers correctly predicted to stay, 297 predicted to leave who actually stayed, 76 churners who were missed, and 298 churners correctly found.

**Interpretation.** The model finds about 80% of the customers who actually leave (recall), which suits a retention task, where missing a leaving customer costs more than contacting a customer who would have stayed. The price is a lower precision: about half of the customers flagged as likely to leave would have stayed anyway. The ROC-AUC of 0.84 shows that the model separates the two groups well.

[Add here: the number of high, medium and low risk customers from the screenshot, and one sentence about the most influential features shown in the feature chart.]

![Prediction overview](screenshots/11_prediction_overview.png)
*Figure 7. Fairness note and the number of customers in each risk level.*

![Prediction table](screenshots/12_prediction_table.png)
*Figure 8. Customers with churn probability, risk level and recommended offer.*

![Prediction metrics](screenshots/13_prediction_metrics.png)
*Figure 9. Model metrics, confusion matrix and ROC curve on the test set.*

![Feature importance](screenshots/14_prediction_features.png)
*Figure 10. The most influential features and the limitations note.*

### 10.4 Clustering

The Clustering page groups customers into segments with K-Means, using `tenure`, `MonthlyCharges` and `TotalCharges` (k = 4 in `config.yaml`). It shows a profile table (the mean of each feature, the segment size, the real churn rate and the average predicted risk), the number of customers in each segment, and a scatter plot of tenure against monthly charges coloured by segment. The segment names (for example, "Loyal high-value customers") come from `config.yaml` and were checked against the profile table.

[Add here: one or two sentences describing which segment has the highest churn rate and which has the lowest, using the table in the screenshot.]

![Cluster profiles](screenshots/15_clustering_profiles.png)
*Figure 11. Segment profiles with size, churn rate and average predicted risk.*

![Cluster sizes](screenshots/16_clustering_sizes.png)
*Figure 12. Number of customers in each segment.*

![Cluster scatter plot](screenshots/17_clustering_scatter.png)
*Figure 13. Customer segments by tenure and monthly charges.*

### 10.5 Single Customer Simulator

The Simulator contains a form for one customer. After the user clicks "Predict churn risk", the app returns the churn probability, the risk level, the segment and a recommended offer. It uses the same cleaning, model, clustering and recommender as the batch pages, so the result for one customer is consistent with the table. The offers are rule-based: they depend on the risk level, the contract type, the monthly charges and the tenure, never on gender or senior-citizen status.

![Simulator result](screenshots/18_simulator_result.png)
*Figure 14. Churn probability, risk level, segment and recommended offer for one customer.*

### 10.6 Export

The Export page shows a preview of the results and lets the user download them as a CSV file. The file contains the cleaned customer data with the `churn_probability`, `risk_level`, `cluster` and `recommended_offer` columns.

![Export page](screenshots/19_export_results.png)
*Figure 15. Export page with the results preview and the download button.*

### 10.7 Limitations of the application

- The model is trained on one historical public dataset, so its scores are estimates and not certainties. A different customer population may behave differently.
- Precision is about 0.50, so many flagged customers would not have left. The offers are suggestions for a human to review, not automatic decisions.
- The retention offers are fixed rules and have not been tested on real customers, so their effect on churn is unknown.
- The first run of the Prediction page trains the model and takes several seconds. The trained model is not yet stored as a file for the app to load.
- Uploaded files must contain the same 21 columns as the training data, including `Churn`.
