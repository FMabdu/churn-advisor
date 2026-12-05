## AI Usage Report

**ARTI303 | Group 7 | Churn Advisor**

**Student:** [Jumanah Alsaiari] | **Member 5 - Streamlit and Integration**

### 1. AI Tool Used

Claude (Anthropic), in the claude.ai chat interface, was used as a supporting tool during the development of the Streamlit application and the integration of the project.

### 2. Prompt Log and Generated Assistance

| # | Request (summary) | Generated assistance |
|---|---|---|
| 1 | Shared the project guidelines and my role, and asked what to do step by step. | A work plan for the app pages, sample data, report, AI Usage Report, and the team rules (branches, `pytest`, `config.yaml`). |
| 2 | How to clone the repository, create my branch, and set up the virtual environment. | Step-by-step instructions for GitHub Desktop, VS Code and `pip install -r requirements.txt`. |
| 3 | Sent `load_data.py`, `validation.py` and `config.yaml`, and asked for the Upload page. | A first version of `app.py` with the sidebar and the Upload page, which loads and validates the file and shows error messages instead of crashing. |
| 4 | Asked for the Dashboard and Export pages. | Code for the summary numbers, three charts, and the CSV download button. |
| 5 | Asked for the Single Customer Simulator form. | A form with the 20 customer fields, using the allowed values from `config.yaml`. |
| 6 | Sent my teammates' modules (`preprocessing`, `classification`, `clustering`, `recommender`, `settings`) and asked how to connect them to the app. | `src/app_pipeline.py` (trains once and scores customers) and the Churn Prediction, Clustering and Simulator pages. |
| 7 | Asked for help with errors in `app.py` (indentation, syntax, blank page, cut-off file). | Explanations of each error and corrected code, including a complete version of `app.py`. |
| 8 | Asked how to take screenshots, commit, push and open a Pull Request. | Step-by-step instructions for Windows screenshots and GitHub Desktop. |
| 9 | Asked for a draft of report section 10 (the Streamlit application) and this AI Usage Report. | A draft of section 10 with figure captions, and a first version of this report. |

### 3. Verification and Corrections

The suggested code was run and tested locally. The Upload page was tested with a file that has missing columns and with an empty file, and both showed clear error messages. The Dashboard showed a warning when no valid file was loaded. All pages were opened with the 7,043-row Telco dataset, and the model training printed real metrics (accuracy 0.74, recall 0.80, ROC-AUC 0.84), which I compared with the numbers shown in the app. `pytest` was run before each commit (15 tests passed), and I checked that the dataset file was not included in the commits.

Corrections made:

- Code pasted in pieces ended up in the wrong place and caused indentation and syntax errors. A long paste was cut off after the Dashboard, so the last four pages were missing. I fixed this by replacing `app.py` with one complete version, then checked it with `python -m py_compile app.py` and by counting the lines.
- A command suggested to check the pages in `app.py` matched unrelated lines, so it was replaced with a more exact one.
- The AI estimated the length of the final `app.py` at about 380 lines, but the real file has 401 lines. I checked the file itself and did not rely on the estimate.
- The AI noticed that one combination in my test form ("No phone service" with Phone service = "Yes") cannot happen in the real data, so I did not rely on that test customer.
- The model is trained inside the app on the first run, because the preprocessor is not saved as a file by the other modules. I listed this as a limitation in the report.

### 4. Student Contribution

[Check this part and edit it so it is true for you.] I set up the repository branch and the environment, ran and tested every page of the app with valid and invalid files, created the bad sample files, took all the screenshots, checked the segment names against the clustering results, connected my teammates' modules to the app, ran `pytest` before every commit, and opened the Pull Request through GitHub. I compiled the report sections and the AI Usage Report. I was responsible for verifying the results and the final submission of my work.
