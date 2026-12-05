## Member 5: Streamlit and Integration

**Tool used:** Claude (Anthropic), in the claude.ai chat interface.

**Purpose:** step-by-step help with Git and GitHub Desktop, writing and debugging `app.py` and `src/app_pipeline.py`, and drafting report text. The AI was used as an assistant. The code was run, tested and checked by the member.

### Prompt log

| # | What I asked (summary) | What the AI generated | How I verified it / what I corrected |
|---|---|---|---|
| 1 | Explained the project guidelines and my part (Streamlit and Integration), and asked what to do step by step. | A work plan: the app pages, sample data, the report, the AI Usage Report, and the team rules (branches, `pytest`, `config.yaml`). | Compared the plan with the project guidelines and the team table. |
| 2 | How to clone the repository, create a branch, and set up a virtual environment. | Instructions for GitHub Desktop, VS Code and `pip install -r requirements.txt`. | Followed them. Checked that the branch `girl5-streamlit` was active, that Streamlit was installed (`pip show streamlit`), and that `venv/` is in `.gitignore`. |
| 3 | Asked for the Upload page, after sending `load_data.py`, `validation.py` and `config.yaml`. | A first version of `app.py` with a sidebar and an Upload page that calls `load_data()` and `validate_data()`, and shows errors instead of crashing. | Ran it with the sample file. Tested a file with missing columns and an empty file. Both showed clear error messages, and the Dashboard showed the "upload first" warning. Took screenshots as evidence. |
| 4 | Asked for the Dashboard and Export pages. | Code for summary metrics, three charts, and a CSV download button. | Ran each page with the sample data and downloaded the CSV file to check that it opened correctly. |
| 5 | Asked for the Single Customer Simulator form. | A form with all 20 customer fields, built from the allowed values in `config.yaml`. | Filled in the form and checked the result. The AI also pointed out that "No phone service" with Phone service = "Yes" is an impossible combination in the real data. |
| 6 | After my teammates' code was merged, I sent `preprocessing.py`, `classification.py`, `clustering.py`, `recommender.py`, `settings.py` and `config.yaml`, and asked how to connect them. | `src/app_pipeline.py` (trains once, scores customers) and the Churn Prediction, Clustering and Simulator pages. | Checked it against the function signatures in my teammates' files. Ran the training from the terminal, which printed real metrics (accuracy 0.74, recall 0.80, ROC-AUC 0.84) on the Telco dataset. Opened every page with the 7,043-row file. |
| 7 | Asked for help with several errors in `app.py`: an `IndentationError`, a `SyntaxError`, a blank page, and a cut-off file. | Explanations and corrected code. | Read the error messages and fixed the indentation. Found that a long paste had been cut off after the Dashboard, so the last four pages were missing. Replaced the file with a complete version, then checked it with `python -m py_compile app.py` and by counting the lines (401). |
| 8 | Asked how to take screenshots and commit and push. | Step-by-step instructions for Windows screenshots, GitHub Desktop commits, and Pull Requests. | Followed them. Ran `pytest` (15 passed) before each commit. Checked that the Telco CSV was not in the list of changed files. |
| 9 | Asked for a draft of report section 10 (the Streamlit application). | A draft with a caption for each screenshot and an evaluation table. | Checked the numbers against my own run and my screenshots. Filled in the results that depend on my screenshots (risk counts, segment descriptions) and corrected the screenshot file names. |

### Corrections of AI suggestions

- A terminal command suggested to find the page blocks in `app.py` (`findstr` with `"elif page =="`) matched unrelated lines, so it did not prove anything. A better command (`Select-String ... -SimpleMatch`) was used instead.
- The AI estimated that the finished `app.py` would be about 380 lines. The real file has 401 lines. The estimate was not used for any decision after it was checked.
- The first versions of the code were pasted in several pieces, and the pieces were placed in the wrong parts of the file. This caused indentation errors. It was fixed by replacing the whole file with one complete version.
- The model is trained inside the app on the first run, because my teammates' code does not save the preprocessor. This is listed as a limitation in the report.

### What I implemented and checked independently

[Write this part in your own words. Examples of things to include if they are true: set up the repository, branch and environment; ran and tested every page; created the bad sample files (`sample_missing_column.csv`, `sample_empty.csv`); took all screenshots; checked the segment names against the Clustering table; ran `pytest` before every commit; opened the Pull Request; compiled the report and this AI Usage Report.]

---

## Template for the other members (copy this for each member)

## Member [number]: [Name and role]

**Tool used:** [tool name and version, for example Claude, ChatGPT, GitHub Copilot]

**Purpose:** [what you used it for]

### Prompt log

| # | What I asked (summary) | What the AI generated | How I verified it / what I corrected |
|---|---|---|---|
| 1 | | | |
| 2 | | | |

### Corrections of AI suggestions

- [A mistake or weak suggestion you found, and what you did about it]

### What I implemented and checked independently

[In your own words]

If no AI tool was used, write: "No generative AI tools were used by this member."
