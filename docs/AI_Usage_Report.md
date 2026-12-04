# AI Usage Report – Member 1 (Data Collection & Validation)

**Tool used:** Claude (Anthropic).

## How AI was used
- **Understanding my role:** I asked Claude to explain my responsibilities and how my part connects to the rest of the project.
- **Code drafts:** Claude generated initial versions of `config.yaml`, `logger.py`, `load_data.py`, `validation.py`, `test_validation.py` and the README structure, based on our project requirements.
- **Troubleshooting:** Claude helped me fix problems while running the project.

## Verification and corrections
- Ran `pytest` (15 tests pass) and ran `run_validation.py` on the real Telco dataset (7,043 rows, 21 columns, 11 blank `TotalCharges` values).
- Fixed a failing test caused by a pandas version difference.

## What I did independently
Downloaded the dataset and wrote and checked its license, set up the environment, created the GitHub repository and uploaded the project, ran and reviewed all the code, wrote the data-source and ethics section, and coordinated the shared naming conventions with the team.
 