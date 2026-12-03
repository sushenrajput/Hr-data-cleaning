# HR Data Collection and Cleaning

A reproducible Python workflow that simulates a messy HR dataset and cleans, validates and documents it.

## What this project does
1. **Simulates** 1,065 employee records (17 columns: identity, job, salary, performance, engagement, absence) and injects realistic problems: duplicates, missing values, inconsistent labels, mixed date formats, salaries stored as text and impossible values.
2. **Cleans** the data in 11 documented steps: text standardisation, placeholder-to-NaN conversion, category mapping, type fixing, duplicate removal, range and logic validation, missing-value handling, derived features, validation and export.
3. **Validates** the result with 14 automated consistency checks (all pass) and summary statistics.

## Files
| File | Description |
|---|---|
| `01_generate_raw_data.py` | Creates the simulated dirty dataset (seeded, reproducible) |
| `02_clean_hr_data.py` | Fully commented cleaning and validation script |
| `raw_hr_data.csv` | Input: raw data with problems (1,065 rows) |
| `cleaned_hr_data.csv` | Output: cleaned dataset (1,000 rows, 21 columns) |
| `cleaning_audit_log.csv` | One line per cleaning action with rows affected |
| `validation_summary.txt` | Checks, statistics and distributions |

## How to run
```bash
pip install -r requirements.txt
python 01_generate_raw_data.py
python 02_clean_hr_data.py
```

## Key decisions
- Missing salary is filled with the median of the same job title and flagged (`salary_imputed`).
- Missing engagement scores are filled with the department median and flagged (`engagement_imputed`).
- Performance ratings are left blank when missing, because a rating is a manager's judgement and should not be invented.
- Invalid values (for example negative salary, future hire date) are set to missing, never silently altered.

All data is simulated; no real employee information is used.
