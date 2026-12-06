# HR Data Collection, Cleaning, Analysis and Dashboard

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


---

## Week 2: Statistical analysis of the cleaned data

Descriptive and inferential statistics on `cleaned_hr_data.csv`: distributions and normality, group comparisons (ANOVA, Kruskal-Wallis, t-test, Mann-Whitney, Tukey), correlation with Holm adjustment, attrition analysis, multiple regression for salary, and outlier detection.

| File | Description |
|---|---|
| `03_statistical_analysis.py` | Runs all tests, writes result tables and charts to `analysis_output/` |
| `04_build_excel_workbook.py` | Builds the exported Excel analysis file |
| `week2_analysis_outputs.xlsx` | Live-formula summaries (descriptive, groups, correlation, outliers) plus Python test outputs |

```bash
pip install -r requirements.txt
python 03_statistical_analysis.py
python 04_build_excel_workbook.py
```

Note: imputed salary and engagement values from Week 1 are excluded from the statistics. The data are simulated, so findings demonstrate the method, not facts about a real workforce.


---

## Week 3: Interactive HR dashboard

`hr_dashboard.html` is a single self-contained interactive dashboard (open it in any browser; it works offline). It shows six headline KPIs and seven charts: attrition by department, salary by department, a metric explorer with dropdown, performance rating distribution, correlation heatmap, absence concentration and the hiring/exit trend. Each chart has labels, a legend, annotations and a plain-English takeaway.

| File | Description |
|---|---|
| `hr_dashboard.html` | The interactive dashboard |
| `05_build_dashboard.py` | Builds the dashboard from `cleaned_hr_data.csv` using pandas and Plotly |

```bash
pip install -r requirements.txt
python 05_build_dashboard.py
```

Data are simulated; imputed salary and engagement values are excluded.
