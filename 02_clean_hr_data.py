"""
02_clean_hr_data.py
===================
PURPOSE
    Import, clean and validate the raw HR dataset produced by
    01_generate_raw_data.py. Every step is commented and every change is
    counted, so the cleaning process is fully documented and reproducible.

PIPELINE (the order matters!)
    Step 1  Import & profile the raw data
    Step 2  Standardise text (trim whitespace, fix case)
    Step 3  Convert "fake missing" tokens (N/A, -, ?, NULL ...) to real NaN
    Step 4  Standardise categorical labels (department, gender, status, location)
    Step 5  Fix data types (dates, numbers, ratings)
    Step 6  Detect and remove duplicates
    Step 7  Detect incorrect values (range + logical-consistency rules)
    Step 8  Handle missing values (impute where defensible, flag everything)
    Step 9  Feature engineering (age, tenure)
    Step 10 Validate the cleaned dataset
    Step 11 Export cleaned data + audit log + validation report

OUTPUTS
    cleaned_hr_data.csv        cleaned dataset
    cleaning_audit_log.csv     one line per cleaning action
    validation_summary.txt     before/after statistics and checks
    cleaning_stats.json        numbers used in the Word report
"""

import json
import re

import numpy as np
import pandas as pd

REFERENCE_DATE = pd.Timestamp("2026-12-01")   # "today" for validation rules
audit = []                                     # list of dicts -> audit log


def log(step, issue, column, rows_affected, action):
    """Record a cleaning action so the process is traceable."""
    audit.append({"step": step, "issue": issue, "column": column,
                  "rows_affected": int(rows_affected), "action": action})
    print(f"[{step}] {issue} | {column} | {int(rows_affected)} rows | {action}")


# ==========================================================================
# STEP 1 - IMPORT & PROFILE
# ==========================================================================
# dtype=str: read EVERYTHING as text first. If we let pandas guess, a column
# like salary that contains "$65,000" would silently become text anyway and
# mixed dates could be mis-parsed. Reading as text keeps full control.
# keep_default_na=False: stops pandas from hiding tokens like "N/A" - we want
# to find and count them ourselves in Step 3.
raw = pd.read_csv("raw_hr_data.csv", dtype=str, keep_default_na=False)
df = raw.copy()
stats = {"raw_rows": len(raw), "raw_columns": raw.shape[1]}
print(f"Imported {len(raw)} rows x {raw.shape[1]} columns")

# ==========================================================================
# STEP 2 - STANDARDISE TEXT
# ==========================================================================
# Trim leading/trailing spaces and collapse repeated inner spaces in every column.
for col in df.columns:
    before = df[col].copy()
    df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    changed = (before != df[col]).sum()
    if changed:
        log("2", "Extra whitespace", col, changed, "Trimmed / collapsed spaces")

# Names -> Title Case ("  RITU " -> "Ritu"); email -> lower case.
for col in ["first_name", "last_name"]:
    before = df[col].copy()
    df[col] = df[col].str.title()
    log("2", "Inconsistent name casing", col, (before != df[col]).sum(), "Converted to Title Case")
before = df["email"].copy()
df["email"] = df["email"].str.lower()
log("2", "Inconsistent email casing", "email", (before != df["email"]).sum(), "Converted to lower case")
df["employee_id"] = df["employee_id"].str.upper()   # IDs: upper case

# ==========================================================================
# STEP 3 - "FAKE" MISSING VALUES -> REAL NaN
# ==========================================================================
# Real exports use many placeholders for "missing". Left as text they would
# break numeric conversion and hide true missingness.
MISSING_TOKENS = {"", "n/a", "na", "null", "none", "nan", "-", "?"}
for col in df.columns:
    mask = df[col].str.lower().isin(MISSING_TOKENS)
    if mask.sum():
        df.loc[mask, col] = np.nan
        # termination_date is legitimately blank for current employees, so it is
        # converted silently and not reported as a data-quality problem.
        if col != "termination_date":
            log("3", "Placeholder for missing value", col, mask.sum(), "Converted to NaN")

# ==========================================================================
# STEP 4 - STANDARDISE CATEGORICAL LABELS
# ==========================================================================
# Map every observed variant to ONE canonical label. Mapping dictionaries are
# explicit (not fuzzy) so each decision is auditable. Unmapped values are
# reported rather than silently kept.
DEPT_MAP = {
    "hr": "Human Resources", "h.r.": "Human Resources", "human resources": "Human Resources",
    "engineering": "Engineering", "eng": "Engineering",
    "sales": "Sales", "sale": "Sales",
    "finance": "Finance", "fin.": "Finance",
    "marketing": "Marketing", "mktg": "Marketing",
    "it": "IT Support", "it support": "IT Support", "i.t. support": "IT Support",
}
GENDER_MAP = {"m": "Male", "male": "Male", "f": "Female", "female": "Female",
              "nb": "Non-binary", "non binary": "Non-binary", "non-binary": "Non-binary"}
STATUS_MAP = {"active": "Active", "terminated": "Terminated", "on leave": "On Leave"}
LOCATION_MAP = {"lucknow": "Lucknow", "delhi": "Delhi", "mumbai": "Mumbai",
                "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
                "hyderabad": "Hyderabad", "pune": "Pune"}

for col, mapping in [("department", DEPT_MAP), ("gender", GENDER_MAP),
                     ("employment_status", STATUS_MAP), ("location", LOCATION_MAP)]:
    before = df[col].copy()
    df[col] = df[col].str.lower().map(mapping).where(df[col].notna())
    unmapped = df[col].isna() & before.notna()
    changed = ((before != df[col]) & before.notna() & ~unmapped).sum()
    log("4", "Inconsistent category labels", col, changed,
        f"Mapped variants to canonical labels ({df[col].nunique()} unique values remain)")
    if unmapped.sum():
        log("4", "Unrecognised category", col, unmapped.sum(), "Set to NaN for review")

# ==========================================================================
# STEP 5 - FIX DATA TYPES
# ==========================================================================
# 5a. Dates: the column mixes four formats. We try each explicit format in
# turn (day-first, NEVER month-first, to avoid the 03/04 ambiguity).
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%B %d, %Y"]


def parse_date(value):
    if pd.isna(value):
        return pd.NaT
    for fmt in DATE_FORMATS:
        try:
            return pd.to_datetime(value, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.NaT


for col in ["date_of_birth", "hire_date", "termination_date"]:
    had_value = df[col].notna()
    df[col] = df[col].map(parse_date)
    failed = had_value & df[col].isna()
    log("5", "Mixed date formats", col, had_value.sum() - failed.sum(),
        "Parsed 4 formats into one datetime type (YYYY-MM-DD)")
    if failed.sum():
        log("5", "Unparseable date", col, failed.sum(), "Set to NaT")

# 5b. Salary: strip currency symbols / commas / "Rs." then convert to number.
def to_number(series):
    cleaned = series.str.replace(r"[^\d.\-]", "", regex=True)   # keep digits . -
    return pd.to_numeric(cleaned, errors="coerce")


needs_fix = df["salary"].notna() & df["salary"].str.contains(r"[^\d]", regex=True, na=False)
df["salary"] = to_number(df["salary"])
log("5", "Salary stored as text ($, Rs., commas, '.0')", "salary", needs_fix.sum(), "Converted to numeric")

# 5c. Other numeric columns
for col in ["bonus_pct", "engagement_score", "absence_days"]:
    df[col] = to_number(df[col])
log("5", "Numeric columns stored as text", "bonus_pct/engagement_score/absence_days",
    len(df), "Converted to numeric")

# 5d. Performance rating: some are words ("Good"), some "4.0".
RATING_WORDS = {"poor": 1, "below average": 2, "average": 3, "good": 4, "excellent": 5}
words = df["performance_rating"].str.lower().isin(RATING_WORDS)
# (pandas 3 keeps this column as text, so we write the numbers back as strings
#  and convert the whole column to numeric on the next line)
df.loc[words, "performance_rating"] = (
    df.loc[words, "performance_rating"].str.lower().map(RATING_WORDS).astype(int).astype(str))
log("5", "Rating given as text", "performance_rating", words.sum(), "Mapped Poor..Excellent to 1..5")
df["performance_rating"] = pd.to_numeric(df["performance_rating"], errors="coerce")

# ==========================================================================
# STEP 6 - DUPLICATES
# ==========================================================================
# Because Steps 2-5 already standardised formats, "near" duplicates (same
# person, different case/format) are now identical to the original and are
# detectable. Detecting duplicates BEFORE cleaning would have missed them.
n_before = len(df)
exact = df.duplicated(keep=False).sum()
df = df.drop_duplicates(keep="first")
log("6", "Exact duplicate rows (after standardising)", "ALL", n_before - len(df), "Removed")

# Any employee_id still appearing twice? Keep the most complete record.
df["_filled"] = df.notna().sum(axis=1)
dup_ids = df["employee_id"].duplicated(keep=False).sum()
df = df.sort_values(["employee_id", "_filled"], ascending=[True, False])
n_before = len(df)
df = df.drop_duplicates(subset="employee_id", keep="first").drop(columns="_filled")
log("6", "Duplicate employee_id with differing values", "employee_id", n_before - len(df),
    "Kept the most complete record")
df = df.reset_index(drop=True)

# ==========================================================================
# STEP 7 - INCORRECT VALUES (range checks + logical rules)
# ==========================================================================
# Wrong values are set to NaN (never silently "fixed") and then dealt with in
# Step 8 so every decision is visible. Thresholds are documented below.
def invalidate(mask, column, issue, action="Set to NaN (invalid)"):
    if mask.sum():
        log("7", issue, column, mask.sum(), action)
    df.loc[mask, column] = np.nan


# 7a. Range rules
invalidate((df["salary"] < 10000) | (df["salary"] > 500000), "salary",
           "Salary outside plausible range 10,000-500,000")
invalidate(~df["performance_rating"].isin([1, 2, 3, 4, 5]) & df["performance_rating"].notna(),
           "performance_rating", "Rating outside 1-5 scale")
invalidate((df["engagement_score"] < 0) | (df["engagement_score"] > 100), "engagement_score",
           "Engagement score outside 0-100")
invalidate((df["absence_days"] < 0) | (df["absence_days"] > 60), "absence_days",
           "Absence days negative or > 60")
invalidate((df["bonus_pct"] < 0) | (df["bonus_pct"] > 50), "bonus_pct", "Bonus % outside 0-50")

# 7b. Date logic
age_years = (REFERENCE_DATE - df["date_of_birth"]).dt.days / 365.25
invalidate((age_years < 18) | (age_years > 70), "date_of_birth", "Implausible age (<18 or >70)")
invalidate(df["hire_date"] > REFERENCE_DATE, "hire_date", "Hire date in the future")
age_at_hire = (df["hire_date"] - df["date_of_birth"]).dt.days / 365.25
invalidate(age_at_hire < 16, "hire_date", "Hired before age 16")
invalidate(df["termination_date"] < df["hire_date"], "termination_date",
           "Termination date earlier than hire date")
invalidate(df["termination_date"] > REFERENCE_DATE, "termination_date", "Termination date in the future")

# 7c. Status consistency
active_with_term = df["employment_status"].isin(["Active", "On Leave"]) & df["termination_date"].notna()
invalidate(active_with_term, "termination_date",
           "Active / On Leave employee has a termination date",
           "Removed termination date (status taken as authoritative)")

# 7d. Email format
email_ok = df["email"].str.match(r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$", na=True)
invalidate(~email_ok, "email", "Invalid email format")

# ==========================================================================
# STEP 8 - MISSING VALUES
# ==========================================================================
# Strategy depends on the column:
#   * salary           -> median of same job_title (salary strongly depends on role). Flagged.
#   * engagement_score -> median of department. Flagged.
#   * absence_days, bonus_pct -> median overall (low impact). Flagged.
#   * performance_rating -> NOT imputed: a rating is a manager's judgement,
#                           inventing one would be misleading. Left blank.
#   * gender / location / job_title -> "Not Specified"/"Unknown" (never guess).
#   * email, date_of_birth, hire_date -> left blank (cannot be derived reliably).
# A *_imputed flag column is added so analysts can exclude imputed values.
missing_before = df.isna().sum()
stats["missing_before_imputation"] = {k: int(v) for k, v in missing_before.items() if v}

# employment_status: no safe default -> rows with missing status are labelled Unknown
n = df["employment_status"].isna().sum()
if n:
    df["employment_status"] = df["employment_status"].fillna("Unknown")
    log("8", "Missing employment status", "employment_status", n, "Filled with 'Unknown'")

# job_title first (salary imputation uses it)
n = df["job_title"].isna().sum()
df["job_title"] = df["job_title"].fillna("Unknown")
log("8", "Missing job title", "job_title", n, "Filled with 'Unknown'")

# salary -> median by job title (fallback: median by department, then overall)
df["salary_imputed"] = df["salary"].isna()
med_title = df.groupby("job_title")["salary"].transform("median")
med_dept = df.groupby("department")["salary"].transform("median")
df["salary"] = df["salary"].fillna(med_title).fillna(med_dept).fillna(df["salary"].median())
log("8", "Missing/invalid salary", "salary", df["salary_imputed"].sum(),
    "Imputed with median of same job title (flag: salary_imputed)")

# engagement_score -> median by department
df["engagement_imputed"] = df["engagement_score"].isna()
df["engagement_score"] = df["engagement_score"].fillna(
    df.groupby("department")["engagement_score"].transform("median")).fillna(df["engagement_score"].median())
df["engagement_score"] = df["engagement_score"].round(0)
log("8", "Missing/invalid engagement score", "engagement_score", df["engagement_imputed"].sum(),
    "Imputed with department median (flag: engagement_imputed)")

# absence_days and bonus_pct -> overall median
for col in ["absence_days", "bonus_pct"]:
    n = df[col].isna().sum()
    df[col] = df[col].fillna(df[col].median())
    log("8", "Missing/invalid value", col, n, "Imputed with overall median")

# categorical columns
for col, label in [("gender", "Not Specified"), ("location", "Unknown")]:
    n = df[col].isna().sum()
    df[col] = df[col].fillna(label)
    log("8", "Missing category", col, n, f"Filled with '{label}'")

n = df["performance_rating"].isna().sum()
log("8", "Missing/invalid performance rating", "performance_rating", n,
    "Left blank on purpose (not imputed - subjective manager judgement)")

# Terminated employees need an end date; leave blank but report it.
term_missing = (df["employment_status"] == "Terminated") & df["termination_date"].isna()
log("8", "Terminated employee without termination date", "termination_date", term_missing.sum(),
    "Left blank and reported (cannot be derived)")

# ==========================================================================
# STEP 9 - FEATURE ENGINEERING (derived columns useful for analysis)
# ==========================================================================
df["age"] = ((REFERENCE_DATE - df["date_of_birth"]).dt.days / 365.25).round(1)
end = df["termination_date"].fillna(REFERENCE_DATE)
df["tenure_years"] = ((end - df["hire_date"]).dt.days / 365.25).round(2)
log("9", "Derived columns added", "age, tenure_years", len(df), "Calculated from dates")

# Final column order & integer types where appropriate
for col in ["salary", "bonus_pct", "engagement_score", "absence_days"]:
    df[col] = df[col].round(0).astype(int)
df["performance_rating"] = df["performance_rating"].astype("Int64")   # nullable integer

# ==========================================================================
# STEP 10 - VALIDATION
# ==========================================================================
checks = {}
checks["employee_id is unique"] = df["employee_id"].is_unique
checks["no duplicate rows"] = not df.duplicated().any()
checks["salary within 10,000-500,000"] = df["salary"].between(10000, 500000).all()
checks["performance_rating only 1-5 or blank"] = df["performance_rating"].dropna().between(1, 5).all()
checks["engagement_score within 0-100"] = df["engagement_score"].between(0, 100).all()
checks["absence_days within 0-60"] = df["absence_days"].between(0, 60).all()
checks["all hire_date <= reference date"] = (df["hire_date"].dropna() <= REFERENCE_DATE).all()
checks["termination_date >= hire_date"] = (
    (df["termination_date"] >= df["hire_date"]) | df["termination_date"].isna() | df["hire_date"].isna()).all()
checks["no Active/On Leave with termination date"] = not (
    df["employment_status"].isin(["Active", "On Leave"]) & df["termination_date"].notna()).any()
checks["age between 18 and 70"] = df["age"].dropna().between(18, 70).all()
checks["only 6 canonical departments (+blank)"] = set(df["department"].dropna().unique()) <= set(DEPT_MAP.values())
checks["only canonical gender labels"] = set(df["gender"].unique()) <= {"Male", "Female", "Non-binary", "Not Specified"}
checks["dates are datetime type"] = all(pd.api.types.is_datetime64_any_dtype(df[c])
                                         for c in ["date_of_birth", "hire_date", "termination_date"])
checks["all emails valid or blank"] = df["email"].str.match(
    r"^[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}$", na=True).all()

summary_lines = []
summary_lines.append("HR DATA CLEANING - VALIDATION SUMMARY")
summary_lines.append("=" * 60)
summary_lines.append(f"Rows before cleaning : {len(raw)}")
summary_lines.append(f"Rows after cleaning  : {len(df)}  ({len(raw) - len(df)} duplicates removed)")
summary_lines.append(f"Columns after        : {df.shape[1]} (incl. 2 derived + 2 imputation flags)")
summary_lines.append("")
summary_lines.append("CONSISTENCY CHECKS")
for name, ok in checks.items():
    summary_lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")
summary_lines.append("")
summary_lines.append("REMAINING MISSING VALUES (intentional)")
remaining = df.isna().sum()
for k, v in remaining[remaining > 0].items():
    summary_lines.append(f"  {k:<20}{v:>5}  ({v / len(df):.1%})")
summary_lines.append("")
summary_lines.append("NUMERIC SUMMARY")
summary_lines.append(df[["salary", "bonus_pct", "performance_rating", "engagement_score",
                         "absence_days", "age", "tenure_years"]].astype(float).describe().round(2).to_string())
summary_lines.append("")
summary_lines.append("HEADCOUNT BY DEPARTMENT")
summary_lines.append(df["department"].value_counts().to_string())
summary_lines.append("")
summary_lines.append("EMPLOYMENT STATUS")
summary_lines.append(df["employment_status"].value_counts().to_string())
summary_lines.append("")
summary_lines.append("AVERAGE SALARY BY DEPARTMENT")
summary_lines.append(df.groupby("department")["salary"].mean().round(0).astype(int).to_string())
summary_text = "\n".join(summary_lines)
print("\n" + summary_text)

# ==========================================================================
# STEP 11 - EXPORT
# ==========================================================================
COLUMN_ORDER = ["employee_id", "first_name", "last_name", "email", "gender", "date_of_birth", "age",
                "hire_date", "termination_date", "tenure_years", "department", "job_title",
                "employment_status", "location", "salary", "salary_imputed", "bonus_pct",
                "performance_rating", "engagement_score", "engagement_imputed", "absence_days"]
df = df[COLUMN_ORDER].sort_values("employee_id").reset_index(drop=True)
df.to_csv("cleaned_hr_data.csv", index=False, date_format="%Y-%m-%d")
pd.DataFrame(audit).to_csv("cleaning_audit_log.csv", index=False)
with open("validation_summary.txt", "w") as fh:
    fh.write(summary_text)

stats.update({
    "clean_rows": len(df),
    "clean_columns": df.shape[1],
    "duplicates_removed": len(raw) - len(df),
    "checks": {k: bool(v) for k, v in checks.items()},
    "remaining_missing": {k: int(v) for k, v in remaining[remaining > 0].items()},
    "audit": audit,
    "salary_mean": float(df["salary"].mean()),
    "salary_median": float(df["salary"].median()),
    "rating_mean": float(df["performance_rating"].astype(float).mean()),
    "engagement_mean": float(df["engagement_score"].mean()),
    "dept_counts": df["department"].value_counts().to_dict(),
    "status_counts": df["employment_status"].value_counts().to_dict(),
    "raw_unique_departments": int(raw["department"].nunique()),
    "raw_unique_genders": int(raw["gender"].nunique()),
})
with open("cleaning_stats.json", "w") as fh:
    json.dump(stats, fh, indent=2, default=str)
print("\nExported cleaned_hr_data.csv, cleaning_audit_log.csv, validation_summary.txt")
