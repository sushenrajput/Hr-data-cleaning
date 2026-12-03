"""
01_generate_raw_data.py
=======================
PURPOSE
    Simulate a realistic HR dataset (employee records, performance metrics and
    other HR dimensions) and then deliberately "dirty" it with the kinds of
    problems found in real HR exports (HRIS / payroll / spreadsheets).

    Using a fixed random seed means the raw file is 100% reproducible, so the
    cleaning script can be re-run and will always give the same result.

OUTPUT
    raw_hr_data.csv
"""

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# 0. Configuration
# --------------------------------------------------------------------------
SEED = 42                      # reproducibility
N_EMPLOYEES = 1000             # number of *unique* employees before duplicates
REFERENCE_DATE = date(2026, 12, 1)   # "today" for the project

random.seed(SEED)
np.random.seed(SEED)

# --------------------------------------------------------------------------
# 1. Reference lists used to build clean "ground truth" records
# --------------------------------------------------------------------------
FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Sneha", "Vikram", "Anjali", "Karan",
               "Neha", "Arjun", "Pooja", "Rahul", "Kavya", "Amit", "Divya",
               "Sanjay", "Meera", "Rajesh", "Ananya", "Manish", "Ritu",
               "Daniel", "Emma", "Liam", "Olivia", "Noah", "Sophia"]
LAST_NAMES = ["Sharma", "Verma", "Gupta", "Singh", "Mishra", "Yadav", "Patel",
              "Khan", "Joshi", "Tiwari", "Srivastava", "Pandey", "Reddy",
              "Nair", "Iyer", "Smith", "Johnson", "Brown", "Taylor", "Wilson"]

# department -> (job titles, (min salary, max salary))
DEPARTMENTS = {
    "Human Resources": (["HR Executive", "HR Manager", "Recruiter"], (30000, 75000)),
    "Engineering":     (["Software Engineer", "Senior Engineer", "QA Analyst"], (45000, 130000)),
    "Sales":           (["Sales Executive", "Account Manager", "Sales Manager"], (30000, 95000)),
    "Finance":         (["Accountant", "Financial Analyst", "Finance Manager"], (35000, 100000)),
    "Marketing":       (["Marketing Executive", "Content Strategist", "Brand Manager"], (32000, 90000)),
    "IT Support":      (["Support Engineer", "System Administrator", "IT Manager"], (30000, 85000)),
}
LOCATIONS = ["Lucknow", "Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Pune"]

# --------------------------------------------------------------------------
# 2. Build the CLEAN "ground truth" employee table
# --------------------------------------------------------------------------
rows = []
for i in range(1, N_EMPLOYEES + 1):
    dept = random.choice(list(DEPARTMENTS))
    titles, (lo, hi) = DEPARTMENTS[dept]
    title = random.choice(titles)

    dob = date(1960, 1, 1) + timedelta(days=random.randint(0, 14000))      # ~1960-1998
    earliest_hire = max(date(2005, 1, 1), dob + timedelta(days=18 * 365))
    hire = earliest_hire + timedelta(days=random.randint(0, (REFERENCE_DATE - earliest_hire).days - 30))

    status = random.choices(["Active", "Terminated", "On Leave"], weights=[80, 15, 5])[0]
    term = None
    if status == "Terminated":
        span = (REFERENCE_DATE - hire).days
        term = hire + timedelta(days=random.randint(30, max(31, span)))

    first, last = random.choice(FIRST_NAMES), random.choice(LAST_NAMES)
    rows.append({
        "employee_id": f"E{i:04d}",
        "first_name": first,
        "last_name": last,
        "email": f"{first.lower()}.{last.lower()}{i}@acmecorp.com",
        "gender": random.choices(["Male", "Female", "Non-binary"], weights=[48, 48, 4])[0],
        "date_of_birth": dob,
        "hire_date": hire,
        "termination_date": term,
        "department": dept,
        "job_title": title,
        "employment_status": status,
        "location": random.choice(LOCATIONS),
        "salary": int(np.random.uniform(lo, hi) // 500 * 500),
        "bonus_pct": random.choice([0, 5, 8, 10, 12, 15]),
        "performance_rating": int(np.clip(round(np.random.normal(3.4, 0.9)), 1, 5)),
        "engagement_score": int(np.clip(round(np.random.normal(72, 12)), 20, 100)),
        "absence_days": int(np.clip(round(np.random.exponential(6)), 0, 40)),
    })

clean = pd.DataFrame(rows)

# --------------------------------------------------------------------------
# 3. Inject realistic data-quality problems  ("dirty" the data)
# --------------------------------------------------------------------------
dirty = clean.copy().astype(object)      # object dtype so we can mix types
n = len(dirty)


def pick(frac):
    """Return a random set of row positions covering `frac` of the table."""
    return np.random.choice(n, size=int(n * frac), replace=False)


# 3a. Messy DATE formats (mixed formats inside the same column) ------------
date_formats = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%B %d, %Y"]
for col in ["date_of_birth", "hire_date", "termination_date"]:
    def fmt(v):
        if v is None or pd.isna(v):
            return None
        return v.strftime(random.choice(date_formats))
    dirty[col] = dirty[col].map(fmt)

# 3b. Inconsistent DEPARTMENT labels, whitespace and casing ----------------
dept_variants = {
    "Human Resources": ["HR", "hr", " Human Resources ", "human resources", "H.R."],
    "Engineering":     ["engineering", "ENGINEERING", "Eng", " Engineering"],
    "Sales":           ["sales", "SALES", "Sales ", "Sale"],
    "Finance":         ["finance", "FINANCE", "Finance ", "Fin."],
    "Marketing":       ["marketing", "MARKETING", "Mktg", " Marketing "],
    "IT Support":      ["IT", "it support", "I.T. Support", "IT  Support"],
}
for idx in pick(0.35):
    dirty.at[idx, "department"] = random.choice(dept_variants[clean.at[idx, "department"]])

# 3c. Inconsistent GENDER labels --------------------------------------------
gender_variants = {"Male": ["M", "male", "MALE", "m "], "Female": ["F", "female", "FEMALE", "f"],
                   "Non-binary": ["NB", "non binary", "Non-Binary"]}
for idx in pick(0.40):
    dirty.at[idx, "gender"] = random.choice(gender_variants[clean.at[idx, "gender"]])

# 3d. Inconsistent EMPLOYMENT STATUS and casing/whitespace in names ---------
for idx in pick(0.15):
    dirty.at[idx, "employment_status"] = random.choice(
        [clean.at[idx, "employment_status"].lower(), clean.at[idx, "employment_status"].upper() + " "])
for idx in pick(0.12):
    dirty.at[idx, "first_name"] = "  " + str(clean.at[idx, "first_name"]).upper()
for idx in pick(0.12):
    dirty.at[idx, "last_name"] = str(clean.at[idx, "last_name"]).lower() + " "
for idx in pick(0.10):
    dirty.at[idx, "location"] = random.choice(["lucknow", "DELHI", "Bangalore", "mumbai ", "Bengaluru "])

# 3e. SALARY stored as text with currency symbols / commas -----------------
for idx in pick(0.20):
    s = clean.at[idx, "salary"]
    dirty.at[idx, "salary"] = random.choice([f"${s:,}", f"{s:,}", f"{s}.0", f"Rs. {s:,}"])

# 3f. PERFORMANCE rating as text / decimals / out-of-range values ----------
text_ratings = {1: "Poor", 2: "Below Average", 3: "Average", 4: "Good", 5: "Excellent"}
for idx in pick(0.12):
    dirty.at[idx, "performance_rating"] = text_ratings[clean.at[idx, "performance_rating"]]
for idx in pick(0.08):
    dirty.at[idx, "performance_rating"] = f"{clean.at[idx, 'performance_rating']}.0"
for idx in pick(0.02):
    dirty.at[idx, "performance_rating"] = random.choice([0, 7, 9, -1, 10])

# 3g. Impossible / extreme NUMERIC values ----------------------------------
for idx in pick(0.015):
    dirty.at[idx, "salary"] = random.choice([-45000, 0, 9999999, 5])
for idx in pick(0.015):
    dirty.at[idx, "absence_days"] = random.choice([-3, 365, 999])
for idx in pick(0.01):
    dirty.at[idx, "engagement_score"] = random.choice([150, -20, 999])

# 3h. Impossible DATES (logic errors) ---------------------------------------
for idx in pick(0.01):     # hired in the future
    dirty.at[idx, "hire_date"] = (REFERENCE_DATE + timedelta(days=random.randint(60, 900))).strftime("%Y-%m-%d")
for idx in pick(0.01):     # born in the future / absurd age
    dirty.at[idx, "date_of_birth"] = random.choice(["2031-05-01", "1890-01-01"])
term_idx = [i for i in range(n) if clean.at[i, "termination_date"] is not None]
for idx in random.sample(term_idx, 8):   # terminated BEFORE hired
    dirty.at[idx, "termination_date"] = "2001-01-15"

# 3i. Active employees that wrongly have a termination date ----------------
active_idx = [i for i in range(n) if clean.at[i, "employment_status"] == "Active"]
for idx in random.sample(active_idx, 6):
    dirty.at[idx, "termination_date"] = "10/03/2025"

# 3j. Invalid EMAIL addresses ------------------------------------------------
for idx in pick(0.04):
    dirty.at[idx, "email"] = random.choice(["not_an_email", "john.doe@", "@acmecorp.com", "sam smith@acmecorp.com"])

# 3k. MISSING values (blank, NaN, 'N/A', 'null', '-', '?') ------------------
missing_tokens = ["", "N/A", "n/a", "NULL", "-", "?", "NaN", None]
missing_plan = {"email": 0.04, "gender": 0.05, "salary": 0.06, "performance_rating": 0.08,
                "engagement_score": 0.07, "location": 0.03, "date_of_birth": 0.02,
                "hire_date": 0.01, "job_title": 0.02, "bonus_pct": 0.04, "absence_days": 0.03}
for col, frac in missing_plan.items():
    for idx in pick(frac):
        dirty.at[idx, col] = random.choice(missing_tokens)

# 3l. DUPLICATES: exact copies + "near" copies (same ID, different formatting)
exact_dups = dirty.sample(40, random_state=SEED)
near_dups = dirty.sample(25, random_state=SEED + 1).copy()
near_dups["first_name"] = near_dups["first_name"].astype(str).str.upper()
near_dups["email"] = near_dups["email"].astype(str).str.upper()
near_dups["department"] = near_dups["department"].astype(str).str.lower()
dirty = pd.concat([dirty, exact_dups, near_dups], ignore_index=True)

# shuffle the rows so duplicates are scattered, like a real export
dirty = dirty.sample(frac=1, random_state=SEED).reset_index(drop=True)

# --------------------------------------------------------------------------
# 4. Save
# --------------------------------------------------------------------------
dirty.to_csv("raw_hr_data.csv", index=False)
print(f"Raw dataset written: raw_hr_data.csv  ({len(dirty)} rows, {dirty.shape[1]} columns)")
