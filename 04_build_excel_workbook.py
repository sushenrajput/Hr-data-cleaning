"""
04_build_excel_workbook.py
==========================
Builds week2_analysis_outputs.xlsx - the exported analysis file.

DESIGN
    * Sheets Descriptive, Group_Summary, Correlation and Outliers use LIVE Excel
      formulas that point at the Data sheet, so they recalculate if the data changes.
    * Sheets starting with PY_ hold results from 03_statistical_analysis.py (SciPy).
      These tests (ANOVA, Tukey, Spearman, regression ...) have no one-cell Excel
      formula, so the values are pasted and labelled as such.

Run 03_statistical_analysis.py first (it creates analysis_output/).
"""
import json
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

OUT = os.environ.get("OUT_DIR", "analysis_output")
path = next(p for p in ["cleaned_hr_data.csv", "data/cleaned_hr_data.csv"] if os.path.exists(p))
df = pd.read_csv(path)
R = json.load(open(f"{OUT}/results.json"))
N = len(df)
LAST = N + 1                       # last data row on the Data sheet

FONT = "Arial"
HDR_FILL = PatternFill("solid", start_color="1F3864")
SUB_FILL = PatternFill("solid", start_color="D9E2F3")
NOTE_FILL = PatternFill("solid", start_color="FFF2CC")
thin = Side(style="thin", color="BFBFBF")
BORDER = Border(left=thin, right=thin, top=thin, bottom=thin)
f_hdr = Font(name=FONT, bold=True, color="FFFFFF", size=10)
f_b = Font(name=FONT, bold=True, size=10)
f_n = Font(name=FONT, size=10)
f_title = Font(name=FONT, bold=True, size=14, color="1F3864")
f_note = Font(name=FONT, italic=True, size=9, color="404040")

wb = Workbook()


def header(ws, row, labels, col=1):
    for i, t in enumerate(labels):
        c = ws.cell(row=row, column=col + i, value=t)
        c.font, c.fill, c.border = f_hdr, HDR_FILL, BORDER
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def style_range(ws, r1, r2, c1, c2, fmt=None, bold_first=False):
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = f_b if (bold_first and c == c1) else f_n
            cell.border = BORDER
            if fmt and c > c1:
                cell.number_format = fmt


def note(ws, row, text, width=10):
    c = ws.cell(row=row, column=1, value=text)
    c.font, c.fill = f_note, NOTE_FILL
    c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=width)
    ws.row_dimensions[row].height = 15 * (1 + len(text) // 110)


def widths(ws, w):
    for i, x in enumerate(w, 1):
        ws.column_dimensions[get_column_letter(i)].width = x


# ==========================================================================
# README
# ==========================================================================
ws = wb.active
ws.title = "README"
ws["A1"] = "Week 2 - HR Statistical Analysis: exported analysis workbook"
ws["A1"].font = f_title
lines = [
    ("Purpose", "Raw statistical outputs and data summaries that support the Week 2 analysis report."),
    ("Source data", f"cleaned_hr_data.csv from Week 1 ({N:,} employees). Simulated data - no real people."),
    ("How imputed values are treated", "Salaries and engagement scores that were filled in during Week 1 are flagged. "
     "Columns salary_analysis and engagement_analysis (Data sheet) blank them out so they are EXCLUDED from every statistic."),
    ("Data", "Cleaned dataset plus 3 formula columns (salary_analysis, engagement_analysis, left_company)."),
    ("Descriptive", "LIVE formulas: n, mean, median, mode, spread, quartiles, skewness, kurtosis, 95% confidence interval."),
    ("Group_Summary", "LIVE formulas: headcount, attrition rate and average pay, rating, engagement, absence by group."),
    ("Correlation", "LIVE formulas: Pearson correlation matrix and significance test for each pair."),
    ("Outliers", "LIVE formulas: IQR fences (1.5 x IQR) and the number of values outside them."),
    ("PY_ sheets", "Values produced by 03_statistical_analysis.py (SciPy). Pasted as values because Excel has no "
     "single-formula equivalent. Re-run the script to refresh them."),
    ("Note on SKEW / KURT", "Excel uses the sample-adjusted formulas, so skewness and kurtosis differ slightly from the "
     "Python values in the report (which use the population formulas). Conclusions are the same."),
    ("Significance level", "alpha = 0.05. Holm-adjusted p-values are given in the PY_ sheets to control false positives."),
]
for i, (k, v) in enumerate(lines, 3):
    ws.cell(row=i, column=1, value=k).font = f_b
    c = ws.cell(row=i, column=2, value=v); c.font = f_n; c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[i].height = 32
widths(ws, [30, 110])

# ==========================================================================
# DATA
# ==========================================================================
wd = wb.create_sheet("Data")
cols = list(df.columns)
header(wd, 1, cols + ["salary_analysis", "engagement_analysis", "left_company"])
for r, row in enumerate(df.itertuples(index=False), 2):
    for c, v in enumerate(row, 1):
        if pd.isna(v):
            continue
        if isinstance(v, (bool,)) or str(type(v)).endswith("bool_'>"):
            v = bool(v)
        wd.cell(row=r, column=c, value=v.item() if hasattr(v, "item") else v)
# column letters on the Data sheet
CL = {name: get_column_letter(i + 1) for i, name in enumerate(cols)}
sa, ea, lc = (get_column_letter(len(cols) + k) for k in (1, 2, 3))
for r in range(2, LAST + 1):
    wd[f"{sa}{r}"] = f'=IF({CL["salary_imputed"]}{r}=TRUE,"",{CL["salary"]}{r})'
    wd[f"{ea}{r}"] = f'=IF({CL["engagement_imputed"]}{r}=TRUE,"",{CL["engagement_score"]}{r})'
    wd[f"{lc}{r}"] = f'=IF({CL["employment_status"]}{r}="Terminated",1,0)'
    wd[f"{sa}{r}"].number_format = "#,##0"
for r in range(2, LAST + 1):
    for c in range(1, len(cols) + 4):
        wd.cell(row=r, column=c).font = f_n
wd.freeze_panes = "B2"
wd.auto_filter.ref = f"A1:{lc}{LAST}"
widths(wd, [11, 12, 12, 30, 13, 12, 7, 12, 14, 9, 17, 20, 15, 12, 10, 12, 9, 11, 11, 13, 10, 14, 17, 12])

rng = lambda col: f"Data!${col}$2:${col}${LAST}"
VARS = [("Salary", sa), ("Bonus %", CL["bonus_pct"]), ("Performance rating", CL["performance_rating"]),
        ("Engagement score", ea), ("Absence days", CL["absence_days"]), ("Age", CL["age"]),
        ("Tenure (years)", CL["tenure_years"])]

# ==========================================================================
# DESCRIPTIVE (live formulas)
# ==========================================================================
w1 = wb.create_sheet("Descriptive")
w1["A1"] = "Descriptive statistics (live formulas on the Data sheet)"; w1["A1"].font = f_title
heads = ["Variable", "n", "Mean", "Median", "Mode", "Std dev", "Variance", "Min", "Q1", "Q3", "Max", "Range", "IQR",
         "CV %", "Skewness", "Excess kurtosis", "Std error", "95% CI low", "95% CI high"]
header(w1, 3, heads)
for i, (lab, col) in enumerate(VARS):
    r = 4 + i
    x = rng(col)
    f = {
        "A": lab, "B": f"=COUNT({x})", "C": f"=AVERAGE({x})", "D": f"=MEDIAN({x})",
        "E": f'=IFERROR(MODE({x}),"none")', "F": f"=STDEV({x})", "G": f"=VAR({x})", "H": f"=MIN({x})",
        "I": f"=QUARTILE({x},1)", "J": f"=QUARTILE({x},3)", "K": f"=MAX({x})", "L": f"=K{r}-H{r}", "M": f"=J{r}-I{r}",
        "N": f"=100*F{r}/C{r}", "O": f"=SKEW({x})", "P": f"=KURT({x})", "Q": f"=F{r}/SQRT(B{r})",
        "R": f"=C{r}-TINV(0.05,B{r}-1)*Q{r}", "S": f"=C{r}+TINV(0.05,B{r}-1)*Q{r}",
    }
    for k, v in f.items():
        w1[f"{k}{r}"] = v
style_range(w1, 4, 10, 1, 19, "#,##0.00", bold_first=True)
for r in range(4, 11):
    w1[f"B{r}"].number_format = "#,##0"
note(w1, 12, "n counts only valid (non-blank) values. Salary and engagement exclude values imputed in Week 1. "
     "CV % = standard deviation / mean x 100 (relative variability). 95% CI uses the t-distribution: mean +/- TINV(0.05, n-1) x std error. "
     "Mode = most frequent value ('none' if no value repeats).", 19)
widths(w1, [20] + [11] * 18)
w1.freeze_panes = "B4"

# ==========================================================================
# GROUP SUMMARY (live formulas)
# ==========================================================================
w2 = wb.create_sheet("Group_Summary")
w2["A1"] = "Group summaries (live formulas on the Data sheet)"; w2["A1"].font = f_title
dept = rng(CL["department"]); status = rng(CL["employment_status"]); lcr = rng(lc)


def group_table(top, title, key_rng, keys):
    w2.cell(row=top, column=1, value=title).font = f_b
    hdrs = [title.split(" by ")[-1].title(), "Employees", "Left company", "Attrition rate", "Mean salary", "Salary n",
            "Mean rating", "Mean engagement", "Mean absence days", "Mean tenure (yrs)", "Mean bonus %"]
    header(w2, top + 1, hdrs)
    for i, k in enumerate(keys):
        r = top + 2 + i
        w2[f"A{r}"] = k
        w2[f"B{r}"] = f"=COUNTIF({key_rng},A{r})"
        w2[f"C{r}"] = f"=SUMIFS({lcr},{key_rng},A{r})"
        w2[f"D{r}"] = f"=IF(B{r}=0,0,C{r}/B{r})"
        w2[f"E{r}"] = f"=AVERAGEIFS({rng(sa)},{key_rng},A{r})"
        w2[f"F{r}"] = f'=COUNTIFS({key_rng},A{r},{rng(sa)},">0")'
        w2[f"G{r}"] = f"=AVERAGEIFS({rng(CL['performance_rating'])},{key_rng},A{r})"
        w2[f"H{r}"] = f"=AVERAGEIFS({rng(ea)},{key_rng},A{r})"
        w2[f"I{r}"] = f"=AVERAGEIFS({rng(CL['absence_days'])},{key_rng},A{r})"
        w2[f"J{r}"] = f"=AVERAGEIFS({rng(CL['tenure_years'])},{key_rng},A{r})"
        w2[f"K{r}"] = f"=AVERAGEIFS({rng(CL['bonus_pct'])},{key_rng},A{r})"
    first, last = top + 2, top + 1 + len(keys)
    tr = last + 1
    w2[f"A{tr}"] = "All employees"
    w2[f"B{tr}"] = f"=SUM(B{first}:B{last})"
    w2[f"C{tr}"] = f"=SUM(C{first}:C{last})"
    w2[f"D{tr}"] = f"=C{tr}/B{tr}"
    w2[f"E{tr}"] = f"=AVERAGE({rng(sa)})"
    w2[f"F{tr}"] = f"=COUNT({rng(sa)})"
    w2[f"G{tr}"] = f"=AVERAGE({rng(CL['performance_rating'])})"
    w2[f"H{tr}"] = f"=AVERAGE({rng(ea)})"
    w2[f"I{tr}"] = f"=AVERAGE({rng(CL['absence_days'])})"
    w2[f"J{tr}"] = f"=AVERAGE({rng(CL['tenure_years'])})"
    w2[f"K{tr}"] = f"=AVERAGE({rng(CL['bonus_pct'])})"
    style_range(w2, first, tr, 1, 11, "#,##0.00", bold_first=True)
    for r in range(first, tr + 1):
        w2[f"D{r}"].number_format = "0.0%"
        for c in "BCF":
            w2[f"{c}{r}"].number_format = "#,##0"
        w2[f"E{r}"].number_format = "#,##0"
        w2[f"A{r}"].font = f_b
    for c in range(1, 12):
        w2.cell(row=tr, column=c).fill = SUB_FILL
    return tr


depts = sorted(df["department"].unique())
end1 = group_table(3, "Summary by department", dept, depts)
gend = ["Female", "Male", "Non-binary", "Not Specified"]
end2 = group_table(end1 + 3, "Summary by gender", rng(CL["gender"]), gend)
locs = sorted(df["location"].unique())
end3 = group_table(end2 + 3, "Summary by location", rng(CL["location"]), locs)
note(w2, end3 + 2, "Attrition rate = employees with status Terminated / all employees in the group. Averages ignore blank "
     "values and exclude imputed salary and engagement. Medians and group standard deviations are in PY_Salary_by_Dept (Python).", 11)
widths(w2, [20, 11, 12, 12, 13, 10, 12, 16, 16, 16, 13])

# ==========================================================================
# CORRELATION (live formulas)
# ==========================================================================
w3 = wb.create_sheet("Correlation")
w3["A1"] = "Pearson correlation (live formulas, pairwise complete observations)"; w3["A1"].font = f_title
header(w3, 3, [""] + [v[0] for v in VARS])
for i, (la, ca) in enumerate(VARS):
    r = 4 + i
    w3[f"A{r}"] = la
    for j, (lb, cb) in enumerate(VARS):
        w3.cell(row=r, column=2 + j, value=f"=CORREL({rng(ca)},{rng(cb)})")
style_range(w3, 4, 10, 1, 8, "0.00", bold_first=True)
r0 = 13
w3.cell(row=r0 - 1, column=1, value="Significance test for each pair (H0: true correlation = 0)").font = f_b
header(w3, r0, ["Variable X", "Variable Y", "n (pairs)", "Pearson r", "t statistic", "p-value", "Significant at 5%?", "Strength (|r|)"])
row = r0 + 1
for i, (la, ca) in enumerate(VARS):
    for j, (lb, cb) in enumerate(VARS):
        if j <= i:
            continue
        w3[f"A{row}"], w3[f"B{row}"] = la, lb
        w3[f"C{row}"] = f"=SUMPRODUCT(ISNUMBER({rng(ca)})*ISNUMBER({rng(cb)}))"
        w3[f"D{row}"] = f"=CORREL({rng(ca)},{rng(cb)})"
        w3[f"E{row}"] = f"=D{row}*SQRT((C{row}-2)/(1-D{row}^2))"
        w3[f"F{row}"] = f"=TDIST(ABS(E{row}),C{row}-2,2)"
        w3[f"G{row}"] = f'=IF(F{row}<0.05,"Yes","No")'
        w3[f"H{row}"] = f'=IF(ABS(D{row})<0.1,"negligible",IF(ABS(D{row})<0.3,"weak",IF(ABS(D{row})<0.5,"moderate","strong")))'
        row += 1
style_range(w3, r0 + 1, row - 1, 1, 8)
for r in range(r0 + 1, row):
    w3[f"C{r}"].number_format = "#,##0"
    for c in "DE":
        w3[f"{c}{r}"].number_format = "0.000"
    w3[f"F{r}"].number_format = "0.0000"
note(w3, row + 1, "These p-values are NOT adjusted for running 21 tests at once. Holm-adjusted Spearman results are in "
     "PY_Correlations. Strength labels follow Cohen's guide (0.1 weak, 0.3 moderate, 0.5 strong).", 8)
widths(w3, [20, 20, 12, 12, 12, 12, 18, 14])

# ==========================================================================
# OUTLIERS (live formulas)
# ==========================================================================
w4 = wb.create_sheet("Outliers")
w4["A1"] = "Outlier detection - IQR rule (live formulas)"; w4["A1"].font = f_title
header(w4, 3, ["Variable", "Q1", "Q3", "IQR", "Lower fence", "Upper fence", "Below lower", "Above upper", "Total outliers", "% of values"])
for i, (lab, col) in enumerate(VARS):
    r = 4 + i
    dr = 4 + i   # same row on the Descriptive sheet
    w4[f"A{r}"] = lab
    w4[f"B{r}"] = f"=Descriptive!I{dr}"
    w4[f"C{r}"] = f"=Descriptive!J{dr}"
    w4[f"D{r}"] = f"=C{r}-B{r}"
    w4[f"E{r}"] = f"=B{r}-1.5*D{r}"
    w4[f"F{r}"] = f"=C{r}+1.5*D{r}"
    w4[f"G{r}"] = f'=COUNTIF({rng(col)},"<"&E{r})'
    w4[f"H{r}"] = f'=COUNTIF({rng(col)},">"&F{r})'
    w4[f"I{r}"] = f"=G{r}+H{r}"
    w4[f"J{r}"] = f"=I{r}/Descriptive!B{dr}"
style_range(w4, 4, 10, 1, 10, "#,##0.00", bold_first=True)
for r in range(4, 11):
    for c in "GHI":
        w4[f"{c}{r}"].number_format = "#,##0"
    w4[f"J{r}"].number_format = "0.0%"
note(w4, 12, "Rule: a value is an outlier if it is below Q1 - 1.5 x IQR or above Q3 + 1.5 x IQR (Tukey fences). "
     "Outliers are flagged, not deleted: they are valid but unusual values that HR should review.", 10)
widths(w4, [20, 12, 12, 12, 13, 13, 13, 13, 14, 12])

# ==========================================================================
# PY_ sheets (pasted values from Python)
# ==========================================================================
def py_sheet(name, title, frame, notes, num_fmt=None):
    ws = wb.create_sheet(name)
    ws["A1"] = title; ws["A1"].font = f_title
    header(ws, 3, list(frame.columns))
    for i, row in enumerate(frame.itertuples(index=False), 4):
        for j, v in enumerate(row, 1):
            if isinstance(v, float) and pd.isna(v):
                v = None
            c = ws.cell(row=i, column=j, value=v)
            c.font, c.border = f_n, BORDER
            if isinstance(v, float):
                c.number_format = "0.0000" if abs(v) < 1000 else "#,##0.00"
    note(ws, 5 + len(frame), notes, max(6, len(frame.columns)))
    widths(ws, [max(14, min(46, int(frame[c].astype(str).str.len().max() * 1.1) + 2)) for c in frame.columns])
    return ws


T = pd.DataFrame(R["tests"])[["id", "null_hypothesis", "test", "statistic", "df", "p_value", "p_holm", "effect_size_name",
                              "effect_size", "significant_holm", "note"]]
py_sheet("PY_Hypothesis_Tests", "Hypothesis tests (computed in Python / SciPy)", T,
         "Values pasted from 03_statistical_analysis.py. p_holm = Holm-adjusted p-value across all tests in this sheet. "
         "Decision rule: reject the null hypothesis when p_holm < 0.05. Effect sizes: eta-squared / epsilon-squared (0.01 small, 0.06 medium, 0.14 large), "
         "Cohen's d (0.2 small, 0.5 medium, 0.8 large), Cramer's V and rank-biserial r (0.1 small, 0.3 medium, 0.5 large).")
C = pd.DataFrame(R["correlations"])[["var_x", "var_y", "n", "pearson_r", "pearson_p", "spearman_rho", "spearman_p",
                                      "spearman_p_holm", "significant_holm"]]
py_sheet("PY_Correlations", "All correlation pairs - Pearson and Spearman (Python)", C,
         "Spearman (rank-based) is the primary measure because most variables are not normally distributed. "
         "Holm adjustment controls false positives across 21 pairs. Only age-tenure remains significant.")
py_sheet("PY_Normality", "Normality tests (Python)", pd.DataFrame(R["normality"]),
         "Shapiro-Wilk and D'Agostino-Pearson tests. p < 0.05 means the distribution is not normal, so rank-based tests are used alongside parametric tests.")
py_sheet("PY_Salary_by_Dept", "Salary by department with 95% confidence intervals (Python)",
         pd.DataFrame(R["salary_by_dept"]), "Excludes imputed salaries. CI = mean +/- t x standard error.")
py_sheet("PY_Tukey_PostHoc", "Tukey HSD post-hoc comparisons of salary between departments (Python)",
         pd.DataFrame(R["tukey"]), "Shows which department pairs differ after the ANOVA. p_adj controls the family-wise error rate.")
reg = R["regression"]
rg = pd.DataFrame(reg["coefs"])
ws = py_sheet("PY_Regression", "Multiple regression: salary explained by department, tenure, rating and gender (Python)", rg,
              f"n = {reg['n']}, R-squared = {reg['r2']:.3f}, adjusted R-squared = {reg['adj_r2']:.3f}, F = {reg['F']:.2f} "
              f"(df {reg['F_df'][0]}, {reg['F_df'][1]}), p < 0.0001. Reference group: Human Resources, male. Coefficients are in salary units.")
py_sheet("PY_Attrition", "Attrition by department with 95% Wilson confidence intervals (Python)",
         pd.DataFrame(R["attrition_by_dept"]), "Attrition = employment status Terminated. Intervals overlap, matching the non-significant chi-square test.")

wb.save("week2_analysis_outputs.xlsx")
print("Workbook written: week2_analysis_outputs.xlsx")
