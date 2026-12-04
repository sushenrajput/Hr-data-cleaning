"""
03_statistical_analysis.py
==========================
WEEK 2 - Statistical analysis of the cleaned HR dataset

PURPOSE
    Explore the cleaned dataset from Week 1 with descriptive and inferential
    statistics, find patterns, trends and anomalies, and save every raw output
    (tables, test results, charts) so the analysis is fully reproducible.

INPUT
    cleaned_hr_data.csv  (produced by 02_clean_hr_data.py in Week 1)

OUTPUT  (folder analysis_output/ unless OUT_DIR is set)
    results.json                 all numbers used in the report
    descriptive_statistics.csv   central tendency, variability, shape
    hypothesis_tests.csv         every hypothesis test with effect size
    correlations.csv             all correlation pairs (Pearson + Spearman)
    regression_salary.csv        multiple regression coefficients
    outliers.csv, salary_by_department.csv, attrition_by_department.csv, tukey_pairs.csv
    figures/*.png                charts used in the report

ANALYSIS PLAN (and why)
    1. Descriptive statistics        - centre, spread, shape of every numeric variable
    2. Normality tests               - decide between parametric / non-parametric tests
    3. Group comparisons             - do pay, performance, engagement differ by group?
    4. Correlation analysis          - which HR metrics move together?
    5. Attrition analysis            - are leavers different from current staff?
    6. Multiple regression           - what explains salary once other factors are held fixed?
    7. Outlier / anomaly detection   - IQR and z-score rules
    All tests use a significance level alpha = 0.05; because many tests are run,
    p-values are also adjusted with the Holm method to control false positives.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
OUT = os.environ.get("OUT_DIR", "analysis_output")
os.makedirs(f"{OUT}/figures", exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
NAVY, BLUE, ORANGE, GREY, GREEN = "#1F3864", "#2F5496", "#E8590C", "#7F7F7F", "#2E7D32"
R = {}   # everything the report needs goes into this dictionary -> results.json

# ==========================================================================
# 0. LOAD DATA
# ==========================================================================
path = next(p for p in ["cleaned_hr_data.csv", "data/cleaned_hr_data.csv"] if os.path.exists(p))
d = pd.read_csv(path, parse_dates=["date_of_birth", "hire_date", "termination_date"])
R["rows_total"] = len(d)

# Week 1 filled some missing salaries and engagement scores with medians and flagged
# them. Analysing imputed values would artificially shrink variance and weaken
# correlations, so they are set back to missing and EXCLUDED from the analysis.
R["salary_imputed_excluded"] = int(d["salary_imputed"].sum())
R["engagement_imputed_excluded"] = int(d["engagement_imputed"].sum())
d.loc[d["salary_imputed"], "salary"] = np.nan
d.loc[d["engagement_imputed"], "engagement_score"] = np.nan
d["left_company"] = (d["employment_status"] == "Terminated").astype(int)

NUM = ["salary", "bonus_pct", "performance_rating", "engagement_score", "absence_days", "age", "tenure_years"]
LABEL = {"salary": "Salary", "bonus_pct": "Bonus %", "performance_rating": "Performance rating",
         "engagement_score": "Engagement score", "absence_days": "Absence days", "age": "Age",
         "tenure_years": "Tenure (years)"}
d["performance_rating"] = d["performance_rating"].astype(float)

# ==========================================================================
# 1. DESCRIPTIVE STATISTICS
# ==========================================================================
rows = []
for c in NUM:
    x = d[c].dropna()
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
    rows.append({
        "variable": c, "n": n, "missing": int(d[c].isna().sum()),
        "mean": x.mean(), "median": x.median(), "mode": float(stats.mode(x, keepdims=False).mode),
        "std": x.std(ddof=1), "variance": x.var(ddof=1), "min": x.min(),
        "q1": x.quantile(.25), "q3": x.quantile(.75), "max": x.max(),
        "range": x.max() - x.min(), "iqr": x.quantile(.75) - x.quantile(.25),
        "cv_percent": 100 * x.std(ddof=1) / x.mean(), "skewness": stats.skew(x),
        "excess_kurtosis": stats.kurtosis(x), "ci95_low": x.mean() - tcrit * se, "ci95_high": x.mean() + tcrit * se,
    })
desc = pd.DataFrame(rows)
desc.to_csv(f"{OUT}/descriptive_statistics.csv", index=False)
R["descriptive"] = desc.round(4).to_dict("records")

# Frequency tables for categorical variables
R["frequencies"] = {c: d[c].value_counts().to_dict() for c in
                    ["department", "gender", "employment_status", "location", "job_title"]}
R["rating_counts"] = {str(int(k)): int(v) for k, v in d["performance_rating"].value_counts().sort_index().items()}

# ==========================================================================
# 2. NORMALITY TESTS  (Shapiro-Wilk and D'Agostino-Pearson)
# ==========================================================================
norm = []
for c in NUM:
    x = d[c].dropna()
    sw = stats.shapiro(x)
    k2 = stats.normaltest(x)
    norm.append({"variable": c, "n": len(x), "shapiro_W": sw.statistic, "shapiro_p": sw.pvalue,
                 "dagostino_K2": k2.statistic, "dagostino_p": k2.pvalue,
                 "normal_at_5pct": bool(sw.pvalue > ALPHA and k2.pvalue > ALPHA)})
R["normality"] = pd.DataFrame(norm).round(5).to_dict("records")

# ==========================================================================
# 3. GROUP COMPARISONS
# ==========================================================================
tests = []   # list of dicts -> hypothesis_tests.csv


def add_test(tid, hypothesis, test, stat_name, stat, df, p, eff_name, eff, note=""):
    tests.append({"id": tid, "null_hypothesis": hypothesis, "test": test, "statistic_name": stat_name,
                  "statistic": float(stat), "df": df, "p_value": float(p), "effect_size_name": eff_name,
                  "effect_size": float(eff), "note": note})


def groups(col, by="department"):
    return {k: v[col].dropna().values for k, v in d.groupby(by)}


# --- H1: salary differs across departments -------------------------------
g = groups("salary")
F, p_f = stats.f_oneway(*g.values())
H, p_h = stats.kruskal(*g.values())
allv = np.concatenate(list(g.values()))
ssb = sum(len(v) * (v.mean() - allv.mean()) ** 2 for v in g.values())
eta2 = ssb / ((allv - allv.mean()) ** 2).sum()
add_test("H1", "Mean salary is the same in all six departments", "One-way ANOVA", "F", F,
         f"{len(g) - 1}, {len(allv) - len(g)}", p_f, "eta-squared", eta2)
add_test("H1b", "Salary distribution is the same in all six departments", "Kruskal-Wallis", "H", H,
         len(g) - 1, p_h, "epsilon-squared", H / (len(allv) - 1), "Non-parametric confirmation of H1")

# Post-hoc Tukey HSD to see WHICH departments differ
names = list(g.keys())
tk = stats.tukey_hsd(*g.values())
pairs = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        pairs.append({"dept_a": names[i], "dept_b": names[j],
                      "mean_diff_a_minus_b": g[names[i]].mean() - g[names[j]].mean(),
                      "p_adj": tk.pvalue[i, j], "significant": bool(tk.pvalue[i, j] < ALPHA)})
tuk = pd.DataFrame(pairs)
tuk.to_csv(f"{OUT}/tukey_pairs.csv", index=False)
R["tukey"] = tuk.round(5).to_dict("records")

# Salary summary by department with 95% confidence intervals
sd_rows = []
for k, v in g.items():
    se = v.std(ddof=1) / np.sqrt(len(v)); t = stats.t.ppf(.975, len(v) - 1)
    sd_rows.append({"department": k, "n": len(v), "mean": v.mean(), "median": np.median(v), "std": v.std(ddof=1),
                    "ci95_low": v.mean() - t * se, "ci95_high": v.mean() + t * se})
sal_dept = pd.DataFrame(sd_rows).sort_values("mean", ascending=False)
sal_dept.to_csv(f"{OUT}/salary_by_department.csv", index=False)
R["salary_by_dept"] = sal_dept.round(2).to_dict("records")

# --- H2: gender pay gap (Male vs Female) ----------------------------------
m, f = d.loc[d.gender == "Male", "salary"].dropna(), d.loc[d.gender == "Female", "salary"].dropna()
tt = stats.ttest_ind(m, f, equal_var=False)
pooled = np.sqrt(((len(m) - 1) * m.var() + (len(f) - 1) * f.var()) / (len(m) + len(f) - 2))
add_test("H2", "Mean salary of male and female employees is equal", "Welch t-test", "t", tt.statistic,
         round(tt.df, 1), tt.pvalue, "Cohen's d", (m.mean() - f.mean()) / pooled,
         "Non-binary and Not Specified groups are too small for a reliable comparison")
mw = stats.mannwhitneyu(m, f)
add_test("H2b", "Salary distributions of male and female employees are equal", "Mann-Whitney U", "U", mw.statistic,
         "", mw.pvalue, "rank-biserial r", 1 - 2 * mw.statistic / (len(m) * len(f)), "Non-parametric confirmation of H2")
R["gender_salary"] = {"male_mean": m.mean(), "female_mean": f.mean(), "male_n": len(m), "female_n": len(f),
                      "diff": m.mean() - f.mean()}

# --- H3, H4: performance and engagement across departments ---------------
for tid, col, lab in [("H3", "performance_rating", "Performance ratings"), ("H4", "engagement_score", "Engagement scores")]:
    gg = groups(col)
    H, p = stats.kruskal(*gg.values())
    n_all = sum(len(v) for v in gg.values())
    add_test(tid, f"{lab} have the same distribution in all departments", "Kruskal-Wallis", "H", H,
             len(gg) - 1, p, "epsilon-squared", H / (n_all - 1))
    R[f"{col}_by_dept"] = {k: {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v)),
                                "ci95": float(stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))}
                           for k, v in gg.items()}

# --- H8: is the average rating different from the scale midpoint (3)? ----
x = d["performance_rating"].dropna()
t1 = stats.ttest_1samp(x, 3)
add_test("H8", "Mean performance rating equals the scale midpoint of 3", "One-sample t-test", "t", t1.statistic,
         len(x) - 1, t1.pvalue, "Cohen's d", (x.mean() - 3) / x.std(ddof=1))
wx = stats.wilcoxon(x - 3, zero_method="wilcox")
add_test("H8b", "Median performance rating equals 3", "Wilcoxon signed-rank", "W", wx.statistic, "", wx.pvalue,
         "-", float("nan"), "Non-parametric confirmation of H8 (ratings are ordinal)")

# ==========================================================================
# 4. ATTRITION ANALYSIS
# ==========================================================================
R["attrition_overall"] = {"left": int(d.left_company.sum()), "n": len(d), "rate": float(d.left_company.mean())}


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


att = []
for k, v in d.groupby("department"):
    lo, hi = wilson(int(v.left_company.sum()), len(v))
    att.append({"department": k, "employees": len(v), "left": int(v.left_company.sum()),
                "attrition_rate": v.left_company.mean(), "ci95_low": lo, "ci95_high": hi})
att = pd.DataFrame(att).sort_values("attrition_rate", ascending=False)
att.to_csv(f"{OUT}/attrition_by_department.csv", index=False)
R["attrition_by_dept"] = att.round(4).to_dict("records")

for tid, col, lab in [("H6a", "department", "department"), ("H6b", "location", "location")]:
    ct = pd.crosstab(d[col], d.left_company)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    add_test(tid, f"Leaving the company is independent of {lab}", "Chi-square test of independence", "chi2", chi2,
             dof, p, "Cramer's V", v)

# Leavers vs current staff on the numeric metrics (Mann-Whitney; effect = rank-biserial r)
leaver_rows = []
for i, c in enumerate(["performance_rating", "engagement_score", "absence_days", "salary", "age"]):
    a, b = d.loc[d.left_company == 1, c].dropna(), d.loc[d.left_company == 0, c].dropna()
    u = stats.mannwhitneyu(a, b)
    rb = 1 - 2 * u.statistic / (len(a) * len(b))
    add_test(f"H7{'abcde'[i]}", f"{LABEL[c]} is the same for leavers and current employees", "Mann-Whitney U", "U",
             u.statistic, "", u.pvalue, "rank-biserial r", rb)
    leaver_rows.append({"variable": c, "leavers_mean": a.mean(), "current_mean": b.mean(), "leavers_n": len(a),
                        "current_n": len(b)})
R["leavers_vs_current"] = pd.DataFrame(leaver_rows).round(3).to_dict("records")

# ---- Holm adjustment over the whole family of confirmatory tests ----------
def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1, running)
    return adj


T = pd.DataFrame(tests)
T["p_holm"] = holm(T["p_value"].values)
T["significant_raw"] = T["p_value"] < ALPHA
T["significant_holm"] = T["p_holm"] < ALPHA
T.to_csv(f"{OUT}/hypothesis_tests.csv", index=False)
R["tests"] = T.replace({np.nan: None}).round(6).to_dict("records")

# ==========================================================================
# 5. CORRELATION ANALYSIS  (Pearson and Spearman, pairwise-complete)
# ==========================================================================
corr_rows = []
for i, a in enumerate(NUM):
    for b in NUM[i + 1:]:
        sub = d[[a, b]].dropna()
        pr, pp = stats.pearsonr(sub[a], sub[b])
        sr, sp = stats.spearmanr(sub[a], sub[b])
        corr_rows.append({"var_x": a, "var_y": b, "n": len(sub), "pearson_r": pr, "pearson_p": pp,
                          "spearman_rho": sr, "spearman_p": sp})
C = pd.DataFrame(corr_rows)
C["spearman_p_holm"] = holm(C["spearman_p"].values)
C["significant_holm"] = C["spearman_p_holm"] < ALPHA
C.to_csv(f"{OUT}/correlations.csv", index=False)
R["correlations"] = C.round(5).to_dict("records")
spear = d[NUM].corr(method="spearman")
R["spearman_matrix"] = spear.round(4).to_dict()
# Smallest correlation detectable with 80% power at this sample size
n_corr = int(C["n"].min())
R["min_detectable_r"] = float(np.tanh((stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(0.8)) / np.sqrt(n_corr - 3)))
R["n_corr_min"] = n_corr

# ==========================================================================
# 6. MULTIPLE REGRESSION: what explains salary?
# ==========================================================================
reg = d[["salary", "department", "tenure_years", "performance_rating", "gender"]].dropna()
reg = reg[reg.gender.isin(["Male", "Female"])]
X = pd.get_dummies(reg[["department"]], drop_first=False).astype(float)
X = X.drop(columns="department_Human Resources")          # reference category = Human Resources
X["tenure_years"] = reg["tenure_years"]
X["performance_rating"] = reg["performance_rating"]
X["female"] = (reg["gender"] == "Female").astype(float)
X.insert(0, "intercept", 1.0)
y = reg["salary"].values
Xm = X.values
beta = np.linalg.solve(Xm.T @ Xm, Xm.T @ y)
res = y - Xm @ beta
n_obs, k = Xm.shape
sigma2 = res @ res / (n_obs - k)
cov = sigma2 * np.linalg.inv(Xm.T @ Xm)
se = np.sqrt(np.diag(cov))
tv = beta / se
pv = 2 * (1 - stats.t.cdf(np.abs(tv), n_obs - k))
tcrit = stats.t.ppf(.975, n_obs - k)
sst = ((y - y.mean()) ** 2).sum()
r2 = 1 - (res @ res) / sst
adj = 1 - (1 - r2) * (n_obs - 1) / (n_obs - k)
fstat = (r2 / (k - 1)) / ((1 - r2) / (n_obs - k))
fp = 1 - stats.f.cdf(fstat, k - 1, n_obs - k)
RG = pd.DataFrame({"term": X.columns, "coefficient": beta, "std_error": se, "t": tv, "p_value": pv,
                   "ci95_low": beta - tcrit * se, "ci95_high": beta + tcrit * se})
RG.to_csv(f"{OUT}/regression_salary.csv", index=False)
R["regression"] = {"n": int(n_obs), "r2": r2, "adj_r2": adj, "F": fstat, "F_df": [k - 1, int(n_obs - k)], "F_p": fp,
                   "coefs": RG.round(5).to_dict("records"), "reference": "Human Resources, male"}

# ==========================================================================
# 7. OUTLIERS AND ANOMALIES
# ==========================================================================
out_rows = []
for c in NUM:
    x = d[c].dropna()
    q1, q3 = x.quantile(.25), x.quantile(.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = (x - x.mean()) / x.std(ddof=1)
    out_rows.append({"variable": c, "q1": q1, "q3": q3, "lower_fence": lo, "upper_fence": hi,
                     "n_below": int((x < lo).sum()), "n_above": int((x > hi).sum()),
                     "n_outliers_iqr": int(((x < lo) | (x > hi)).sum()), "n_abs_z_gt_3": int((z.abs() > 3).sum()),
                     "pct_outliers": 100 * ((x < lo) | (x > hi)).mean()})
O = pd.DataFrame(out_rows)
O.to_csv(f"{OUT}/outliers.csv", index=False)
R["outliers"] = O.round(3).to_dict("records")
R["top_absence"] = d.nlargest(8, "absence_days")[["employee_id", "department", "absence_days", "employment_status"]].to_dict("records")
R["top_salary"] = d.nlargest(5, "salary")[["employee_id", "department", "job_title", "salary"]].to_dict("records")
R["absence_ge_20"] = int((d.absence_days >= 20).sum())
R["absence_share_top5pct"] = float(d.absence_days.nlargest(int(.05 * len(d))).sum() / d.absence_days.sum())

# ==========================================================================
# 8. FIGURES
# ==========================================================================
def save(fig, name):
    fig.savefig(f"{OUT}/figures/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Fig 1: distributions
fig, axs = plt.subplots(2, 3, figsize=(8.2, 4.8))
for ax, c, col in zip(axs.flat, ["salary", "performance_rating", "engagement_score", "absence_days", "age", "tenure_years"],
                      [BLUE, ORANGE, BLUE, ORANGE, BLUE, ORANGE]):
    x = d[c].dropna()
    if c == "performance_rating":
        vc = x.value_counts().sort_index(); ax.bar(vc.index.astype(int), vc.values, color=col)
    else:
        ax.hist(x, bins=25, color=col, edgecolor="white", linewidth=.4)
        ax.axvline(x.mean(), color=NAVY, ls="--", lw=1, label=f"mean {x.mean():,.1f}")
        ax.axvline(x.median(), color=GREEN, ls="-", lw=1, label=f"median {x.median():,.1f}")
        ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"{LABEL[c]} (skew {stats.skew(x):.2f})", fontsize=9)
    ax.set_ylabel("Employees")
fig.tight_layout(); save(fig, "fig_distributions")

# Fig 2: salary by department boxplot
order = sal_dept["department"].tolist()
fig, ax = plt.subplots(figsize=(7.2, 3.4))
bp = ax.boxplot([g[k] for k in order], patch_artist=True, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor=NAVY, markersize=5),
                medianprops=dict(color="black"))
for patch in bp["boxes"]:
    patch.set(facecolor="#9DB7E5", edgecolor=NAVY)
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order, rotation=15)   # set labels manually: works in every matplotlib version
ax.set_ylabel("Salary"); ax.set_title("Salary by department (diamond = mean)", fontsize=10)
fig.tight_layout(); save(fig, "fig_salary_dept")

# Fig 3: Spearman correlation heatmap
fig, ax = plt.subplots(figsize=(6.2, 4.8))
im = ax.imshow(spear.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(NUM))); ax.set_yticks(range(len(NUM)))
ax.set_xticklabels([LABEL[c] for c in NUM], rotation=40, ha="right"); ax.set_yticklabels([LABEL[c] for c in NUM])
for i in range(len(NUM)):
    for j in range(len(NUM)):
        ax.text(j, i, f"{spear.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(spear.values[i, j]) > .6 else "black")
fig.colorbar(im, ax=ax, shrink=.8, label="Spearman rho"); ax.spines[:].set_visible(False)
ax.set_title("Spearman correlation matrix", fontsize=10)
fig.tight_layout(); save(fig, "fig_corr_heatmap")

# Fig 4: scatter plots of the key HR relationships
fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.4))
pairs = [("engagement_score", "performance_rating"), ("performance_rating", "salary"),
         ("engagement_score", "absence_days"), ("tenure_years", "salary")]
for ax, (a, b) in zip(axs.flat, pairs):
    sub = d[[a, b]].dropna()
    jit = np.random.default_rng(1).normal(0, .06, len(sub)) if sub[a].nunique() < 8 else 0
    ax.scatter(sub[a] + jit, sub[b], s=7, alpha=.35, color=BLUE)
    sl, ic, r, p, _ = stats.linregress(sub[a], sub[b])
    xs = np.linspace(sub[a].min(), sub[a].max(), 50)
    ax.plot(xs, ic + sl * xs, color=ORANGE, lw=1.6)
    ax.set_xlabel(LABEL[a]); ax.set_ylabel(LABEL[b]); ax.set_title(f"r = {r:.2f}, p = {p:.2f}", fontsize=9)
fig.tight_layout(); save(fig, "fig_scatter")

# Fig 5: attrition by department with 95% CI
fig, ax = plt.subplots(figsize=(7.2, 3.2))
a2 = att.sort_values("attrition_rate")
ax.barh(a2.department, 100 * a2.attrition_rate, color=BLUE,
        xerr=[100 * (a2.attrition_rate - a2.ci95_low), 100 * (a2.ci95_high - a2.attrition_rate)],
        error_kw=dict(ecolor=GREY, capsize=3))
ax.axvline(100 * d.left_company.mean(), color=ORANGE, ls="--", label="Company average")
ax.set_xlabel("Employees who left (%) with 95% confidence interval"); ax.legend(frameon=False)
fig.tight_layout(); save(fig, "fig_attrition")

# Fig 6: performance & engagement by department (mean +/- 95% CI)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0))
for ax, col, lab in zip(axs, ["performance_rating", "engagement_score"], ["Mean performance rating", "Mean engagement score"]):
    dd = R[f"{col}_by_dept"]; ks = sorted(dd, key=lambda k: dd[k]["mean"])
    ax.errorbar([dd[k]["mean"] for k in ks], range(len(ks)), xerr=[dd[k]["ci95"] for k in ks], fmt="o", color=NAVY, capsize=3)
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks); ax.set_xlabel(lab + " (95% CI)")
    ax.axvline(d[col].mean(), color=ORANGE, ls="--", lw=1)
fig.tight_layout(); save(fig, "fig_dept_means")

# Fig 7: outlier boxplots (absence_days, salary) with fences
fig, axs = plt.subplots(1, 3, figsize=(7.8, 3.0))
for ax, c in zip(axs, ["absence_days", "salary", "engagement_score"]):
    ax.boxplot(d[c].dropna(), patch_artist=True, boxprops=dict(facecolor="#9DB7E5", edgecolor=NAVY),
               flierprops=dict(marker="o", markerfacecolor=ORANGE, markeredgecolor=ORANGE, markersize=3))
    ax.set_title(f"{LABEL[c]}\n{int(O.loc[O.variable == c, 'n_outliers_iqr'].iloc[0])} IQR outliers", fontsize=9)
    ax.set_xticks([])
fig.tight_layout(); save(fig, "fig_outliers")

# Fig 8: regression coefficients
fig, ax = plt.subplots(figsize=(7.0, 3.4))
rr = RG[RG.term != "intercept"].copy()
rr["term"] = rr["term"].str.replace("department_", "Dept: ").str.replace("_", " ")
ax.errorbar(rr.coefficient, range(len(rr)), xerr=[rr.coefficient - rr.ci95_low, rr.ci95_high - rr.coefficient],
            fmt="o", color=NAVY, capsize=3)
ax.axvline(0, color=ORANGE, ls="--"); ax.set_yticks(range(len(rr))); ax.set_yticklabels(rr.term)
ax.set_xlabel("Effect on salary (95% CI); reference = Human Resources, male")
fig.tight_layout(); save(fig, "fig_regression")

# ==========================================================================
# 9. SAVE RESULTS
# ==========================================================================
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o


with open(f"{OUT}/results.json", "w") as fh:
    json.dump(clean(R), fh, indent=1, default=str)
print("Analysis complete. Results written to", OUT)
print(T[["id", "test", "p_value", "p_holm", "effect_size"]].round(4).to_string(index=False))
