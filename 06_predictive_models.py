"""
06_predictive_models.py  -  WEEK 4: predictive analytics for HR
================================================================
MAIN QUESTION   Can we predict which employees will leave (attrition)?
CONTRAST CASE   Can we predict an employee's salary? (a question where Week 2 found real signal)

INPUT   cleaned_hr_data.csv (Week 1)
OUTPUT  model_output/  ->  metrics.json, test_predictions.csv, attrition_model.joblib, salary_model.joblib, figures/*.png

PIPELINE
    1. Define the target and remove anything that leaks the answer
    2. Engineer features; preprocess INSIDE a scikit-learn Pipeline (so test data never influences training)
    3. Stratified 75/25 train/test split (the test set is touched only once, at the end)
    4. Tune three algorithms + a baseline with 5-fold cross-validation on the training data only
    5. Nested cross-validation for an unbiased estimate of each algorithm's skill
    6. Evaluate on the untouched test set: ROC-AUC, PR-AUC, confusion matrix, bootstrap CI, permutation test
    7. Explain the model (permutation importance, decision-tree rules, gains chart)
"""
import json
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_recall_curve, precision_score, r2_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")
SEED = 42
OUT = os.environ.get("OUT_DIR", "model_output")
os.makedirs(f"{OUT}/figures", exist_ok=True)
REF = pd.Timestamp("2026-12-01")
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, RED, GREY, NAVY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#7F7F7F", "#1F3864"
M = {}   # all numbers for the report

# ==========================================================================
# 1. DATA AND TARGET
# ==========================================================================
path = next(p for p in ["cleaned_hr_data.csv", "data/cleaned_hr_data.csv"] if os.path.exists(p))
d = pd.read_csv(path, parse_dates=["hire_date"])
# Values imputed in Week 1 are set back to missing; the Pipeline re-imputes them (and adds a missing-indicator) using TRAINING data only.
d.loc[d.salary_imputed, "salary"] = np.nan
d.loc[d.engagement_imputed, "engagement_score"] = np.nan
y = (d.employment_status == "Terminated").astype(int)        # 1 = has left the company
M["n"], M["leavers"], M["rate"] = len(d), int(y.sum()), float(y.mean())

# ---- feature engineering (only information known BEFORE someone leaves) ----
d["years_since_hire"] = (REF - d.hire_date).dt.days / 365.25          # exposure time to the snapshot date, not to the exit date
dept_median = d.groupby("department")["salary"].transform("median")   # uses salary + department only, never the target
d["compa_ratio"] = d["salary"] / dept_median                           # pay relative to the department's typical pay

# DELIBERATELY EXCLUDED:
#   employment_status, termination_date, tenure_years -> they contain or are derived from the answer (data leakage)
#   gender, age / date_of_birth                        -> protected characteristics: must not drive HR decisions
#   employee_id, names, email                          -> identifiers
NUM = ["salary", "compa_ratio", "bonus_pct", "performance_rating", "engagement_score", "absence_days", "years_since_hire"]
CAT = ["department", "job_title", "location"]
X = d[NUM + CAT]
M["features"] = NUM + CAT

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), NUM),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
])

# ==========================================================================
# 2. TRAIN / TEST SPLIT  (stratified so both parts keep the same ~16% leaver rate)
# ==========================================================================
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
M["train_n"], M["test_n"] = len(Xtr), len(Xte)
M["train_leavers"], M["test_leavers"] = int(ytr.sum()), int(yte.sum())
M["baseline_accuracy"] = float(1 - yte.mean())           # accuracy of "nobody leaves"

# ==========================================================================
# 3. MODELS AND TUNING GRIDS
# ==========================================================================
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
specs = {
    "Logistic regression": (LogisticRegression(class_weight="balanced", max_iter=3000), {"clf__C": [0.001, 0.01, 0.1, 1, 10]}),
    "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                      {"clf__max_depth": [2, 3, 4, 5], "clf__min_samples_leaf": [10, 20, 40]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
                      {"clf__max_depth": [3, 5, 8], "clf__min_samples_leaf": [5, 10, 20]}),
}
fitted, M["tuning"], M["nested_cv"] = {}, {}, {}
for name, (est, grid) in specs.items():
    pipe = Pipeline([("pre", pre), ("clf", est)])
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(Xtr, ytr)        # tuning uses TRAINING data only
    fitted[name] = gs.best_estimator_
    M["tuning"][name] = {"best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}, "cv_auc": float(gs.best_score_),
                         "cv_auc_std": float(gs.cv_results_["std_test_score"][gs.best_index_]), "grid_size": len(gs.cv_results_["params"])}
    # nested CV: tuning happens inside every outer fold, so the score is not inflated by tuning
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
    inner = GridSearchCV(pipe, grid, scoring="roc_auc", cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=-1)
    sc = cross_val_score(inner, X, y, scoring="roc_auc", cv=outer)
    M["nested_cv"][name] = {"scores": sc.tolist(), "mean": float(sc.mean()), "std": float(sc.std())}
base = Pipeline([("pre", pre), ("clf", DummyClassifier(strategy="prior"))]).fit(Xtr, ytr)

# OPERATING POINT: HR can only follow up a limited number of people, so each model flags the 20% of employees with the
# highest predicted risk. The cut-off is taken from OUT-OF-FOLD training predictions (never from the test set).
FLAG_SHARE = 0.20
M["flag_share"] = FLAG_SHARE
def best_threshold(model):
    oof = cross_val_predict(model, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    return float(np.percentile(oof, 100 * (1 - FLAG_SHARE)))

# ==========================================================================
# 4. EVALUATION ON THE UNTOUCHED TEST SET
# ==========================================================================
rng = np.random.default_rng(SEED)
M["test"], proba, thr = {}, {}, {}
for name, model in fitted.items():
    p = model.predict_proba(Xte)[:, 1]
    proba[name] = p
    thr[name] = best_threshold(model)
    pred = (p >= thr[name]).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    boots = []
    yv = yte.values
    for _ in range(1000):                                               # bootstrap 95% CI of the AUC
        i = rng.integers(0, len(yv), len(yv))
        if yv[i].min() != yv[i].max():
            boots.append(roc_auc_score(yv[i], p[i]))
    auc = roc_auc_score(yte, p)
    perm = [roc_auc_score(rng.permutation(yv), p) for _ in range(2000)]      # permutation test: is the AUC better than chance?
    M["test"][name] = {"auc": float(auc), "auc_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                       "perm_p": float((np.sum(np.array(perm) >= auc) + 1) / (len(perm) + 1)), "pr_auc": float(average_precision_score(yte, p)),
                       "threshold": thr[name], "accuracy": float(accuracy_score(yte, pred)), "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
                       "precision": float(precision_score(yte, pred, zero_division=0)), "recall": float(recall_score(yte, pred)),
                       "f1": float(f1_score(yte, pred)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
pb = base.predict_proba(Xte)[:, 1]
M["test"]["Baseline (nobody leaves)"] = {"auc": float(roc_auc_score(yte, pb)), "accuracy": M["baseline_accuracy"], "recall": 0.0, "precision": 0.0}
best_name = max(M["tuning"], key=lambda k: M["tuning"][k]["cv_auc"])        # chosen on CV score, never on test score
M["best_model"] = best_name
best = fitted[best_name]

# ==========================================================================
# 5. EXPLAINING THE MODEL
# ==========================================================================
pi = permutation_importance(best, Xte, yte, scoring="roc_auc", n_repeats=50, random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({"feature": X.columns, "mean": pi.importances_mean, "std": pi.importances_std}).sort_values("mean", ascending=False)
M["importance"] = imp.round(5).to_dict("records")
# gains: share of real leavers found in the top x% of employees ranked by predicted risk
order = np.argsort(-proba[best_name]); cum = np.cumsum(yte.values[order]) / yte.sum()
M["gains_top20"] = float(cum[int(0.2 * len(cum)) - 1])
M["gains_top10"] = float(cum[int(0.1 * len(cum)) - 1])

# ==========================================================================
# 6. FIGURES
# ==========================================================================
def save(fig, name):
    fig.savefig(f"{OUT}/figures/{name}.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

cols = {"Logistic regression": BLUE, "Decision tree": ORANGE, "Random forest": GREEN}
fig, ax = plt.subplots(figsize=(5.2, 4.6))                       # ROC
for n_, p in proba.items():
    f_, t_, _ = roc_curve(yte, p); ax.plot(f_, t_, color=cols[n_], lw=2, label=f"{n_} (AUC {M['test'][n_]['auc']:.2f})")
ax.plot([0, 1], [0, 1], "--", color=GREY, label="Random guessing (AUC 0.50)")
ax.set(xlabel="False positive rate (stayers wrongly flagged)", ylabel="True positive rate (leavers caught)", title="ROC curves on the test set")
ax.legend(frameon=False, fontsize=8, loc="lower right"); save(fig, "fig_roc")

fig, ax = plt.subplots(figsize=(5.2, 4.2))                       # precision-recall
for n_, p in proba.items():
    pr, rc, _ = precision_recall_curve(yte, p); ax.plot(rc, pr, color=cols[n_], lw=2, label=f"{n_} (PR-AUC {M['test'][n_]['pr_auc']:.2f})")
ax.axhline(yte.mean(), ls="--", color=GREY, label=f"Random guessing ({yte.mean():.2f})")
ax.set(xlabel="Recall (leavers caught)", ylabel="Precision (flagged who really leave)", title="Precision-recall curves on the test set", ylim=(0, 1))
ax.legend(frameon=False, fontsize=8); save(fig, "fig_pr")

fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.9))                # confusion matrices
for ax, n_ in zip(axs, fitted):
    t = M["test"][n_]; cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.4)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13, fontweight="bold", color="white" if cm[i, j] > cm.max() * .6 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Predicted\nstays", "Predicted\nleaves"]); ax.set_yticklabels(["Actually\nstays", "Actually\nleaves"])
    ax.set_title(f"{n_}\n(flag top 20% by risk)", fontsize=9); ax.spines[:].set_visible(False)
fig.tight_layout(); save(fig, "fig_confusion")

fig, ax = plt.subplots(figsize=(5.4, 3.4))                       # nested CV scores
for i, n_ in enumerate(fitted):
    s = M["nested_cv"][n_]["scores"]; ax.scatter([i] * len(s), s, color=cols[n_], s=28, zorder=3)
    ax.errorbar(i, np.mean(s), yerr=np.std(s), color="black", capsize=5, lw=1.5, zorder=4)
ax.axhline(0.5, ls="--", color=GREY); ax.text(2.45, 0.505, "chance = 0.50", ha="right", color=GREY, fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(list(fitted)); ax.set_ylabel("ROC-AUC (nested 5-fold CV)"); ax.set_title("Unbiased skill estimate per algorithm")
save(fig, "fig_nested_cv")

fig, ax = plt.subplots(figsize=(5.8, 3.6))                       # permutation importance
top = imp.head(10).iloc[::-1]
ax.barh(top.feature, top["mean"], xerr=top["std"], color=BLUE, error_kw=dict(ecolor=GREY, capsize=3)); ax.axvline(0, color="black", lw=.8)
ax.set(xlabel="Drop in test AUC when the feature is shuffled", title=f"Permutation importance ({best_name})"); save(fig, "fig_importance")

fig, ax = plt.subplots(figsize=(5.2, 3.9))                       # gains
xs = np.arange(1, len(cum) + 1) / len(cum) * 100
ax.plot(xs, cum * 100, color=BLUE, lw=2.2, label=f"{best_name}"); ax.plot([0, 100], [0, 100], "--", color=GREY, label="Random selection")
ax.set(xlabel="Employees reviewed, highest predicted risk first (%)", ylabel="Real leavers found (%)", title="Cumulative gains chart"); ax.legend(frameon=False)
save(fig, "fig_gains")

pr_, rc_, th_ = precision_recall_curve(yte, proba[best_name])    # threshold trade-off
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.plot(th_, pr_[:-1], color=ORANGE, lw=2, label="Precision"); ax.plot(th_, rc_[:-1], color=BLUE, lw=2, label="Recall")
ax.axvline(thr[best_name], ls=":", color=GREY); ax.set(xlabel="Decision threshold", ylabel="Score", title=f"Threshold trade-off ({best_name})"); ax.legend(frameon=False)
save(fig, "fig_threshold")

# for readability the illustrative tree uses UNSCALED numbers (thresholds in real units such as days and years)
pre_tree = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True))]), NUM),
                              ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
shown = Pipeline([("pre", pre_tree), ("clf", DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, class_weight="balanced", random_state=SEED))]).fit(Xtr, ytr)
fig, ax = plt.subplots(figsize=(9, 4.2))                          # illustrative shallow tree (explainability)
fn_ = [n.split("__", 1)[1] for n in shown["pre"].get_feature_names_out()]
plot_tree(shown["clf"], feature_names=fn_, class_names=["stays", "leaves"], filled=True, rounded=True, fontsize=7, ax=ax, impurity=False)
save(fig, "fig_tree")

# ==========================================================================
# 7. CONTRAST CASE: predicting salary (a regression problem where signal exists)
# ==========================================================================
s = d[d.salary.notna()].copy()
SNUM = ["performance_rating", "engagement_score", "absence_days", "years_since_hire", "bonus_pct"]
spre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), SNUM),
                          ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
Xs, ys = s[SNUM + CAT], s["salary"]
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.25, random_state=SEED)
regs = {"Baseline (mean salary)": DummyRegressor(), "Ridge regression": Ridge(alpha=10),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1)}
M["salary"], sp = {}, {}
for n_, est in regs.items():
    m_ = Pipeline([("pre", spre), ("clf", est)]).fit(Xs_tr, ys_tr); p_ = m_.predict(Xs_te); sp[n_] = (m_, p_)
    cvr = cross_val_score(Pipeline([("pre", spre), ("clf", est)]), Xs_tr, ys_tr, scoring="r2", cv=KFold(5, shuffle=True, random_state=SEED))
    M["salary"][n_] = {"r2": float(r2_score(ys_te, p_)), "rmse": float(np.sqrt(mean_squared_error(ys_te, p_))), "mae": float(mean_absolute_error(ys_te, p_)),
                       "cv_r2": float(cvr.mean())}
M["salary"]["n_train"], M["salary"]["n_test"] = len(Xs_tr), len(Xs_te)
sbest = "Ridge regression" if M["salary"]["Ridge regression"]["cv_r2"] >= M["salary"]["Random forest"]["cv_r2"] else "Random forest"
M["salary_best"] = sbest
spi = permutation_importance(sp[sbest][0], Xs_te, ys_te, scoring="r2", n_repeats=30, random_state=SEED, n_jobs=-1)
simp = pd.DataFrame({"feature": Xs.columns, "mean": spi.importances_mean, "std": spi.importances_std}).sort_values("mean", ascending=False)
M["salary_importance"] = simp.round(5).to_dict("records")
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
axs[0].scatter(ys_te, sp[sbest][1], s=12, alpha=.5, color=BLUE); lim = [ys_te.min(), ys_te.max()]; axs[0].plot(lim, lim, "--", color=RED)
axs[0].set(xlabel="Actual salary", ylabel="Predicted salary", title=f"{sbest}: R-squared {M['salary'][sbest]['r2']:.2f}")
t2 = simp.head(6).iloc[::-1]; axs[1].barh(t2.feature, t2["mean"], xerr=t2["std"], color=BLUE, error_kw=dict(ecolor=GREY, capsize=3))
axs[1].set(xlabel="Drop in R-squared when shuffled", title="What drives the salary prediction")
fig.tight_layout(); save(fig, "fig_salary_model")

# ==========================================================================
# 8. SAVE MODELS AND RESULTS
# ==========================================================================
joblib.dump(best, f"{OUT}/attrition_model.joblib")
joblib.dump(sp[sbest][0], f"{OUT}/salary_model.joblib")
pd.DataFrame({"employee_id": d.loc[Xte.index, "employee_id"].values, "actual_left": yte.values,
              "predicted_risk": np.round(proba[best_name], 4)}).sort_values("predicted_risk", ascending=False).to_csv(f"{OUT}/test_predictions.csv", index=False)
with open(f"{OUT}/metrics.json", "w") as fh:
    json.dump(M, fh, indent=1, default=float)

# ---- how the saved model would be used on new employees ----
# model = joblib.load("model_output/attrition_model.joblib")
# risk = model.predict_proba(new_employees[NUM + CAT])[:, 1]      # probability of leaving, between 0 and 1
print("best attrition model (by CV AUC):", best_name)
for n_, t in M["test"].items():
    print(f"{n_:28s} test AUC {t['auc']:.3f}  acc {t['accuracy']:.3f}  recall {t['recall']:.3f}")
print("nested CV AUC:", {k: round(v["mean"], 3) for k, v in M["nested_cv"].items()})
print("salary R2:", {k: round(v["r2"], 3) for k, v in M["salary"].items() if isinstance(v, dict)})
