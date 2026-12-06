"""
05_build_dashboard.py  -  WEEK 3: interactive HR dashboard
===========================================================
Reads cleaned_hr_data.csv (Week 1) and builds hr_dashboard.html: ONE self-contained file
(charts, styling and the Plotly library are all inside it), so it opens offline in any browser.

Design choices (explained in the Week 3 report):
  * KPI cards first, then charts ordered from "what" to "why" to "so what".
  * Colour-blind-safe palette (Okabe-Ito); every chart has axis titles, legend or labels, and a plain-English takeaway.
  * Imputed salary / engagement values are excluded, as in Week 2.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from scipy import stats

BLUE, ORANGE, GREEN, RED, SKY, PINK, GREY, NAVY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#7F7F7F", "#1F3864"
FONT = dict(family="Arial, sans-serif", size=13, color="#222")

# ---------------------------------------------------------------- data
path = "cleaned_hr_data.csv"
try:
    d = pd.read_csv(path, parse_dates=["hire_date", "termination_date"])
except FileNotFoundError:
    d = pd.read_csv("data/" + path, parse_dates=["hire_date", "termination_date"])
d.loc[d.salary_imputed, "salary"] = np.nan
d.loc[d.engagement_imputed, "engagement_score"] = np.nan
d["left"] = (d.employment_status == "Terminated").astype(int)
N = len(d)
dept = d.groupby("department").agg(n=("employee_id", "count"), left=("left", "sum"), salary=("salary", "mean"),
                                   perf=("performance_rating", "mean"), eng=("engagement_score", "mean"),
                                   absn=("absence_days", "mean"), ten=("tenure_years", "mean")).reset_index()
dept["rate"] = 100 * dept.left / dept.n
dept = dept.sort_values("n", ascending=False)
hr_row, en_row = dept[dept.department == "Human Resources"].iloc[0], dept[dept.department == "Engineering"].iloc[0]
rate_all = 100 * d.left.mean()
rc = d.performance_rating.value_counts().sort_index()
share45 = 100 * (rc[4] + rc[5]) / rc.sum()
ab = np.sort(d.absence_days.values)[::-1]
cum = np.cumsum(ab) / ab.sum() * 100
top5 = cum[int(.05 * N) - 1]
medians = d.groupby("department").salary.median().sort_values()
gap = medians.iloc[-1] - medians.loc["Human Resources"]


def base(fig, h=380, **kw):
    kw.setdefault("margin", dict(l=60, r=30, t=20, b=60))      # callers may override the margin
    fig.update_layout(template="plotly_white", font=FONT, height=h, legend=dict(orientation="h", y=-0.28), **kw)
    fig.update_xaxes(automargin=True)
    return fig


# ---------------------------------------------------------------- charts
# 1 headcount + attrition by department
f1 = go.Figure()
f1.add_bar(x=dept.department, y=dept.n, name="Headcount (left axis)", marker_color=SKY,
           hovertemplate="%{x}<br>Employees: %{y}<extra></extra>")
f1.add_scatter(x=dept.department, y=dept.rate, name="Attrition % (right axis)", mode="lines+markers+text", yaxis="y2", cliponaxis=False,
               line=dict(color=RED, width=3), marker=dict(size=10), text=[f"{v:.1f}%" for v in dept.rate],
               textposition="top center", hovertemplate="%{x}<br>Attrition: %{y:.1f}%<extra></extra>")
f1.add_scatter(x=dept.department, y=[rate_all] * len(dept), yaxis="y2", mode="lines", name=f"Company average ({rate_all:.1f}%)",
               line=dict(color=GREY, dash="dash"), hoverinfo="skip")
base(f1, yaxis=dict(title="Employees", range=[0, 230]), yaxis2=dict(title="Attrition rate (%)", overlaying="y", side="right", range=[0, 30], tickmode="array", tickvals=[0, 5, 10, 15, 20, 25, 30]))
f1.add_annotation(x="Human Resources", y=hr_row.rate, yref="y2", ax=60, ay=-55, text="Highest, but not statistically<br>significant (p = 0.11)",
                  showarrow=True, arrowhead=2, font=dict(size=11, color=RED))

# 2 salary distribution by department
order = medians.index[::-1]
f2 = go.Figure()
for k in order:
    f2.add_box(y=d[d.department == k].salary.dropna(), name=k, marker_color=BLUE if k != "Engineering" else ORANGE, boxmean=True,
               hovertemplate="%{y:,.0f}<extra>" + k + "</extra>", showlegend=False)
base(f2, yaxis=dict(title="Salary", tickformat=","), xaxis=dict(title="Department (diamond = mean, line = median)"))
f2.add_annotation(x="Engineering", y=medians.iloc[-1], ax=110, ay=-60, showarrow=True, arrowhead=2, font=dict(size=11),
                  text=f"Engineering median is {gap:,.0f}<br>above Human Resources")

# 3 metric explorer (dropdown)
mets = {"Average salary": ("salary", "Salary", ",.0f"), "Average performance rating (1-5)": ("perf", "Rating", ".2f"),
        "Average engagement score (0-100)": ("eng", "Score", ".1f"), "Average absence days": ("absn", "Days", ".1f"),
        "Average tenure (years)": ("ten", "Years", ".1f"), "Attrition rate (%)": ("rate", "Percent", ".1f")}
dd = dept.sort_values("department")
f3 = go.Figure(go.Bar(x=dd.department, y=dd.salary, marker_color=BLUE, hovertemplate="%{x}<br>%{y:,.0f}<extra></extra>"))
f3.update_layout(updatemenus=[dict(type="dropdown", x=0, y=1.18, xanchor="left", buttons=[
    dict(label=lab, method="update", args=[{"y": [dd[c].round(2).tolist()]}, {"yaxis.title.text": ytitle, "yaxis.tickformat": fmt}])
    for lab, (c, ytitle, fmt) in mets.items()])])
base(f3, h=360, yaxis=dict(title="Salary", tickformat=",.0f"), xaxis=dict(title="Department"))

# 4 rating distribution
f4 = go.Figure(go.Bar(x=[str(i) for i in rc.index.astype(int)], y=rc.values, marker_color=[RED, ORANGE, GREY, SKY, BLUE],
                      text=[f"{v / rc.sum():.0%}" for v in rc.values], textposition="outside",
                      hovertemplate="Rating %{x}: %{y} employees<extra></extra>"))
base(f4, h=340, xaxis=dict(title="Performance rating (1 = poor, 5 = excellent)"), yaxis=dict(title="Employees", range=[0, rc.max() * 1.18]))
f4.add_annotation(x="5", y=rc[5] + 70, text=f"{share45:.0f}% rated 4 or 5", showarrow=False, font=dict(size=12, color=BLUE))

# 5 correlation heatmap
cols = ["salary", "bonus_pct", "performance_rating", "engagement_score", "absence_days", "age", "tenure_years"]
labs = ["Salary", "Bonus %", "Performance", "Engagement", "Absence", "Age", "Tenure"]
sp = d[cols].astype(float).corr(method="spearman")
f5 = go.Figure(go.Heatmap(z=sp.values, x=labs, y=labs, zmin=-1, zmax=1, colorscale="RdBu",
                          text=np.round(sp.values, 2), texttemplate="%{text}", colorbar=dict(title="Spearman<br>rho"),
                          hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
base(f5, h=420, yaxis=dict(autorange="reversed"), margin=dict(l=90, r=30, t=20, b=70))

# 6 absence concentration (cumulative share)
f6 = go.Figure()
f6.add_scatter(x=np.arange(1, N + 1) / N * 100, y=cum, name="Actual share of absence days", line=dict(color=RED, width=3),
               hovertemplate="Top %{x:.0f}% of employees: %{y:.0f}% of absence days<extra></extra>")
f6.add_scatter(x=[0, 100], y=[0, 100], name="If absence were spread evenly", line=dict(color=GREY, dash="dash"), hoverinfo="skip")
base(f6, h=360, xaxis=dict(title="Employees ranked from most to least absent (cumulative %)", ticksuffix="%"),
     yaxis=dict(title="Share of all absence days", ticksuffix="%"))
f6.add_annotation(x=5, y=top5, ax=90, ay=40, showarrow=True, arrowhead=2, text=f"Top 5% of employees = {top5:.0f}%<br>of all absence days", font=dict(size=11))

# 7 hires and exits per year
hy = d.hire_date.dt.year.value_counts().sort_index()
ey = d.termination_date.dt.year.value_counts().sort_index()
yrs = list(range(2010, 2027))
f7 = go.Figure()
f7.add_scatter(x=yrs, y=[int(hy.get(y, 0)) for y in yrs], name="Hires", mode="lines+markers", line=dict(color=BLUE, width=3))
f7.add_scatter(x=yrs, y=[int(ey.get(y, 0)) for y in yrs], name="Exits", mode="lines+markers", line=dict(color=ORANGE, width=3))
base(f7, h=340, xaxis=dict(title="Year", dtick=2), yaxis=dict(title="Employees"))
pk = int(ey.idxmax())
f7.add_annotation(x=pk, y=int(ey.max()), text=f"Exits peak in {pk}: {int(ey.max())}", ax=-70, ay=-45, showarrow=True, arrowhead=2, font=dict(size=11))

fig_html = lambda f, i: f.to_html(full_html=False, include_plotlyjs=False, div_id=f"chart{i}", config=dict(displaylogo=False, responsive=True))

# ---------------------------------------------------------------- page
kpis = [("Employees", f"{N:,}", "records in the dataset"), ("Attrition rate", f"{rate_all:.1f}%", f"{int(d.left.sum())} employees have left"),
        ("Median salary", f"{d.salary.median():,.0f}", f"mean {d.salary.mean():,.0f}"), ("Avg performance", f"{d.performance_rating.mean():.2f} / 5", f"{share45:.0f}% rated 4 or 5"),
        ("Avg engagement", f"{d.engagement_score.mean():.1f} / 100", "survey score"), ("Absence days", f"{d.absence_days.median():.0f} median", f"mean {d.absence_days.mean():.1f}, skewed by a few")]
cards = "".join(f'<div class="kpi"><div class="kl">{a}</div><div class="kv">{b}</div><div class="ks">{c}</div></div>' for a, b, c in kpis)
secs = [
    ("1. Where do our people work, and where do they leave?", "Headcount by department with attrition rate. Use it to spot teams losing people faster than average.", f1,
     f"Human Resources loses {hr_row.rate:.1f}% of staff versus {en_row.rate:.1f}% in Engineering. The gap is worth watching, but with about 150 people per team it is not yet statistically proven."),
    ("2. How does pay differ between departments?", "Each box covers the middle 50% of salaries; the line is the median.", f2,
     f"Department is the main driver of pay: the Engineering median is {gap:,.0f} above Human Resources. Review whether these gaps match market rates."),
    ("3. Explore any metric by department", "Use the dropdown above the chart to switch metric.", f3,
     "Apart from salary, the departments look very similar on rating, engagement, absence and tenure: experience of work does not depend on team."),
    ("4. How are performance ratings spread?", "Share of employees at each rating.", f4,
     f"{share45:.0f}% of employees are rated 4 or 5 and only {100 * (rc[1] + rc[2]) / rc.sum():.0f}% rated 1 or 2. Ratings lean generous, which makes it harder to tell strong performers apart."),
    ("5. Which HR metrics move together?", "Blue = rise together, red = move opposite, white = unrelated.", f5,
     "Almost every cell is near zero: performance is unrelated to pay, bonus, engagement and absence. Only age and tenure go together, which is expected."),
    ("6. How concentrated is absence?", "The further the red line bends above the dashed line, the more absence sits with a few people.", f6,
     f"The top 5% of employees account for {top5:.0f}% of all absence days. Targeted support for a small group matters more than company-wide measures."),
    ("7. Hiring and exit trend", "Employees joining and leaving each year.", f7,
     f"Exits have climbed since about 2015 and peak at {int(ey.max())} in {pk}, against {int(hy.get(pk, 0))} hires. If this continued, headcount growth would stall. Part of this pattern comes from how the simulated records are built, so treat it as an illustration."),
]
body = "".join(f'<section class="card"><h2>{t}</h2><p class="how">{h}</p>{fig_html(f, i)}<p class="take"><b>Takeaway:</b> {k}</p></section>'
               for i, (t, h, f, k) in enumerate(secs, 1))
recs = ["Benchmark pay bands by department against the market.", "If pay should reward performance, link increments and bonuses to ratings.",
        "Hold rating calibration sessions to reduce leniency.", "Monitor Human Resources attrition and add exit interviews before acting.",
        "Review the small group with very high absence, separating planned leave from unplanned absence."]
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HR Analytics Dashboard</title><script>{get_plotlyjs()}</script>
<style>body{{font-family:Arial,sans-serif;background:#f4f6fa;margin:0;color:#222}}header{{background:{NAVY};color:#fff;padding:22px 32px}}
header h1{{margin:0;font-size:26px}}header p{{margin:6px 0 0;opacity:.85;font-size:14px}}main{{max-width:1180px;margin:0 auto;padding:20px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:20px}}
.kpi{{background:#fff;border-radius:10px;padding:14px 16px;border-top:5px solid {BLUE};box-shadow:0 1px 4px #0002}}
.kl{{font-size:13px;color:#555}}.kv{{font-size:27px;font-weight:bold;color:{NAVY}}}.ks{{font-size:12px;color:#666}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(480px,100%),1fr));gap:18px}}
.card{{min-width:0;overflow:hidden;background:#fff;border-radius:10px;padding:16px 18px;box-shadow:0 1px 4px #0002}}.card h2{{font-size:18px;margin:0 0 4px;color:{NAVY}}}
.how{{font-size:13px;color:#555;margin:0 0 6px}}.take{{background:#eef4fb;border-left:4px solid {BLUE};padding:8px 10px;font-size:14px;margin:8px 0 0}}
.recs{{background:#fff;border-radius:10px;padding:16px 22px;margin-top:18px;box-shadow:0 1px 4px #0002}}footer{{text-align:center;font-size:12px;color:#666;padding:18px}}
@media(max-width:560px){{.grid{{grid-template-columns:1fr}}}}</style></head><body>
<header><h1>HR Analytics Dashboard</h1><p>Workforce, pay, performance, absence and attrition | Simulated data, reference date 1 Dec 2026 | Hover over charts for details</p></header>
<main><div class="kpis" role="list">{cards}</div><div class="grid">{body}</div>
<div class="recs"><h2 style="color:{NAVY};margin-top:0">Recommended actions</h2><ol>{"".join(f"<li>{r}</li>" for r in recs)}</ol></div></main>
<footer>Built with Python and Plotly from cleaned_hr_data.csv. Data are simulated, so findings illustrate the method, not a real workforce. Imputed salary and engagement values are excluded.</footer><script>function fit(){{document.querySelectorAll(".js-plotly-plot").forEach(function(g){{Plotly.Plots.resize(g)}})}}window.addEventListener("load",function(){{fit();setTimeout(fit,400)}});window.addEventListener("resize",fit)</script></body></html>"""
open("hr_dashboard.html", "w", encoding="utf-8").write(html)
import json                                       # numbers reused by the Week 3 report so text and charts always agree
json.dump({"n": N, "rate_all": rate_all, "left": int(d.left.sum()), "hr_rate": hr_row.rate, "hr_n": int(hr_row.n), "hr_left": int(hr_row.left),
           "en_rate": en_row.rate, "gap": float(gap), "med_salary": float(d.salary.median()), "mean_salary": float(d.salary.mean()),
           "perf": float(d.performance_rating.mean()), "eng": float(d.engagement_score.mean()), "abs_med": float(d.absence_days.median()),
           "abs_mean": float(d.absence_days.mean()), "share45": share45, "share12": 100 * (rc[1] + rc[2]) / rc.sum(), "top5": float(top5),
           "peak_year": pk, "peak_exits": int(ey.max()), "peak_hires": int(hy.get(pk, 0)), "exits_2015": int(ey.get(2015, 0)),
           "med_eng": float(medians.iloc[-1]), "med_hr": float(medians.loc["Human Resources"])}, open("dashboard_stats.json", "w"))
print("hr_dashboard.html written,", round(len(html) / 1e6, 1), "MB")
