"""Result tables and facts for the paper (Section VII), from existing result files only.

Writes results_v2/paper/tables/*.tex (LaTeX tables) and results_v2/paper/facts.json
(every number quoted in the text, with its source file). No new runs.
Run: CUDA_VISIBLE_DEVICES="".venv/Scripts/python.exe scripts/v2/s9_paper_tables.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results_v2"
FT = R / "ft"
PF = FT / "analysis_perfold_f6_4_2"
OUT = R / "paper"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
Z = 1.959964
MDE_K = Z + 0.841621          # alpha 0.05 two-sided, power 0.80
F = {}                        # facts: key -> (value, source)


def fact(k, v, src):
    F[k] = {"value": float(v) if v is not None else None, "source": src}
    return v


def pc(x, d=2, sign=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return "$" + s.replace("-", "-") + "$"


def nz0(x, d):
    t = f"{x:.{d}f}"
    return t.lstrip("-") if float(t) == 0 else t


def ci(lo, hi, d=2):
    return f"[${nz0(lo, d)}$, ${nz0(hi, d)}$]"


def pval(p):
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$" if p < 0.01 else f"${p:.2f}$"


def rel_ci(row):
    base = row["diff"] / row["rel"]
    return 100 * row["rel"], 100 * row["ci_lo"] / base, 100 * row["ci_hi"] / base


def write(name, tex):
    (OUT / "tables" / f"{name}.tex").write_text(tex, encoding="utf8")
    print("wrote", name)


iso = pd.read_csv(PF / "iso_slo.csv")
cmp_ = pd.read_csv(PF / "comparisons.csv")
est = pd.read_csv(PF / "estimability.csv").set_index("fold")
SC = [("fold_6", "Day 6"), ("fold_4", "Day 4"), ("fold_2", "Day 2"), ("pooled_6_4_2", "Pooled")]


def isov(scope, m, level, metric):
    q = iso[(iso.scope == scope) & (iso.method == m) & (iso.level == level) & (iso.metric == metric)]
    return q.iloc[0] if len(q) else None


def crow(scope, c, metric="endpoint", level="matched"):
    q = cmp_[(cmp_.scope == scope) & (cmp_.comparison == c) & (cmp_.metric == metric) & (cmp_.level == level)]
    return q.iloc[0]


N = {"M0": "Reactive", "M1": "Persistence", "M2": "LightGBM", "M3": "Zero-shot", "M4": "Base", "M5": "Acc-head",
     "M6": "DFL-head", "M7": "DFL+CVaR", "OR": "Oracle"}

# ------------------------------------------------------------------ A: overview at tuned margins
tt = pd.read_csv(PF / "tuned_table.csv")
sf = pd.read_csv(R / "tables" / "final_solar_first.csv").set_index("method")
src_a = "results_v2/ft/analysis_perfold_f6_4_2/iso_slo.csv (scope pooled_6_4_2, level tuned); tuned_table.csv; results_v2/tables/final_solar_first.csv"
rows = []
st_a = pd.read_csv(R / "step3_tail_stats.csv")
st_a = st_a[st_a.quantity == "regret"].set_index("method")
for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "OR"]:
    g = lambda met: isov("pooled_6_4_2", m, "tuned", met)["value"]
    mg = tt[tt.method == m].margin
    marg = "n/a" if m == "OR" else (f"${mg.iloc[0]:+.1f}$" if mg.nunique() == 1 else "per fold")
    ev = 1000 * sf.loc[m, "n_event_steps"] / sf.loc[m, "n_steps"]
    v = dict(slo=100 * g("slo"), e=g("endpoint"), gr=g("grid_kwh_per_1k"), cost=g("cost"), cs=g("c_slo"),
             st=g("replica_starts"), ev=ev)
    for k, x in v.items():
        fact(f"A.{m}.{k}", x, src_a)
    w5 = "n/a" if m == "OR" else f"${100 * st_a.loc[m, 'worst5_share_of_total']:.0f}$"
    rows.append(f"{N[m]} & {marg} & ${v['slo']:.2f}$ & ${v['e']:.3f}$ & ${v['gr']:.3f}$ & ${v['cost']:.0f}$ & ${v['cs']:.1f}$ & ${v['st']:.1f}$ & ${v['ev']:.1f}$ & {w5}\\\\")
write("tab_overview", "\n".join([
    "\\begin{table*}[!t]", "\\centering",
    "\\caption{All methods at their validation-tuned margins, pooled over the three test days. Energy and grid energy are in kWh per 1{,}000 on-time requests. Cost terms are in cost units per window. Solar-first events are per 1{,}000 steps. The last column is the share of total regret against the oracle that falls in the worst 5\\% of steps.}",
    "\\label{tab:overview}", "\\footnotesize", "\\setlength{\\tabcolsep}{5pt}",
    "\\begin{tabular}{@{}lrrrrrrrrr@{}}", "\\hline",
    "& Margin & SLO & & Grid & Total & SLO-viol. & Starts per & Solar-first & Worst-5\\% \\\\",
    "Method & $m$ & compl. (\\%) & Energy & energy & cost & cost & window & events & regret (\\%)\\\\",
    "\\hline", *rows, "\\hline", "\\end{tabular}", "\\par\\smallskip",
    "\\begin{minipage}{\\textwidth}\\footnotesize",
    "Margins are chosen on pilot validation by lowest mean cost; the oracle has no margin. "
    "Compliance differs between methods here, so energy values in this table are not compared at equal SLO. ", "% source: " + src_a + "; results_v2/step3_tail_stats.csv",
    "\\end{minipage}", "\\end{table*}", ""]))
# % comment for source goes into the paper next to the table

# ------------------------------------------------------------------ B: main result at matched SLO
src_b = "results_v2/ft/analysis_perfold_f6_4_2/iso_slo.csv and comparisons.csv (level matched)"
lines = []
lv = ["$\\sigma^\\ast$ (\\%)"]
for sc, _ in SC[:3]:
    f = int(sc.split("_")[1])
    lv.append(f"${100 * est.loc[f, 'matched_level']:.2f}$")
    fact(f"B.sigma.{f}", 100 * est.loc[f, "matched_level"], "estimability.csv")
lv.append("per day")
lines.append(" & ".join(lv) + "\\\\")
iso_m = pd.read_csv(FT / "analysis_perfold_f6_4_2_m5m" / "iso_slo.csv")
cmp_m = pd.read_csv(FT / "analysis_perfold_f6_4_2_m5m" / "comparisons.csv")
for m in ["M4", "M5", "M5m", "M6", "M7"]:
    cells = [f"{N.get(m, 'Matched Acc-head')} energy"]
    for sc, _ in SC:
        if m == "M5m":
            v = iso_m[(iso_m.scope == sc) & (iso_m.method == "M5") & (iso_m.level == "matched") & (iso_m.metric == "endpoint")].iloc[0]["value"]
        else:
            v = isov(sc, m, "matched", "endpoint")["value"]
        fact(f"B.{sc}.{m}", v, src_b)
        cells.append(f"${v:.4f}$")
    lines.append(" & ".join(cells) + "\\\\")
lines.append("\\hline")
for c, lab in [("M6-M5", "DFL-head vs Acc-head (primary)"), ("M6-M5m", "DFL-head vs matched Acc-head"), ("M6-M4", "DFL-head vs Base"),
               ("M5-M4", "Acc-head vs Base"), ("M7-M6", "DFL+CVaR vs DFL-head"), ("M7-M5", "DFL+CVaR vs Acc-head"),
               ("M7-M5m", "DFL+CVaR vs matched Acc-head")]:
    cells, pcells = [lab + ", \\%"], ["\\quad $p$"]
    for sc, _ in SC:
        if c.endswith("M5m"):
            r = cmp_m[(cmp_m.scope == sc) & (cmp_m.comparison == c[:-1]) & (cmp_m.metric == "endpoint") & (cmp_m.level == "matched")].iloc[0]
        else:
            r = crow(sc, c)
        v, lo, hi = rel_ci(r)
        fact(f"B.{sc}.{c}", v, src_b); fact(f"B.{sc}.{c}.lo", lo, src_b); fact(f"B.{sc}.{c}.hi", hi, src_b)
        fact(f"B.{sc}.{c}.p", r["p"], src_b)
        cells.append(f"${(0.0 if abs(v) < 0.005 else v):+.2f}$ {ci(lo, hi)}".replace("+0.00", "0.00"))
        pcells.append(pval(r["p"]))
    lines.append(" & ".join(cells) + "\\\\")
    lines.append(" & ".join(pcells) + "\\\\")
    if c == "M6-M5":
        md = ["\\quad MDE, \\%"]
        for sc, _ in SC:
            r = crow(sc, c)
            v, lo, hi = rel_ci(r)
            mde = MDE_K * (hi - lo) / (2 * Z)
            fact(f"B.{sc}.MDE", mde, src_b + " (MDE = 2.80 x CI half-width / 1.96)")
            md.append(f"${mde:.2f}$")
        lines.append(" & ".join(md) + "\\\\")
write("tab_main", "\n".join([
    "\\begin{table*}[!t]", "\\centering",
    "\\caption{Energy at the matched SLO level $\\sigma^\\ast$ per test day and pooled (primary endpoint, kWh per 1{,}000 on-time requests). Differences are in percent with 95\\% bootstrap intervals and two-sided $p$ values. MDE is an approximate minimum detectable effect of the primary comparison, derived from the interval width ($\\alpha=0.05$, 80\\% power).}",
    "\\label{tab:main}", "\\footnotesize", "\\setlength{\\tabcolsep}{5pt}",
    "\\begin{tabular}{@{}lllll@{}}", "\\hline", "& Day 6 (pilot) & Day 4 & Day 2 & Pooled\\\\", "\\hline",
    *lines, "\\hline", "\\end{tabular}", "\\par\\smallskip",
    "\\begin{minipage}{\\textwidth}\\footnotesize",
    "Per-day intervals resample the 13 windows of the day (block bootstrap, $B=10{,}000$); pooled intervals resample days and then windows. "
    "The MDE is $(z_{0.975}+z_{0.8})$ times the standard error implied by the interval, $(\\mathrm{hi}-\\mathrm{lo})/(2z_{0.975})$. "
    "All $p$ values are two-sided bootstrap values, $2\\min(\\Pr[\\hat\\Delta^\\ast\\ge0],\\Pr[\\hat\\Delta^\\ast\\le0])$, and are not adjusted; the Holm correction applies to the secondary metrics of Table~\\ref{tab:secondary}. "
    "The intervals do not include the error of the interpolation in~\\eqref{eq:iso}. "
    "Acc-head is the head fixed in advance; the matched Acc-head is the fairness check of Section~\\ref{sec:matched}. ", "% source: " + src_b + "; analysis_perfold_f6_4_2_m5m (matched Acc-head)",
    "\\end{minipage}", "\\end{table*}", ""]))

# ------------------------------------------------------------------ C: secondary metrics
ca = pd.read_csv(FT / "analysis_f6_4_2" / "comparisons.csv")
ca = ca[(ca.scope == "pooled_6_4_2") & (ca.level == "matched")]
src_c = "results_v2/ft/analysis_f6_4_2/comparisons.csv (scope pooled_6_4_2, level matched; Holm family S)"
mets = [("endpoint", "Energy (primary)"), ("grid_kwh_per_1k", "Grid energy"),
        ("c_energy", "Energy term"), ("c_grid", "Grid term"), ("c_slo", "SLO-violation term"),
        ("c_start", "Start-up term"), ("cost", "Total cost"), ("replica_starts", "Replica starts"),
        ("gpu_hours", "GPU-hours"), ("solar_used_kwh", "Solar used"), ("solar_wasted_kwh", "PV curtailed")]
cam = pd.read_csv(FT / "analysis_f6_4_2_m5m" / "comparisons.csv")
cam = cam[(cam.scope == "pooled_6_4_2") & (cam.level == "matched")]
lines = []
for met, lab in mets:
    cells = [lab]
    for c in ["M6-M5", "M6-M5m", "M7-M5"]:
        src_df = cam if c == "M6-M5m" else ca
        r = src_df[(src_df.comparison == c.replace("M5m", "M5")) & (src_df.metric == met)].iloc[0]
        v, lo, hi = rel_ci(r)
        p = r["p"] if met == "endpoint" else r["p_holm"]
        for k, x in [("", v), (".lo", lo), (".hi", hi), (".p", p)]:
            fact(f"C.{c}.{met}{k}", x, src_c)
        cells += [(f"${v:+.1f}$" if float(f"{v:.1f}") != 0 else "$0.0$") + f" {ci(lo, hi, 1)}", pval(p)]
    lines.append(" & ".join(cells) + "\\\\")
write("tab_secondary", "\n".join([
    "\\begin{table*}[!t]", "\\centering",
    "\\caption{Secondary metrics at the matched SLO level, pooled over the three test days: percentage difference with 95\\% interval and Holm-adjusted $p$ value.}",
    "\\label{tab:secondary}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
    "\\begin{tabular}{@{}lrrrrrr@{}}", "\\hline",
    "& \\multicolumn{2}{c}{DFL-head vs Acc-head} & \\multicolumn{2}{c}{DFL-head vs matched Acc-head} & \\multicolumn{2}{c}{DFL+CVaR vs Acc-head}\\\\",
    "Metric & Difference & $p$ & Difference & $p$ & Difference & $p$\\\\", "\\hline", *lines, "\\hline", "\\end{tabular}", "\\par\\smallskip",
    "\\begin{minipage}{\\textwidth}\\footnotesize",
    "Energy and grid energy are per 1{,}000 on-time requests; the energy row is the primary endpoint and carries its unadjusted $p$. In each column, all other rows form one Holm family. "
    "Cost terms are defined in~\\eqref{eq:cost}; the start-up term is proportional to the replica starts. "
    "Acc-head is the head fixed in advance; the matched Acc-head is the fairness check of Section~\\ref{sec:matched}. ", "% source: " + src_c + "; analysis_f6_4_2_m5m/comparisons.csv",
    "\\end{minipage}", "\\end{table*}", ""]))

# ------------------------------------------------------------------ G: ablation
src_g = ("results_v2/ft/analysis_perfold_f6_4_2/iso_slo.csv; ablation_startup_dense/matched.csv; "
         "analysis_f6_4_2/comparisons.csv; savings_breakdown.csv")
P = "pooled_6_4_2"


def ratio(a, b):
    return 100 * (a / b - 1)


abl = []
# (1) no forecast: M0 vs M4 at tuned margins
g0 = {k: isov(P, "M0", "tuned", k)["value"] for k in ["endpoint", "grid_kwh_per_1k", "slo", "cost", "replica_starts"]}
g4 = {k: isov(P, "M4", "tuned", k)["value"] for k in ["endpoint", "grid_kwh_per_1k", "slo", "cost", "replica_starts"]}
r1 = [ratio(g0["endpoint"], g4["endpoint"]), ratio(g0["grid_kwh_per_1k"], g4["grid_kwh_per_1k"]),
      100 * (g0["slo"] - g4["slo"]), ratio(g0["cost"], g4["cost"]), ratio(g0["replica_starts"], g4["replica_starts"])]
for k, x in zip(["e", "g", "slo_pp", "cost", "st"], r1):
    fact(f"G.noforecast.{k}", x, src_g)
abl.append(("(1) No forecast: Reactive instead of Base", "Base, tuned", [pc(r1[0], 1), pc(r1[1], 1), pc(r1[2], 2), pc(r1[3], 1), pc(r1[4], 1)]))
# (2) start-up awareness off
am = pd.read_csv(FT / "ablation_startup_dense" / "matched.csv")      # dense grid, all at the matched level
for m, lab in [("M4", "(2a) Start-up awareness off, Base"), ("M6", "(2b) Start-up awareness off, DFL-head")]:
    c = f"{m}u-{m}"
    r_ = {k: am[(am.scope == P) & (am.comparison == c) & (am.metric == k)].iloc[0] for k in ("endpoint", "grid_kwh_per_1k", "cost", "starts")}
    e, s = r_["endpoint"], r_["starts"]
    cells = [f"${100 * e.rel:+.1f}$ {ci(100 * e.rel_ci_lo, 100 * e.rel_ci_hi, 1)}",
             f"${100 * r_['grid_kwh_per_1k'].rel:+.1f}$",
             "matched",
             f"${100 * r_['cost'].rel:+.1f}$ {ci(100 * r_['cost'].rel_ci_lo, 100 * r_['cost'].rel_ci_hi, 1)}",
             f"${100 * s.rel:+.0f}$ {ci(100 * s.rel_ci_lo, 100 * s.rel_ci_hi, 0)}"]
    for k, x in [("e", 100 * e.rel), ("e.lo", 100 * e.rel_ci_lo), ("e.hi", 100 * e.rel_ci_hi), ("st", 100 * s.rel),
                 ("st.lo", 100 * s.rel_ci_lo), ("st.hi", 100 * s.rel_ci_hi), ("g", 100 * r_['grid_kwh_per_1k'].rel),
                 ("cost", 100 * r_['cost'].rel)]:
        fact(f"G.unaware.{m}.{k}", x, src_g)
    abl.append((lab, f"{N[m]}, aware", cells))
# (2c), (2d): within-step activation (post hoc, seed 0), scripts/v2/s25_activation.py
actj = json.loads((OUT / "checks" / "activation.json").read_text())["compare"]["pooled"]
for m, lab in [("M4", "(2c) As 2a, within-step activation"), ("M6", "(2d) As 2b, within-step activation")]:
    q = {k: actj[f"act_{m}u-{m}_{k}"] for k in ("energy", "grid", "cost", "starts")}
    for k, x in q.items():
        fact(f"G.act.{m}.{k}", x["rel"], "results_v2/paper/checks/activation.json")
    abl.append((lab, f"{N[m]}, aware", [f"${q['energy']['rel']:+.1f}$ {ci(*q['energy']['ci'], 1)}", f"${q['grid']['rel']:+.1f}$", "matched",
                                         f"${q['cost']['rel']:+.1f}$ {ci(*q['cost']['ci'], 1)}", f"${q['starts']['rel']:+.0f}$ {ci(*q['starts']['ci'], 0)}"]))
# (3),(4) relative to M6 at matched level
for c, lab, inv in [("M6-M5", "(3) Acc-head instead of DFL-head", True),
                    ("M7-M6", "(4) CVaR, reserve and own trial: DFL+CVaR", False)]:
    cells = []
    for met in ["endpoint", "grid_kwh_per_1k", None, "cost", "replica_starts"]:
        if met is None:
            cells.append("matched")
            continue
        r = ca[(ca.comparison == c) & (ca.metric == met)].iloc[0]
        base = r["diff"] / r["rel"]                      # value of the second method
        ref = base + r["diff"] if inv else base          # M6 value is the reference
        sgn = -1 if inv else 1
        v, lo, hi = sorted([100 * sgn * r["diff"] / ref, 100 * sgn * r["ci_lo"] / ref, 100 * sgn * r["ci_hi"] / ref])[1], None, None
        lo, hi = sorted([100 * sgn * r["ci_lo"] / ref, 100 * sgn * r["ci_hi"] / ref])
        v = 100 * sgn * r["diff"] / ref
        fact(f"G.{c}.{met}", v, src_g)
        cells.append(f"${v:+.1f}$ {ci(lo, hi, 1)}" if met in ("endpoint", "cost") else f"${v:+.1f}$")
    abl.append((lab, "DFL-head, matched", cells))
# (5) oracle vs M4
sb = pd.read_csv(PF / "savings_breakdown.csv")
gap = sb[(sb.scope == P) & (sb.step == "total gap M4->OR")].iloc[0]
m4m = {k: isov(P, "M4", "matched", k)["value"] for k in ["endpoint", "grid_kwh_per_1k", "cost", "replica_starts"]}
orv = {k: isov(P, "OR", "tuned", k)["value"] for k in ["endpoint", "grid_kwh_per_1k", "cost", "replica_starts", "slo"]}
e5 = ratio(orv["endpoint"], m4m["endpoint"])
lo5, hi5 = -100 * gap.ci_hi / m4m["endpoint"], -100 * gap.ci_lo / m4m["endpoint"]
r5 = [f"${e5:+.1f}$ {ci(lo5, hi5, 1)}", f"${ratio(orv['grid_kwh_per_1k'], m4m['grid_kwh_per_1k']):+.1f}$",
      f"{100 * orv['slo']:.2f}\\%", f"${ratio(orv['cost'], m4m['cost']):+.1f}$",
      f"${ratio(orv['replica_starts'], m4m['replica_starts']):+.1f}$"]
fact("G.oracle.e", e5, src_g); fact("G.oracle.e.lo", lo5, src_g); fact("G.oracle.e.hi", hi5, src_g)
fact("G.oracle.cost", ratio(orv['cost'], m4m['cost']), src_g)
abl.append(("(5) Perfect forecasts: Oracle", "Base, matched", r5))
lines = [f"{a} & {b} & " + " & ".join(c) + "\\\\" for a, b, c in abl]
write("tab_ablation", "\n".join([
    "\\begin{table*}[!t]", "\\centering",
    "\\caption{Ablation study. Each row changes one component, or in rows 1, 4 and 5 one group of components, and keeps everything else equal. Entries are percentage changes of the changed system against the stated reference (SLO compliance in percentage points), pooled over the three test days, with 95\\% intervals where available.}",
    "\\label{tab:ablation}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
    "\\begin{tabular}{@{}llrrrrr@{}}", "\\hline",
    "Change & Reference & Energy per 1{,}000 & Grid energy per 1{,}000 & SLO compl. (pp) & Total cost & Starts\\\\", "\\hline",
    *lines,
    "% Future rows (not run): solar-unaware routing; perfect demand forecast only; perfect PV forecast only.",
    "\\hline", "\\end{tabular}", "\\par\\smallskip",
    "\\begin{minipage}{\\textwidth}\\footnotesize",
    "Row 1 compares both methods at their tuned margins and is descriptive; its reference is Base, so Reactive uses 9.3\\% more energy than Base, which is the same gap as Base using 8.5\\% less than Reactive ($1/(1-0.085)\\approx1.093$). "
    "Rows 2a and 2b are at the matched level, on the six margins $\\{-0.1,-0.05,-0.025,0,0.05,0.1\\}$ for both the aware and the unaware planner. "
    "Rows 2c and 2d are post hoc (seed 0, five margins): a new replica loads in 1.5~min and serves within the same step. "
    "Rows 3 and 4 are at the matched level, where compliance is equal by construction. Row 5 compares the oracle, which has no safety margin, "
    "at the SLO compliance shown, against Base at the matched level. ", "% source: " + src_g + "; results_v2/paper/checks/activation.json",
    "\\end{minipage}", "\\end{table*}", ""]))

# ------------------------------------------------------------------ H: sensitivity
src_h = ("results_v2/ft/warmup/matched.csv; pv_ratio/matched.csv; weather/comparisons.csv; tierA/noise.csv; "
         "analysis_perfold_f6_4_2/sensitivity_grid6.csv and sensitivity_lowest_common.csv")
wm = pd.read_csv(FT / "warmup" / "matched.csv")
pv = pd.read_csv(FT / "pv_ratio" / "matched.csv")
we = pd.read_csv(FT / "weather" / "comparisons.csv")
nz = pd.read_csv(FT / "tierA" / "noise.csv")
g6 = pd.read_csv(PF / "sensitivity_grid6.csv")
lc = pd.read_csv(PF / "sensitivity_lowest_common.csv")
H = []
for m in ["M4", "M6"]:
    e = wm[(wm.comparison == f"{m}w-{m}") & (wm.metric == "endpoint")].iloc[0]
    s = wm[(wm.comparison == f"{m}w-{m}") & (wm.metric == "starts")].iloc[0]
    fact(f"H.warm.{m}.e", 100 * e.rel, src_h); fact(f"H.warm.{m}.st", 100 * s.rel, src_h)
    H.append(("1.5-min warm-up (pilot)", f"within {N[m]}", f"${100 * e.rel:+.2f}$ {ci(100 * e.rel_ci_lo, 100 * e.rel_ci_hi)}; starts ${100 * s.rel:+.0f}$\\%", "fixed in advance"))
for ratio_, lab in [(4, "PV ratio 4"), (2, "PV ratio 2 (same seed)")]:
    r = pv[(pv.pv_ratio == ratio_) & (pv.comparison == "M6-M5")].iloc[0]
    fact(f"H.pv{ratio_}.M6-M5", 100 * r.rel, src_h)
    fact(f"H.pv{ratio_}.M6-M5.lo", 100 * r.rel_ci_lo, src_h); fact(f"H.pv{ratio_}.M6-M5.hi", 100 * r.rel_ci_hi, src_h)
    H.append((f"Doubled solar: {lab}, day 4, seed 0", "DFL-head vs Acc-head", f"${100 * r.rel:+.2f}$ {ci(100 * r.rel_ci_lo, 100 * r.rel_ci_hi)}", "fixed in advance" if ratio_ == 4 else "reference"))
w = we[(we.scope == P) & (we.comparison == "M6-M5") & (we.view == "matched SLO") & (we.metric == "endpoint")]
for cls, lab in [("high k", "high"), ("mid k", "mid"), ("low k", "low")]:
    r = w[w.weather == cls].iloc[0]
    fact(f"H.weather.{lab}", 100 * r.rel, src_h)
    H.append((f"Weather tertile: {lab} clear-sky index ({int(r.n_dates)} dates)", "DFL-head vs Acc-head", f"${100 * r.rel:+.2f}$ {ci(100 * r.rel_ci_lo, 100 * r.rel_ci_hi)}", "fixed in advance"))
nm = nz[nz.source.str.contains("matched")].iloc[0]
fact("H.noise.matched", 100 * nm.endpoint_rel_diff, src_h)
H.append(("Planner noise: two seeds, same forecasts (pilot)", "Acc-head seed 1 vs Base seed 0", f"${100 * nm.endpoint_rel_diff:.2f}$ (absolute)", "post hoc"))
for sc, lab in [("pooled_6_4_2", "pooled"), ("fold_6", "day 6")]:
    r = g6[(g6.scope == sc) & (g6.comparison == "M6-M5") & (g6.metric == "endpoint")].iloc[0]
    v, lo, hi = rel_ci(r)
    fact(f"H.grid6.{sc}", v, src_h)
    H.append((f"Coarser margin grid, without $-0.05$ ({lab})", "DFL-head vs Acc-head", f"${v:+.2f}$ {ci(lo, hi)}", "post hoc"))
r = lc[(lc.scope == P) & (lc.comparison == "M6-M5") & (lc.metric == "endpoint")].iloc[0]
v, lo, hi = rel_ci(r)
fact("H.lowest.pooled", v, src_h)
H.append(("Lowest common SLO compliance (pooled)", "DFL-head vs Acc-head", f"${v:+.2f}$ {ci(lo, hi)}", "post hoc"))
# reviewer item 1 (post hoc): pooled over days 4 and 2 only, without the pilot day 6
src_np = "results_v2/ft/analysis_perfold_f4_2{,_m5m}/comparisons.csv (scope pooled_4_2; s2ft_analyze_perfold.py 4,2)"
for sfx, key, lab in [("", "orig", "Acc-head"), ("_m5m", "m5m", "matched Acc-head")]:
    cp = pd.read_csv(FT / f"analysis_perfold_f4_2{sfx}" / "comparisons.csv")
    cp = cp[(cp.scope == "pooled_4_2") & (cp.comparison == "M6-M5")]
    r = cp[(cp.metric == "endpoint") & (cp.level == "matched")].iloc[0]
    v, lo, hi = rel_ci(r)
    fact(f"H.nopilot.{key}", v, src_np); fact(f"H.nopilot.{key}.lo", lo, src_np); fact(f"H.nopilot.{key}.hi", hi, src_np)
    fact(f"H.nopilot.{key}.p", r.p, src_np)
    for met in ("c_slo", "cost"):
        q = cp[cp.metric == met].iloc[0]
        fact(f"H.nopilot.{key}.{met}", 100 * q.rel, src_np); fact(f"H.nopilot.{key}.{met}.p_holm", q.p_holm, src_np)
    H.append(("Without the pilot: days 4 and 2 pooled", f"DFL-head vs {lab}", f"${v:+.2f}$ {ci(lo, hi)}", "post hoc"))
# post hoc analysis checks (review round 2): denser grid, resampling, work-based measure
CK = OUT / "checks"
dg = json.loads((CK / "dense_grid.json").read_text())["dense"]
for c, lab in [("M6-M5", "Acc-head"), ("M6-M5m", "matched Acc-head")]:
    q = dg[c]["pooled"]
    H.append(("Nine-margin grid (pooled)", f"DFL-head vs {lab}", f"${q['rel']:+.2f}$ {ci(q['ci_lo'], q['ci_hi'])}", "post hoc"))
rs = json.loads((CK / "resampling.json").read_text())["schemes"]
rsm = json.loads((CK / "resampling_m5m.json").read_text())["schemes"]
q = rs["B_crossed"]["M6-M5"]
H.append(("Same PV dates drawn for all days (pooled)", "DFL-head vs Acc-head", f"${q['rel']:+.2f}$ {ci(q['ci_lo'], q['ci_hi'])}", "post hoc"))
for qq, lab in [(rs["C_days_fixed"]["M6-M5"], "Acc-head"), (rsm["C_days_fixed"]["M6-M5"], "matched Acc-head")]:
    H.append(("Workload days held fixed (pooled)", f"DFL-head vs {lab}", f"${qq['rel']:+.2f}$ {ci(qq['ci_lo'], qq['ci_hi'])}", "post hoc"))
wmj = json.loads((CK / "work_measure.json").read_text())["compare"]
for c, lab in [("M6-M5", "Acc-head"), ("M6-M5m", "matched Acc-head")]:
    q = wmj[c]["pooled"]
    H.append(("Energy per work served on time (pooled)", f"DFL-head vs {lab}", f"${q['rel']:+.2f}$ {ci(*q['ci'])}", "post hoc"))
# post hoc model checks on day 2, seed 0 (scripts/v2/s21_extra.py)
ex = json.loads((CK / "extra_runs.json").read_text())
fmt = lambda q: f"${(0.0 if abs(q['rel']) < 0.005 else q['rel']):+.2f}$ {ci(*q['ci'])}".replace("+0.00", "0.00")
H.append(("Original setting, day 2, seed 0", "DFL-head vs matched Acc-head", fmt(ex["sizing"]["original"]["M6-M5m"]), "reference"))
for tag, lab in [("sizing", "Sizing without day 2"), ("sens_cu2", "SLO penalty $\\times 2$"), ("sens_idle05", "Idle power $\\times 0.5$"),
                 ("sens_head12", "Capacity headroom 1.2"), ("sens_speed08", "Replica throughput $\\times 0.8$"),
                 ("sens_scen32", "32 scenarios"), ("sens_rho08", "Scenarios varying over the horizon ($\\rho=0.8$)")]:
    H.append((f"{lab}, day 2, seed 0", "DFL-head vs matched Acc-head", fmt(ex[tag]["variant"]["M6-M5m"]), "post hoc"))
H.append(("Original setting, day 2, seed 0", "DFL+CVaR vs DFL-head", fmt(ex["sens_scen32"]["original"]["M7-M6"]), "reference"))
for tag, lab in [("sens_scen32", "32 scenarios"), ("sens_rho08", "Scenarios varying over the horizon ($\\rho=0.8$)")]:
    H.append((f"{lab}, day 2, seed 0", "DFL+CVaR vs DFL-head", fmt(ex[tag]["variant"]["M7-M6"]), "post hoc"))
nwj = json.loads((CK / "noweather.json").read_text())["matched"]["nw_M6-M5m"]["pooled"]
H.append(("No weather inputs (pooled)", "DFL-head vs matched Acc-head", f"${nwj['dE']:+.2f}$ {ci(*nwj['dE_ci'])}", "post hoc"))
src_np += "; results_v2/paper/checks/{dense_grid,resampling,resampling_m5m,work_measure,extra_runs,noweather}.json"
# reviewer item 2 (post hoc): sizing without test day 2 (scripts/v2/s11_sizing_check.py)
szc = json.loads((OUT / "checks" / "sizing_check.json").read_text())
src_sz = "results_v2/paper/checks/sizing_check.json (scripts/v2/s11_sizing_check.py)"
fact("S.size.w_req", szc["change_pct"]["w_req"], src_sz)
fact("S.size.w_pre", szc["change_pct"]["w_pre"], src_sz)
fact("S.size.pv", szc["change_pct"]["pv_kwp_total"], src_sz)
fact("S.size.nmax_equal", float(szc["change_pct"]["nmax_equal"]), src_sz)
lines =[f"{a} & {b} & {c} & {d}\\\\" for a, b, c, d in H]
write("tab_sensitivity", "\n".join([
    "\\begin{table*}[!t]", "\\centering",
    "\\caption{Sensitivity checks. Effects are percentage differences in energy per 1{,}000 on-time requests at the matched SLO level unless stated, with 95\\% intervals. None of these checks enters the primary comparison.}",
    "\\label{tab:sensitivity}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
    "\\begin{tabular}{@{}lllp{2.0cm}@{}}", "\\hline", "Check & Comparison & Effect (\\%) & Status\\\\", "\\hline",
    *lines, "\\hline", "\\end{tabular}", "\\par\\smallskip",
    "\\begin{minipage}{\\textwidth}\\footnotesize",
    "Warm-up: $\\omega=0.1$ (1.5~min) with the delay unchanged. Doubled solar: PV ratio 4, heads not retrained, matched level set anew on validation. "
    "Weather: dates classed by a daily clear-sky index; tertiles were used because a fixed-threshold class had fewer than 3 dates. "
    "Coarser grid: the 6-margin grid without $-0.05$. Lowest common level: the lowest SLO compliance that both methods reach on every day. "
    "Without the pilot: the primary comparison pooled over test days 4 and 2, with the pilot day 6 left out. "
    "Nine-margin grid: the seven margins plus $-0.025$ and $+0.05$. Same PV dates: one PV-date resample shared by the three days. Days held fixed: windows resampled within each day, days not resampled. "
    "Day-2 checks: seed 0 for both methods, at $\\sigma^\\ast$ of day 2. The exception is idle power $\\times 0.5$, where DFL-head does not reach $\\sigma^\\ast$ and both methods are compared at the compliance of Base at margin 0. "
    "Idle power $\\times 0.5$ keeps the full-load power unchanged. Throughput $\\times 0.8$ keeps the power per replica and rebuilds the fleet and PV sizing. "
    "Varying scenarios: the quantile level of each scenario follows an AR(1) process over the lead times. No weather inputs: the PV forecaster refit on past PV only, with the trained heads applied unchanged. ", "% source: " + src_h + "; " + src_np,
    "\\end{minipage}", "\\end{table*}", ""]))

# ------------------------------------------------------------------ I: accuracy vs decision
ad = pd.read_csv(R / "tables" / "final_accuracy_vs_decision.csv")
mm = ad.groupby("method")[["demand_pinball", "pv_pinball", "demand_calib_err", "pv_calib_err", "cost", "kwh_per_1k"]].mean()
src_i = "results_v2/tables/final_accuracy_vs_decision.csv (mean over the three test days; validation-tuned margins)"
rho = {k: spearmanr(mm[k], mm.cost)[0] for k in ["demand_pinball", "pv_pinball"]}
rho_e = spearmanr(mm.demand_pinball, mm.kwh_per_1k)[0]
fact("I.rho.demand_cost", rho["demand_pinball"], src_i); fact("I.rho.pv_cost", rho["pv_pinball"], src_i)
fact("I.rho.demand_energy", rho_e, src_i)
lines = []
for m, r in mm.iterrows():
    lines.append(f"{N[m]} & ${r.demand_pinball:.3f}$ & ${r.demand_calib_err:.3f}$ & ${1000 * r.pv_pinball:.1f}$ & ${r.cost:.0f}$ & ${r.kwh_per_1k:.4f}$\\\\")
    fact(f"I.{m}.demand_pinball", r.demand_pinball, src_i)
lines.append(f"\\hline\nSpearman $\\rho$ with cost & ${rho['demand_pinball']:.2f}$ & & ${rho['pv_pinball']:.2f}$ & & \\\\")
write("tab_accuracy", "\n".join([
    "\\begin{table}[!tbp]", "\\centering",
    "\\caption{Forecast accuracy and decision quality per forecaster, averaged over the three test days at validation-tuned margins.}",
    "\\label{tab:accuracy}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
    "\\fitcol{\\begin{tabular}{@{}lrrrrr@{}}", "\\hline",
    "& \\multicolumn{2}{c}{Demand} & PV pinball & & \\\\",
    "Method & pinball & calib. & ($10^{-3}$) & Cost & Energy\\\\", "\\hline", *lines,
    "\\hline", "\\end{tabular}}", "\\par\\smallskip",
    "\\begin{minipage}{\\columnwidth}\\footnotesize",
    "Demand pinball loss is in the demand units of Section~\\ref{sec:model}; PV pinball loss is in kWh per kWp over daylight steps. Calibration error is the mean absolute gap between nominal and observed quantile coverage. "
    "Cost is per window and energy is in kWh per 1{,}000 on-time requests. The rank correlations use seven methods and are descriptive. Scores are those of the raw head quantiles, before the margin or the adaptive reserve; DFL+CVaR uses a different DFL trial than DFL-head (Section~\\ref{sec:approach}), so their scores differ. ", "% source: " + src_i,
    "\\end{minipage}", "\\end{table}", ""]))

# ------------------------------------------------------------------ J: computational cost
src_j = "results_v2/ft/f{6,4,2}/closed_loop_test.csv (plan_time_s); oracle_test.csv; results_v2/logs/ft/*m5*.log, *m6*.log"
pt = []
for f in (6, 4, 2):
    c = pd.read_csv(FT / f"f{f}" / "closed_loop_test.csv")
    c["fold"] = f
    pt.append(c)
pt = pd.concat(pt)
pt["per_step"] = pt.plan_time_s / 95.0
J = []
for grp, ms in [("Reactive and forecast baselines", ["M0", "M1", "M2", "M3"]), ("Planner with Base, Acc-head, DFL-head", ["M4", "M5", "M6"]),
                ("CVaR planner (DFL+CVaR)", ["M7"])]:
    x = pt[pt.method.isin(ms)].per_step
    fact(f"J.plan.{ms[0]}.median", x.median(), src_j); fact(f"J.plan.{ms[0]}.p95", x.quantile(0.95), src_j)
    J.append((grp, f"${x.median():.2f}$~s", f"${x.quantile(0.95):.2f}$~s", "per window and step, amortized over a GPU batch"))
og = pd.concat([pd.read_csv(FT / f"f{f}" / "oracle_test.csv") for f in (6, 4, 2)])
fact("J.oracle.gap_median", 100 * og.milp_gap_median.median(), src_j)
J.append(("Oracle MILP, 1 thread", "60~s limit", f"gap {100 * og.milp_gap_median.median():.2f}\\%", "per step; median MILP gap shown"))
import re
def last_s(p):
    t = re.findall(r"^\[\s*(\d+)s\]", p.read_text(encoding="utf8", errors="ignore"), flags=re.M)
    return int(t[-1]) if t else 0
L = R / "logs" / "ft"
m5 = [last_s(p) for p in list(L.glob("f*_m5_s*.log")) + [L / "m5_trials6.log"]]
m6 = [last_s(p) for p in list(L.glob("f*_m6_t*_s*.log")) + list(L.glob("m6_t*_6.log"))]
m6 = [x for x in m6 if x > 0]
fact("J.m5.max_s", max(m5), src_j); fact("J.m6.min_h", min(m6) / 3600, src_j); fact("J.m6.max_h", max(m6) / 3600, src_j)
J.append(("Acc-head training, one run", f"${min(m5)}$ to ${max(m5)}$~s", "400 steps", "CPU"))
J.append(("DFL-head training, one run", f"${min(m6) / 3600:.1f}$ to ${max(m6) / 3600:.1f}$~h", "50 steps", "CPU, LP relaxation per instance"))
lines = [f"{a} & {b} & {c} & {d}\\\\" for a, b, c, d in J]
write("tab_compute", "\n".join([
    "\\begin{table}[!tbp]", "\\centering",
    "\\caption{Computational cost on one workstation (NVIDIA RTX~3080 GPU, 24-thread CPU).}",
    "\\label{tab:compute}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.5pt}",
    "\\fitcol{\\begin{tabular}{@{}p{2.6cm}llp{2.4cm}@{}}", "\\hline", "Task & Median & p95 or size & Note\\\\", "\\hline",
    *lines, "\\hline", "\\end{tabular}}", "\\par\\smallskip",
    "\\begin{minipage}{\\columnwidth}\\footnotesize",
    "Planner times are the wall time of the planning call, divided by the windows of a GPU batch and by its 95 calls per window; for Reactive and the baselines this is mostly fixed overhead of the batch. Head run times are wall times of one trial and seed; "
    "runs on folds 4 and 2 shared the CPU with other jobs, which explains the range. ", "% source: " + src_j,
    "\\end{minipage}", "\\end{table}", ""]))

mc = json.load(open(OUT / "m4_vs_m0_ci.json"))
for k in ("energy", "grid"):
    for q in ("point", "lo", "hi"):
        fact(f"T.M4vsM0ci.{k}.{q}", mc[k]["pooled"][q], "results_v2/paper/m4_vs_m0_ci.json (scripts/v2/s11_m4_vs_m0_ci.py)")
nv = nz[nz.source.str.contains("validation")].iloc[0]
fact("H.noise.validation", 100 * nv.endpoint_rel_diff, src_h)
# ------------------------------------------------------------------ extra facts used in the text
sv = lambda m, k: isov(P, m, "tuned", k)["value"]
fact("T.M4vsM0.energy", ratio(sv("M4", "endpoint"), sv("M0", "endpoint")), src_a)
fact("T.M4vsM0.grid", ratio(sv("M4", "grid_kwh_per_1k"), sv("M0", "grid_kwh_per_1k")), src_a)
fact("T.M4vsM0.cost", ratio(sv("M4", "cost"), sv("M0", "cost")), src_a)
fact("T.M4vsM0.gpuh", ratio(sv("M4", "gpu_hours"), sv("M0", "gpu_hours")), src_a)
for f in (6, 4, 2):
    sc = f"fold_{f}"
    fact(f"T.M4vsM0.{f}", ratio(isov(sc, "M4", "tuned", "endpoint")["value"], isov(sc, "M0", "tuned", "endpoint")["value"]), src_a)
    fact(f"T.ORvsM4.{f}", ratio(isov(sc, "OR", "tuned", "endpoint")["value"], isov(sc, "M4", "matched", "endpoint")["value"]), src_a)
st = pd.read_csv(R / "step3_tail_stats.csv")
st = st[st.quantity == "regret"].set_index("method")
for m in st.index:
    fact(f"T.worst5.{m}", 100 * st.loc[m, "worst5_share_of_total"], "results_v2/step3_tail_stats.csv")
    fact(f"T.cvar95.{m}", st.loc[m, "cvar95"], "results_v2/step3_tail_stats.csv")
sl = pd.read_csv(FT / "analysis_f6_4_2" / "slo_vs_target.csv")
sl = sl[sl.scope == P]
for m in ["M4", "M5", "M6", "M7"]:
    for g in [-0.1, -0.05, 0.0]:
        fact(f"T.slo.{m}.{g}", 100 * sl[(sl.method == m) & (sl.margin == g)].slo.iloc[0], "results_v2/ft/analysis_f6_4_2/slo_vs_target.csv")
# ------------------------------------------------------------------ K: matched Acc-head, side by side
PFm, CAm = FT / "analysis_perfold_f6_4_2_m5m", FT / "analysis_f6_4_2_m5m"
if all((p / f).exists() for p, f in [(PFm, "iso_slo.csv"), (PFm, "comparisons.csv"), (CAm, "comparisons.csv"),
                                      (CAm, "slo_vs_target.csv")]) and (R / "step3_m5m_tail_stats.csv").exists():
    src_k = ("original: analysis_perfold_f6_4_2, analysis_f6_4_2, step3_tail_stats.csv; matched: "
             "analysis_perfold_f6_4_2_m5m, analysis_f6_4_2_m5m, step3_m5m_tail_stats.csv ")
    V = {"orig": (iso, cmp_, ca, sl, st),
         "m5m": (pd.read_csv(PFm / "iso_slo.csv"), pd.read_csv(PFm / "comparisons.csv"),
                 (lambda x: x[(x.scope == P) & (x.level == "matched")])(pd.read_csv(CAm / "comparisons.csv")),
                 (lambda x: x[x.scope == P])(pd.read_csv(CAm / "slo_vs_target.csv")),
                 (lambda x: x[x.quantity == "regret"].set_index("method"))(pd.read_csv(R / "step3_m5m_tail_stats.csv")))}
    pfmt = lambda p: "$p<0.001$" if p < 0.001 else f"$p={pval(p).strip('$')}$"
    rows = {}
    for v, (iso_, cmp__, ca_, sl_, st_) in V.items():
        q = iso_[(iso_.scope == P) & (iso_.method == "M5") & (iso_.level == "matched") & (iso_.metric == "endpoint")].iloc[0]
        rows.setdefault("e5", []).append(f"${fact(f'K.{v}.M5.energy', q['value'], src_k):.4f}$")
        r = cmp__[(cmp__.scope == P) & (cmp__.comparison == "M6-M5") & (cmp__.metric == "endpoint") & (cmp__.level == "matched")].iloc[0]
        e, lo, hi = rel_ci(r)
        for k, x in [("", e), (".lo", lo), (".hi", hi), (".p", r["p"]), (".mde", MDE_K * (hi - lo) / (2 * Z))]:
            fact(f"K.{v}.M6-M5.endpoint{k}", x, src_k)
        rows.setdefault("e", []).append(f"${e:+.2f}$ {ci(lo, hi)}, {pfmt(r['p'])}")
        for met in ("c_slo", "cost"):
            r = ca_[(ca_.comparison == "M6-M5") & (ca_.metric == met)].iloc[0]
            e, lo, hi = rel_ci(r)
            for k, x in [("", e), (".lo", lo), (".hi", hi), (".p", r["p_holm"])]:
                fact(f"K.{v}.M6-M5.{met}{k}", x, src_k)
            rows.setdefault(met, []).append(f"${e:+.1f}$ {ci(lo, hi, 1)}, {pfmt(r['p_holm'])}")
        r = ca_[(ca_.comparison == "M7-M5") & (ca_.metric == "endpoint")].iloc[0]
        e, lo, hi = rel_ci(r)
        for k, x in [("", e), (".lo", lo), (".hi", hi), (".p", r["p"])]:
            fact(f"K.{v}.M7-M5.endpoint{k}", x, src_k)
        rows.setdefault("e7", []).append(f"${e:+.2f}$ {ci(lo, hi)}, {pfmt(r['p'])}")
        w = 100 * st_.loc["M5", "worst5_share_of_total"]
        rows.setdefault("w5", []).append(f"${fact(f'K.{v}.M5.worst5', w, src_k):.0f}$")
        s5 = 100 * sl_[(sl_.method == "M5") & np.isclose(sl_.margin, -0.05)].slo.iloc[0]
        rows.setdefault("slo", []).append(f"${fact(f'K.{v}.M5.slo-0.05', s5, src_k):.3f}$")
    lab = {"e5": "Acc-head energy at $\\sigma^\\ast$ (kWh per 1{,}000)",
           "e": "DFL-head vs Acc-head, energy (\\%)", "c_slo": "DFL-head vs Acc-head, SLO-violation term (\\%)",
           "cost": "DFL-head vs Acc-head, total cost (\\%)", "e7": "DFL+CVaR vs Acc-head, energy (\\%)",
           "w5": "Acc-head: worst 5\\% of steps, share of regret (\\%)", "slo": "Acc-head SLO compliance at margin $-0.05$ (\\%)"}
    write("tab_m5m", "\n".join([
        "\\begin{table*}[!t]", "\\centering",
        "\\caption{Acc-head as fixed in advance and the matched Acc-head, side by side (pooled over the three test days). "
        "The matched Acc-head is trained and selected with the budget and rule of DFL-head.}",
        "\\label{tab:m5m}", "\\footnotesize", "\\setlength{\\tabcolsep}{5pt}",
        "\\begin{tabular}{@{}lll@{}}", "\\hline",
        "& Acc-head, fixed in advance & Matched Acc-head (fairness check)\\\\", "\\hline",
        *[f"{lab[k]} & {rows[k][0]} & {rows[k][1]}\\\\" for k in lab], "\\hline", "\\end{tabular}", "\\par\\smallskip",
        "\\begin{minipage}{\\textwidth}\\footnotesize",
        "Same matched level, interpolation, bootstrap and Holm families as Table~\\ref{tab:main} and Table~\\ref{tab:secondary}; "
        "energy rows carry unadjusted $p$ values, cost-term rows Holm-adjusted ones. For the matched Acc-head, the unadjusted $p$ values are 0.12 for the SLO-violation term and 0.08 for the total cost. Worst-step shares are at each method's validation-tuned margin. ",
        "% source: " + src_k, "\\end{minipage}", "\\end{table*}", ""]))
json.dump(F, open(OUT / "facts.json", "w"), indent=1)
print("facts:", len(F))
