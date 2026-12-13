"""Result figures for the paper (Section VII), from existing result files only.

Writes vector PDF + 600 dpi PNG previews to the LaTeX template's figures/ folder.
Colors match Fig. 1: DFL-head (M6) teal, Acc-head (M5) light blue, Base (M4) navy, DFL+CVaR (M7) amber,
Reactive (M0) grey, oracle black.
Run: CUDA_VISIBLE_DEVICES="".venv/Scripts/python.exe scripts/v2/s8_paper_figures.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results_v2"
FT = R / "ft"
PF = FT / "analysis_perfold_f6_4_2"
OUT = ROOT / "ACCESS_latex_template_20260513-1-1" / "ACCESS_latex_template_20260513" / "figures"

COL = {"M0": "#7A8691", "M1": "#B9C0C7", "M2": "#9AA3AC", "M3": "#5E6872",
       "M4": "#0B3C5D", "M5": "#56B4E9", "M6": "#0E8C7A", "M7": "#E8A317", "OR": "#000000"}
MRK = {"M0": "X", "M1": "v", "M2": "^", "M3": "D", "M4": "o", "M5": "s", "M6": "^", "M7": "D", "OR": "*"}
LS = {"M4": "-", "M5": "--", "M6": "-", "M7": ":", "M5m": "-."}
COL["M5m"], MRK["M5m"] = "#CC79A7", "P"                     # matched Acc-head
PFM = FT / "analysis_perfold_f6_4_2_m5m"
NAME = {"M0": "Reactive", "M1": "Persistence", "M2": "LightGBM", "M3": "Zero-shot", "M4": "Base",
        "M5": "Acc-head", "M6": "DFL-head", "M7": "DFL+CVaR", "OR": "Oracle", "M5m": "Matched Acc-head"}
SINGLE, DOUBLE = 3.5, 7.16
INK, SUB, GRID = "#1F2933", "#52606D", "#E4E7EB"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": SUB, "axes.labelcolor": INK, "xtick.color": SUB,
    "ytick.color": SUB, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.dpi": 600, "lines.linewidth": 1.2, "lines.markersize": 4.5})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print("wrote", name)


def panel(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="right", va="bottom", color=INK)


# ---------------------------------------------------------------- frontier
def fig_frontier():
    iso = pd.read_csv(PF / "iso_slo.csv")
    if (PFM / "iso_slo.csv").exists():                       # matched Acc-head = M5 rows of the variant analysis
        xm = pd.read_csv(PFM / "iso_slo.csv")
        iso = pd.concat([iso, xm[xm.method == "M5"].assign(method="M5m")], ignore_index=True)
    HM = ["M4", "M5", "M5m", "M6", "M7"] if (iso.method == "M5m").any() else ["M4", "M5", "M6", "M7"]
    est = pd.read_csv(PF / "estimability.csv").set_index("fold")
    margins = [-0.3, -0.2, -0.1, -0.05, 0.0, 0.1, 0.2]
    lab = {m: f"margin {m:+.1f}" if m not in (-0.05,) else "margin -0.05" for m in margins}
    lab[0.0] = "margin +0.0"
    scopes = [("pooled_6_4_2", "Pooled over test days", None), ("fold_6", "Test day 6 (pilot)", 6),
              ("fold_4", "Test day 4", 4), ("fold_2", "Test day 2", 2)]
    fig, AX = plt.subplots(2, 4, figsize=(DOUBLE, 4.1), sharey=False, gridspec_kw={"height_ratios": [1, 0.9]})
    axs = AX[0]
    for k, (ax, (sc, title, f)) in enumerate(zip(axs, scopes)):
        for m in HM:
            rows = []
            for g in margins:
                q = iso[(iso.scope == sc) & (iso.method == m) & (iso.level == lab[g])].set_index("metric")
                if not len(q):
                    continue                                 # M5m: only the margins it was run at
                rows.append((100 * (1 - q.loc["slo", "value"]), q.loc["endpoint", "value"],
                             q.loc["endpoint", "ci_lo"], q.loc["endpoint", "ci_hi"]))
            a = np.array(rows)
            o = np.argsort(a[:, 0])
            a = a[o]
            if f is not None:  # pooled bands mix day-to-day level differences; shown per day only
                ax.fill_between(a[:, 0], a[:, 2], a[:, 3], color=COL[m], alpha=0.12, lw=0)
            ax.plot(a[:, 0], a[:, 1], LS[m], color=COL[m], marker=MRK[m], ms=3.2, lw=1.0,
                    mec="white", mew=0.4, label=NAME[m], zorder=3)
        q = iso[(iso.scope == sc) & (iso.method == "OR") & (iso.level == "tuned")].set_index("metric")
        ax.plot(100 * (1 - q.loc["slo", "value"]), q.loc["endpoint", "value"], "*", color=COL["OR"], ms=7,
                mec="white", mew=0.4, zorder=4, label="Oracle")
        ax.axvline(1.0, color=SUB, lw=0.7, ls="--", zorder=1)
        if f is not None:
            ax.axvline(100 * (1 - est.loc[f, "matched_level"]), color=INK, lw=0.7, ls=":", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.4, 25)
        ax.set_title("(" + "abcd"[k] + ") " + title, fontsize=8, color=INK, loc="left", pad=3)
        ax.set_xlabel("SLO violation rate (%)")
        if k == 0:
            ax.set_ylabel("kWh per 1,000 on-time requests")
    # zoom row: energy at the matched level sigma* per day, with 95% intervals
    for k, (sc, title, f) in enumerate(scopes[1:]):
        ax = AX[1][k]
        vs = 1 - est.loc[f, "matched_level"]
        lo_all, hi_all = [], []
        for j, m in enumerate(HM):
            rows = []
            for g in margins:
                q = iso[(iso.scope == sc) & (iso.method == m) & (iso.level == lab[g])].set_index("metric")
                if not len(q):
                    continue
                rows.append((1 - q.loc["slo", "value"], q.loc["endpoint", "value"]))
            a = np.array(sorted(rows))
            ax.plot(100 * a[:, 0], a[:, 1], LS[m], color=COL[m], lw=0.9, zorder=2)
            q = iso[(iso.scope == sc) & (iso.method == m) & (iso.level == "matched")].set_index("metric").loc["endpoint"]
            dx = (j - (len(HM) - 1) / 2) * 0.004
            ax.errorbar(100 * vs + dx, q.value, yerr=[[q.value - q.ci_lo], [q.ci_hi - q.value]], fmt=MRK[m], color=COL[m],
                        ms=3.6, mec="white", mew=0.4, elinewidth=0.8, capsize=1.5, zorder=4)
            lo_all.append(q.ci_lo); hi_all.append(q.ci_hi)
        pad = 0.25 * (max(hi_all) - min(lo_all))
        ax.set_ylim(min(lo_all) - pad, max(hi_all) + pad)
        ax.set_xlim(100 * vs - 0.06, 100 * vs + 0.06)
        ax.axvline(100 * vs, color=INK, lw=0.7, ls=":", zorder=1)
        ax.set_title("(" + "efg"[k] + ") Zoom at $\\sigma^\\ast$, day " + str(f), fontsize=8, color=INK, loc="left", pad=3)
        ax.set_xlabel("SLO violation rate (%)")
        if k == 0:
            ax.set_ylabel("kWh per 1,000 on-time requests")
    h, l = axs[0].get_legend_handles_labels()
    h += [Line2D([], [], color=SUB, ls="--", lw=0.7), Line2D([], [], color=INK, ls=":", lw=0.7)]
    l += ["99% target", "matched level $\\sigma^\\ast$"]
    AX[1][3].axis("off")
    AX[1][3].legend(h, l, loc="center", ncol=1, handlelength=2.2, fontsize=7.2)
    fig.tight_layout(w_pad=0.6, h_pad=0.8)
    save(fig, "fig_frontier")


# ---------------------------------------------------------------- cost terms + tail
def rel_ci(r):
    base = r["diff"] / r["rel"]
    return 100 * r["rel"], 100 * r["ci_lo"] / base, 100 * r["ci_hi"] / base


def fig_cost_tail():
    c = pd.read_csv(FT / "analysis_f6_4_2" / "comparisons.csv")
    c = c[(c.scope == "pooled_6_4_2") & (c.level == "matched")]
    terms = [("c_energy", "Facility energy term"), ("c_grid", "Grid term"), ("c_start", "Start-up term"),
             ("c_slo", "SLO-violation term"), ("cost", "Total cost")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(terms))[::-1]
    for j, (cmp_, m, dy) in enumerate([("M6-M5", "M6", 0.2), ("M7-M5", "M7", -0.2)]):
        for yy, (t, _) in zip(y, terms):
            r = c[(c.comparison == cmp_) & (c.metric == t)].iloc[0]
            v, lo, hi = rel_ci(r)
            a1.barh(yy + dy, v, height=0.34, color=COL[m], alpha=0.9, zorder=3)
            a1.plot([lo, hi], [yy + dy] * 2, color=INK, lw=0.8, zorder=4)
            a1.plot([lo, lo], [yy + dy - 0.07, yy + dy + 0.07], color=INK, lw=0.8, zorder=4)
            a1.plot([hi, hi], [yy + dy - 0.07, yy + dy + 0.07], color=INK, lw=0.8, zorder=4)
            p = r["p_holm"]
            ps = "p<0.001" if p < 0.001 else f"p={p:.2f}" if p < 0.995 else "p=1.00"
            a1.text(max(hi, 0) + 1.2, yy + dy, f"{v:+.1f}% ({ps})", va="center", fontsize=6.3, color=SUB)
    a1.axvline(0, color=SUB, lw=0.7)
    a1.set_yticks(y)
    a1.set_yticklabels([t[1] for t in terms])
    a1.set_xlim(-24, 34)
    a1.set_xlabel("Difference from Acc-head at matched SLO (%)")
    a1.grid(axis="y", visible=False)
    a1.legend([plt.Rectangle((0, 0), 1, 1, color=COL["M6"]), plt.Rectangle((0, 0), 1, 1, color=COL["M7"])],
              ["DFL-head", "DFL+CVaR"], loc="lower right", fontsize=7)
    panel(a1, "(a)")

    t = pd.read_csv(R / "step3_tail_stats.csv")
    t = t[t.quantity == "regret"].set_index("method")
    ms = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    vals = [100 * t.loc[m, "worst5_share_of_total"] for m in ms]
    tm_ = R / "step3_m5m_tail_stats.csv"                    # matched Acc-head next to Acc-head
    if tm_.exists():
        x = pd.read_csv(tm_)
        ms.insert(6, "M5m")
        vals.insert(6, 100 * x[(x.quantity == "regret") & (x.method == "M5")].worst5_share_of_total.iloc[0])
    bars = a2.bar(range(len(ms)), vals, color=[COL[m] for m in ms], width=0.66, zorder=3,
                  edgecolor=[INK if m == "M6" else "none" for m in ms], linewidth=0.6)
    for i, v in enumerate(vals):
        a2.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.8, color=INK)
    a2.set_xticks(range(len(ms)))
    a2.set_xticklabels([NAME[m] for m in ms], rotation=35, ha="right", rotation_mode="anchor", fontsize=7)
    a2.set_ylim(0, 85)
    a2.set_ylabel("Regret in worst 5% of steps (%)")
    if "M5m" in ms:
        a2.set_xticklabels([NAME[m] for m in ms], rotation=35, ha="right",
                           rotation_mode="anchor", fontsize=7)
    a2.grid(axis="x", visible=False)
    panel(a2, "(b)")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_cost_tail")


# ---------------------------------------------------------------- mechanism by hour
def fig_mechanism():
    d = pd.read_csv(FT / "mechanism" / "demand.csv")
    d = d[(d.leads == "lead1") & d.hour.notna()]
    g = d.groupby(["method", "hour"])[["median_bias_rel", "upper_spread_rel"]].mean().reset_index()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(SINGLE, 1.75))
    for m in ["M5", "M6"]:
        x = g[g.method == m]
        a1.plot(x.hour, 100 * x.median_bias_rel, LS[m], color=COL[m], marker=MRK[m], ms=2.6, lw=1.0,
                mec="white", mew=0.3, label=NAME[m])
        a2.plot(x.hour, 100 * x.upper_spread_rel, LS[m], color=COL[m], marker=MRK[m], ms=2.6, lw=1.0,
                mec="white", mew=0.3, label=NAME[m])
    a1.axhline(0, color=INK, lw=0.7)
    for a, yl, p in [(a1, "Median bias (% of mean demand)", "(a)"), (a2, "Upper spread (% of mean demand)", "(b)")]:
        a.set_xticks([0, 6, 12, 18, 23])
        a.set_xlabel("Hour of day")
        a.set_ylabel(yl, fontsize=7.2)
        panel(a, p)
    h, l = a1.get_legend_handles_labels()
    h.append(Line2D([], [], color=INK, lw=0.7)); l.append("actual (zero bias)")
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.55, 1.1), fontsize=7, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_mechanism")


# ---------------------------------------------------------------- SLO vs margin
def fig_slo_margin():
    s = pd.read_csv(FT / "analysis_f6_4_2" / "slo_vs_target.csv")
    s = s[s.scope == "pooled_6_4_2"]
    fig, ax = plt.subplots(figsize=(SINGLE, 1.95))
    sm_ = FT / "analysis_f6_4_2_m5m" / "slo_vs_target.csv"   # matched Acc-head
    HM = ["M4", "M5", "M6", "M7"]
    if sm_.exists():
        x = pd.read_csv(sm_)
        s = pd.concat([s, x[(x.scope == "pooled_6_4_2") & (x.method == "M5")].assign(method="M5m")], ignore_index=True)
        HM = ["M4", "M5", "M5m", "M6", "M7"]
    off = {m: 0.004 * (j - (len(HM) - 1) / 2) for j, m in enumerate(HM)}
    for m in HM:
        x = s[(s.method == m) & (s.margin >= -0.1)].sort_values("margin")
        ax.errorbar(x.margin + off[m], 100 * x.slo, yerr=[100 * (x.slo - x.ci_lo), 100 * (x.ci_hi - x.slo)],
                    fmt=LS[m], color=COL[m], marker=MRK[m], ms=3.6, lw=1.0, capsize=1.5, elinewidth=0.7,
                    mec="white", mew=0.4, label=NAME[m])
    ax.axhline(99, color=SUB, ls="--", lw=0.7)
    ax.text(0.205, 99.05, "99% target", fontsize=6.8, color=SUB, ha="right", va="bottom")
    ax.set_xlim(-0.12, 0.21)
    ax.set_ylim(96.8, 99.7)
    ax.set_xticks([-0.1, -0.05, 0, 0.1, 0.2])
    ax.set_xlabel("Safety margin $m$")
    ax.set_ylabel("SLO compliance (%)")
    ax.legend(loc="lower right", fontsize=6.8)
    fig.tight_layout()
    save(fig, "fig_slo_margin")


# ---------------------------------------------------------------- value of forecasting
def fig_value():
    d = pd.read_csv(FT / "posthoc_daynight" / "comparisons.csv")
    d = d[(d.scope == "pooled_6_4_2") & (d.comparison == "M4-M0")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 1.95), gridspec_kw={"width_ratios": [1, 1.25]})
    cats = [("day", "energy_kwh", "Facility energy,\nsteps with PV"), ("day", "grid_kwh", "Grid energy,\nsteps with PV"),
            ("night", "energy_kwh", "Facility = grid energy,\nsteps without PV")]
    x = np.arange(len(cats))
    for j, (m, col, dx) in enumerate([("M0", "value_b", -0.18), ("M4", "value_a", 0.18)]):
        v = [d[(d.part == p) & (d.metric == mt)][col].iloc[0] for p, mt, _ in cats]
        a1.bar(x + dx, v, width=0.34, color=COL[m], label=NAME[m], zorder=3)
    for i, (p, mt, _) in enumerate(cats):
        r = d[(d.part == p) & (d.metric == mt)].iloc[0]
        a1.text(i + 0.18, r.value_a + 30, f"{100 * r.rel:+.1f}%", ha="center", fontsize=6.8, color=INK)
    a1.set_xticks(x)
    a1.set_xticklabels([c[2] for c in cats], fontsize=6.6)
    a1.set_ylabel("Energy per window (kWh)")
    a1.set_ylim(0, 1700)
    a1.grid(axis="x", visible=False)
    a1.legend(loc="upper right", fontsize=7, ncol=1)
    panel(a1, "(a)")

    sf = pd.read_csv(R / "tables" / "final_solar_first.csv").set_index("method")
    ms = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "OR"]
    v = [1000 * sf.loc[m, "n_event_steps"] / sf.loc[m, "n_steps"] for m in ms]
    a2.bar(range(len(ms)), v, color=[COL[m] for m in ms], width=0.66, zorder=3)
    for i, m in enumerate(ms):
        a2.text(i, v[i] + 0.6, f"{v[i]:.1f}", ha="center", fontsize=6.6, color=INK)
    a2.set_xticks(range(len(ms)))
    a2.set_xticklabels([NAME[m] for m in ms], rotation=35, ha="right", rotation_mode="anchor", fontsize=7)
    a2.set_ylabel("Solar-first events per 1,000 steps")
    a2.set_ylim(0, 36)
    a2.grid(axis="x", visible=False)
    panel(a2, "(b)")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_value")


# ---------------------------------------------------------------- accuracy vs cost
def fig_accuracy():
    d = pd.read_csv(R / "tables" / "final_accuracy_vs_decision.csv")
    m = d.groupby("method")[["demand_pinball", "pv_pinball", "cost"]].mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(SINGLE, 1.8), sharey=True)
    for meth, r in m.iterrows():
        for a, col in [(a1, "demand_pinball"), (a2, "pv_pinball")]:
            a.scatter(r[col], r.cost, s=26, color=COL[meth], marker=MRK[meth], edgecolor="white", lw=0.4, zorder=3)
            off = {("pv_pinball", "M6"): (4, -7), ("pv_pinball", "M2"): (5, 0), ("pv_pinball", "M7"): (4, 1),
                   ("demand_pinball", "M2"): (-6, -10)}.get((col, meth), (3, 2))
            a.annotate(NAME[meth], (r[col], r.cost), xytext=off, textcoords="offset points", fontsize=6.5, color=INK)
    a1.set_xlabel("Demand pinball loss")
    a2.set_xlabel("PV pinball loss (kWh/kWp)")
    a1.set_ylabel("Closed-loop cost per window")
    a1.set_xlim(0.28, 0.82)
    a2.set_xlim(0.0085, 0.030)
    panel(a1, "(a)")
    panel(a2, "(b)")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_accuracy")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_frontier, fig_cost_tail, fig_mechanism, fig_slo_margin, fig_value, fig_accuracy):
        f()
