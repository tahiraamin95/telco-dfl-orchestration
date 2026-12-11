"""Tier A (POST HOC, descriptive; existing outputs only, no new runs).
(1) bounds: both sides of the 95 % CI of every matched-SLO endpoint comparison, as relative bounds on the effect.
(2) lesson within v2: the same runs compared three ways: equal margin (each test margin; SLO not matched),
    matched SLO on the 6-margin grid without -0.05 (coarse), matched SLO on the 7-margin grid (fine, primary).
(3) noise vs effect: pure planner-seed noise on the TEST day: on the pilot fold, M5 seed 0 and seed 1 forecasts are
    bit-identical to M4's (m5_identity.json), so M5 seed 1 (planner seed 1) vs M4 seed 0 (planner seed 0) differs only in
    the planner seed. Reported per margin and at the pilot matched level, next to the validation-day check and
    the half-widths of the primary CIs.
  python scripts/v2/s6_tierA.py -> results_v2/ft/tierA/{bounds,lesson,noise}.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at  # noqa: E402
from s2ft_analyze import FTR  # noqa: E402

AN = FTR / "analysis_f6_4_2"
OUTD = FTR / "tierA"
LABEL = "POST HOC: descriptive, from existing outputs"


def bounds():
    c = pd.read_csv(AN / "comparisons.csv")
    c = c[(c.metric == "endpoint") & (c.level == "matched")].copy()
    c["base"] = c["diff"] / c["rel"]
    c["rel_ci_lo"], c["rel_ci_hi"] = c.ci_lo / c.base, c.ci_hi / c.base
    c["statement"] = [
        f"{a}: at most {max(0, -lo) * 100:.2f} % less energy and at most {max(0, hi) * 100:.2f} % more energy than {b} (95 % CI)"
        if lo < 0 < hi else f"{a} uses {lo * 100:+.2f} % to {hi * 100:+.2f} % energy vs {b} (95 % CI excludes 0)"
        for a, b, lo, hi in zip(c.comparison.str.split("-").str[0], c.comparison.str.split("-").str[1], c.rel_ci_lo, c.rel_ci_hi)]
    return c[["scope", "comparison", "diff", "rel", "rel_ci_lo", "rel_ci_hi", "ci_lo", "ci_hi", "p", "primary", "statement"]].assign(label=LABEL)


def lesson():
    rows = []
    c = pd.read_csv(AN / "comparisons.csv")
    for _, r in c[(c.metric == "endpoint") & (c.level == "matched")].iterrows():
        base = r["diff"] / r["rel"]
        rows.append(dict(scope=r.scope, comparison=r.comparison, view="matched SLO, 7-margin grid (fine; primary design)",
                         rel=r.rel, rel_ci_lo=r.ci_lo / base, rel_ci_hi=r.ci_hi / base, p=r.p, slo_diff_pp=0.0))
    g = pd.read_csv(AN / "sensitivity_grid6.csv")
    for _, r in g[g.metric == "endpoint"].iterrows():
        base = r.value_b
        rows.append(dict(scope=r.scope, comparison=r.comparison, view="matched SLO, 6-margin grid (coarse; no -0.05)",
                         rel=r.rel, rel_ci_lo=r.ci_lo / base, rel_ci_hi=r.ci_hi / base, p=r.p, slo_diff_pp=0.0))
    e = pd.read_csv(AN / "sensitivity_equal_margin.csv")
    for (sc, cmp_, mg), d in e.groupby(["scope", "comparison", "margin"]):
        en, sl = d[d.metric == "endpoint"].iloc[0], d[d.metric == "slo"]
        rows.append(dict(scope=sc, comparison=cmp_, view=f"equal margin ({mg}; SLO not matched)", rel=en["diff"] / en.value_b,
                         rel_ci_lo=en.ci_lo / en.value_b, rel_ci_hi=en.ci_hi / en.value_b, p=np.nan,
                         slo_diff_pp=float(sl["diff"].iloc[0]) * 100 if len(sl) else np.nan))
    return pd.DataFrame(rows).assign(label=LABEL)


def noise():
    t = pd.read_csv(FTR / "f6" / "closed_loop_test.csv")
    ident = json.loads((FTR / "f6" / "m5_identity.json").read_text())
    assert ident["forecasts_bit_identical"]["s1"]["demand"] and ident["forecasts_bit_identical"]["s1"]["pv"]
    level = json.loads((AN / "results.json").read_text())["matched_levels"]
    level = float(level["6"] if "6" in level else level[6])
    wins = sorted(t[(t.method == "M4") & (t.seed == 0)].window.unique())
    a = t[(t.method == "M4") & (t.seed == 0)]
    b = t[(t.method == "M5") & (t.seed == 1)]
    rows, fa, fb = [], [], []
    for mg in sorted(set(a.margin.round(4)) & set(b.margin.round(4))):
        x = a[a.margin.round(4) == mg].set_index("window").loc[wins].reset_index()
        y = b[b.margin.round(4) == mg].set_index("window").loc[wins].reset_index()
        fa.append(x)
        fb.append(y)
        ex, ey = x.energy_kwh.sum() / x.compliant.sum(), y.energy_kwh.sum() / y.compliant.sum()
        pw = (y.energy_kwh / y.compliant) / (x.energy_kwh / x.compliant) - 1
        rows.append(dict(source="test day, pilot fold: M5 seed 1 vs M4 seed 0 (identical forecasts; planner seed only)",
                         margin=mg, endpoint_rel_diff=ey / ex - 1, per_window_abs_median=float(pw.abs().median()),
                         per_window_abs_max=float(pw.abs().max()),
                         slo_diff_pp=(y.compliant.sum() / y.requests.sum() - x.compliant.sum() / x.requests.sum()) * 100,
                         cost_rel_diff=y.cost.sum() / x.cost.sum() - 1))
    W1 = np.ones((1, len(wins)))
    ma = frontier_at(W1, fa, level, "energy_kwh", "compliant", 1000)[0]
    mb = frontier_at(W1, fb, level, "energy_kwh", "compliant", 1000)[0]
    rows.append(dict(source="test day, pilot fold: same pair at the matched SLO level", margin=np.nan,
                     endpoint_rel_diff=mb / ma - 1, matched_level=level))
    v = json.loads((Path(FTR).parent / "step2_noise_summary.json").read_text())
    rows.append(dict(source="validation day: M4 seed 1 vs seed 0, margin 0", margin=0.0,
                     endpoint_rel_diff=v["rel_diff_seed1_vs_seed0"], per_window_abs_median=v["per_window_rel_diff_median"],
                     per_window_abs_max=v["per_window_rel_diff_max"], slo_diff_pp=(v["slo_seed1"] - v["slo_seed0"]) * 100,
                     cost_rel_diff=v["cost_rel_diff"]))
    bd = bounds()
    for _, r in bd[bd.primary == True].iterrows():  # noqa: E712
        rows.append(dict(source=f"primary CI half-width ({r.scope})", margin=np.nan,
                         endpoint_rel_diff=(r.rel_ci_hi - r.rel_ci_lo) / 2))
    return pd.DataFrame(rows).assign(label=LABEL)


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    for name, f in (("bounds", bounds), ("lesson", lesson), ("noise", noise)):
        df = f()
        df.to_csv(OUTD / f"{name}.csv", index=False)
        print(f"== {name}")
        print(df.drop(columns=["label"]).round(5).to_string())


if __name__ == "__main__":
    main()
