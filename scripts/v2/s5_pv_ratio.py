"""PV-ratio-4 sensitivity, fold 4, seed 0.
Matched level = SLO compliance of M4p4 on the fold-4 validation windows at margin 0. Test: M4p4, M5p4, M6p4 on the
7-margin grid; iso-SLO kWh per 1,000 on-time requests (no extrapolation), window-block bootstrap (B = 10,000).
Like-for-like contrast: the same comparisons at pv_ratio 2 from the existing fold-4 seed-0 runs, at the fold's own matched level.
  python scripts/v2/s5_pv_ratio.py -> results_v2/ft/pv_ratio/{matched,equal_margin}.csv, meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at, pooled  # noqa: E402
from s2ft_analyze import FTR, at_margin, ci, pval  # noqa: E402

AN = FTR / "pv_ratio"
B = 10_000
MARGINS = (-0.3, -0.2, -0.1, -0.05, 0.0, 0.1, 0.2)
MET = {"endpoint": ("energy_kwh", "compliant", 1000), "grid_kwh_per_1k": ("grid_kwh", "compliant", 1000),
       "slo": ("compliant", "requests", 1), "cost": ("cost", None, 1), "c_slo": ("c_slo", None, 1)}


def main():
    AN.mkdir(parents=True, exist_ok=True)
    f4 = FTR / "f4"
    pt, pv = f4 / "closed_loop_test_pv4.csv", f4 / "closed_loop_val_pv4.csv"
    if not (pt.exists() and pv.exists()):
        print("PV-ratio-4 runs missing")
        return
    v = pd.read_csv(pv)
    level4 = float(v.compliant.sum() / v.requests.sum())
    level2 = float(json.loads((FTR / "analysis_f6_4_2" / "results.json").read_text())["matched_levels"]["4"])
    t4 = pd.read_csv(pt)
    t2 = pd.read_csv(f4 / "closed_loop_test.csv")
    t2 = t2[t2.method.isin(["M4", "M5", "M6"]) & (t2.seed == 0)].copy()
    wins = sorted(t2.window.unique())
    W = np.vstack([np.ones(len(wins)), np.random.default_rng(0).multinomial(len(wins), np.ones(len(wins)) / len(wins), size=B)]).astype(float)
    est = {}
    for ratio, df, sfx, level in ((4, t4, "p4", level4), (2, t2, "", level2)):
        for m in ("M4", "M5", "M6"):
            xs = [at_margin(df, wins, m + sfx, 0, mg) for mg in MARGINS]
            if any(x is None for x in xs):
                continue
            est[(ratio, m, "matched")] = frontier_at(W, xs, level, "energy_kwh", "compliant", 1000)
            for mg, x in zip(MARGINS, xs):
                for k, (num, den, sc) in MET.items():
                    est[(ratio, m, mg, k)] = pooled(W, x, num, den, sc)
    rows, erows = [], []
    for ratio in (4, 2):
        for a, b in (("M6", "M5"), ("M6", "M4"), ("M5", "M4")):
            if (ratio, a, "matched") not in est or (ratio, b, "matched") not in est:
                continue
            d = est[(ratio, a, "matched")] - est[(ratio, b, "matched")]
            lo, hi, share = ci(d)
            base = est[(ratio, b, "matched")][0]
            rows.append(dict(pv_ratio=ratio, comparison=f"{a}-{b}", level=level4 if ratio == 4 else level2, value_a=float(est[(ratio, a, "matched")][0]),
                             value_b=float(base), diff=float(d[0]), rel=float(d[0] / base) if np.isfinite(base) else np.nan,
                             rel_ci_lo=lo / base if np.isfinite(base) else np.nan, rel_ci_hi=hi / base if np.isfinite(base) else np.nan,
                             p=pval(d), share_boot_valid=share, estimable=bool(np.isfinite(d[0]))))
            for mg in MARGINS:
                for k in MET:
                    if (ratio, a, mg, k) not in est:
                        continue
                    d = est[(ratio, a, mg, k)] - est[(ratio, b, mg, k)]
                    lo, hi, share = ci(d)
                    base = est[(ratio, b, mg, k)][0]
                    erows.append(dict(pv_ratio=ratio, comparison=f"{a}-{b}", margin=mg, metric=k, diff=float(d[0]),
                                      rel=float(d[0] / base) if base else np.nan, ci_lo=lo, ci_hi=hi, p=pval(d)))
    pd.DataFrame(rows).to_csv(AN / "matched.csv", index=False)
    pd.DataFrame(erows).to_csv(AN / "equal_margin.csv", index=False)
    sol = {}
    for ratio, df, sfx in ((4, t4, "p4"), (2, t2, "")):
        x = df[(df.method == "M4" + sfx) & np.isclose(df.margin, 0.0)]
        sol[ratio] = float(x.pv_used_kwh.sum() / x.energy_kwh.sum()) if "pv_used_kwh" in x and len(x) else None
    (AN / "meta.json").write_text(json.dumps(dict(criteria="", decision="",
                                                  matched_level_pv4=level4, matched_level_pv2=level2, solar_share_energy_M4_margin0=sol,
                                                  B=B, fold=4, seed=0), indent=1))
    pd.set_option("display.width", 250)
    print(json.dumps(sol))
    print(pd.DataFrame(rows).round(5).to_string())


if __name__ == "__main__":
    main()
