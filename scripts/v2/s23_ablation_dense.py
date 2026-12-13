"""(post hoc, review comment 4): start-up-unaware ablation on the dense margin grid.

Aware lanes (M4 s0, M6 s0/s1) come from closed_loop_test.csv + closed_loop_test_dense.csv; unaware lanes (M4u s0,
M6u s0/s1) from closed_loop_test_startup_ablation.csv + closed_loop_test_abl_dense.csv. Both use the same six margins
MG, so the matched-level interpolation of aware and unaware rests on the same grid (the original ablation had only
-0.1, 0, 0.1). Same estimators as s5_startup_ablation_all.py (window bootstrap per day, hierarchical over days).
Also reports, per day and method, the SLO compliance at each margin, whether compliance is monotone in the margin,
and the two margins whose compliance brackets the matched level (frontier_at sorts points by compliance, so a
nonmonotone point is interpolated with its neighbours in compliance, not in margin).
  python scripts/v2/s23_ablation_dense.py -> results_v2/ft/ablation_startup_dense/{matched,equal_margin}.csv, meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at, pooled  # noqa: E402
from s2ft_analyze import FTR, ci, combine, pval  # noqa: E402

AN = FTR / "ablation_startup_dense"
B = 10_000
MG = (-0.1, -0.05, -0.025, 0.0, 0.05, 0.1)
PAIRS = (("M4u", "M4"), ("M6u", "M6"))
RATIO = {"endpoint": ("energy_kwh", "compliant", 1000), "grid_kwh_per_1k": ("grid_kwh", "compliant", 1000),
         "slo": ("compliant", "requests", 1)}
MATCHED = {"endpoint": RATIO["endpoint"], "grid_kwh_per_1k": RATIO["grid_kwh_per_1k"], "starts": ("starts", None, 1),
           "cost": ("cost", None, 1)}
MEAN = ("starts", "cost", "c_slo")


def lanes(df, method, margin, wins):
    out = []
    for s in sorted(df[df.method == method].seed.unique()):
        x = df[(df.method == method) & (df.seed == s) & (df.margin.round(4) == round(margin, 4))].set_index("window").reindex(wins)
        if not x.requests.isna().any():
            out.append(x.reset_index())
    return out


def main():
    AN.mkdir(parents=True, exist_ok=True)
    levels = json.loads((FTR / "analysis_f6_4_2" / "results.json").read_text())["matched_levels"]
    rng = np.random.default_rng(0)
    per_fold, used, skipped, grid = {}, [], [], {}
    for f in (6, 4, 2):
        p = FTR / f"f{f}"
        need = [p / n for n in ("closed_loop_test.csv", "closed_loop_test_dense.csv",
                                "closed_loop_test_startup_ablation.csv", "closed_loop_test_abl_dense.csv")]
        if not all(x.exists() for x in need):
            skipped.append(f)
            continue
        d = [pd.read_csv(x) for x in need]
        aware = pd.concat([x[x.method.isin(["M4", "M6"])] for x in d[:2]], ignore_index=True)
        df = pd.concat([x for x in (aware, d[2], d[3]) if len(x)], ignore_index=True)
        wins = sorted(d[0].window.unique())
        if not all(len(lanes(df, m, mg, wins)) == (1 if m.startswith("M4") else 2)
                   for m in ("M4", "M6", "M4u", "M6u") for mg in MG):
            skipped.append(f)
            continue
        lv = float(levels[str(f)])
        W = np.vstack([np.ones(len(wins)), rng.multinomial(len(wins), np.ones(len(wins)) / len(wins), size=B)]).astype(float)
        est = {}
        for m in ("M4", "M6", "M4u", "M6u"):
            for mg in MG:
                xs = lanes(df, m, mg, wins)
                for k, (num, den, sc) in RATIO.items():
                    est[(m, mg, k)] = np.mean([pooled(W, x, num, den, sc) for x in xs], 0)
                for k in MEAN:
                    est[(m, mg, k)] = np.mean([pooled(W, x, k, None, 1) for x in xs], 0)
            per_mg = [lanes(df, m, mg, wins) for mg in MG]
            fr = [[per_mg[j][i] for j in range(len(MG))] for i in range(len(per_mg[0]))]
            for k, (num, den, sc) in MATCHED.items():
                est[(m, "matched", k)] = np.nanmean(np.stack([frontier_at(W, x, lv, num, den, sc) for x in fr]), 0)
            # grid diagnostics on the point estimate (seed-mean compliance per margin)
            slo = [float(np.mean([100 * x.compliant.sum() / x.requests.sum() for x in per_mg[j]])) for j in range(len(MG))]
            o = np.argsort(slo)
            cs = np.array(slo)[o]
            i = int(np.searchsorted(cs, 100 * lv))
            br = [MG[o[i - 1]], MG[o[i]]] if 0 < i < len(MG) else None
            grid[f"day{f}_{m}"] = dict(slo_by_margin={f"{mg:+.3f}": s for mg, s in zip(MG, slo)},
                                       monotone=bool(np.all(np.diff(slo) >= 0)), bracket=br, level=100 * lv)
        per_fold[f] = est
        used.append(f)
    scopes = {f"fold_{f}": [f] for f in used}
    if len(used) > 1:
        scopes["pooled_" + "_".join(map(str, used))] = used
    rows, mrows = [], []
    for sc, fl in scopes.items():
        F = len(fl)
        M = np.vstack([np.ones(F), rng.multinomial(F, np.ones(F) / F, size=B)]).astype(float) if F > 1 else np.ones((B + 1, 1))
        est = combine(per_fold, fl, M)
        for a, b in PAIRS:
            for mg in MG:
                for k in tuple(RATIO) + MEAN:
                    dd = est[(a, mg, k)] - est[(b, mg, k)]
                    lo, hi, share = ci(dd)
                    rows.append(dict(scope=sc, comparison=f"{a}-{b}", margin=mg, metric=k, unaware=float(est[(a, mg, k)][0]),
                                     aware=float(est[(b, mg, k)][0]), diff=float(dd[0]),
                                     rel=float(dd[0] / est[(b, mg, k)][0]) if est[(b, mg, k)][0] else np.nan,
                                     ci_lo=lo, ci_hi=hi, p=pval(dd), share_boot_valid=share))
            for k in MATCHED:
                dd = est[(a, "matched", k)] - est[(b, "matched", k)]
                lo, hi, share = ci(dd)
                ref = est[(b, "matched", k)][0]
                mrows.append(dict(scope=sc, comparison=f"{a}-{b}", metric=k, unaware=float(est[(a, "matched", k)][0]),
                                  aware=float(ref), diff=float(dd[0]), rel=float(dd[0] / ref), rel_ci_lo=lo / ref,
                                  rel_ci_hi=hi / ref, p=pval(dd), share_boot_valid=share))
    pd.DataFrame(rows).to_csv(AN / "equal_margin.csv", index=False)
    pd.DataFrame(mrows).to_csv(AN / "matched.csv", index=False)
    (AN / "meta.json").write_text(json.dumps(dict(decision="comment 4 (post hoc)", margins=MG, folds_used=used,
                                                  folds_skipped=skipped, B=B, grid=grid), indent=1))
    pd.set_option("display.width", 250)
    print("used", used, "skipped", skipped)
    print(json.dumps(grid, indent=1))
    print(pd.DataFrame(mrows)[["scope", "comparison", "metric", "rel", "rel_ci_lo", "rel_ci_hi", "p", "share_boot_valid"]]
          .round(4).to_string())


if __name__ == "__main__":
    main()
