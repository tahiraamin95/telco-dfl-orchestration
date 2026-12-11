"""Tier B /: results by weather type (fixed in advance: B).
Daily clear-sky index per PV date and site: k = daily PV energy / max daily PV energy of that site over all record days
within +/-15 days of the same day of year (PVGIS record 2022-2023). Window k = mean over the 5 sites.
Classes: clear k >= 0.8, variable 0.5 <= k < 0.8, overcast k < 0.5; fallback (fixed in advance): tertiles of k over the 13
test dates if any class has < 3 dates. Per class, pooled over folds 6, 4, 2 (same 13 dates on every fold; hierarchical
bootstrap folds then windows within class, B = 10,000):
 (1) M6 - M5 and M6 - M4 kWh per 1,000 on-time requests at each fold's matched SLO level on the class's own frontier
     (7-margin grid, seeds averaged, no extrapolation);
 (2) equal margin 0: M6 - M5; M4 (tuned 0) - M0 (tuned 0.1); oracle headroom OR - M4 (tuned): kWh per 1,000 on-time
     requests, grid kWh per 1,000, SLO, total cost per window.
Descriptive. python scripts/v2/s5_weather.py -> results_v2/ft/weather/{classes,comparisons}.csv, meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at, pooled  # noqa: E402
from s2ft_analyze import FTR, at_margin, ci, combine, load, pval, tuned_margins  # noqa: E402
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_solar  # noqa: E402

OUTD = FTR / "weather"
FOLDS = (6, 4, 2)
B = 10_000
METRICS = {"endpoint": ("energy_kwh", "compliant", 1000), "grid_kwh_per_1k": ("grid_kwh", "compliant", 1000),
           "slo": ("compliant", "requests", 1), "cost": ("cost", None, 1)}


def classify(dates):
    pv = load_solar(Config())["pv"]
    daily = pv.resample("1D").sum()                                   # per kWp, per site
    doy = daily.index.dayofyear.to_numpy()
    rows = []
    for d in dates:
        ts = pd.Timestamp(d, tz=daily.index.tz)
        dd = np.abs(((doy - ts.dayofyear + 182) % 365) - 182) <= 15
        ref = daily[dd].max()
        k = (daily.loc[ts] / ref).to_numpy()
        rows.append(dict(pv_date=d, k_mean=float(k.mean()), **{f"k_site{i}": float(x) for i, x in enumerate(k)}))
    c = pd.DataFrame(rows)
    c["cls"] = np.where(c.k_mean >= 0.8, "clear", np.where(c.k_mean >= 0.5, "variable", "overcast"))
    rule = "fixed thresholds (0.8 / 0.5)"
    if c.cls.value_counts().reindex(["clear", "variable", "overcast"]).fillna(0).min() < 3:
        q = c.k_mean.rank(method="first")
        c["cls"] = pd.cut(q, [0, len(c) / 3, 2 * len(c) / 3, len(c) + 1], labels=["low k", "mid k", "high k"]).astype(str)
        rule = "fallback: tertiles of k over the 13 test dates (a fixed-threshold class had < 3 dates)"
    return c, rule


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    tm = tuned_margins()
    levels = json.loads((FTR / "analysis_f6_4_2" / "results.json").read_text())["matched_levels"]
    data = {f: load(f) for f in FOLDS}
    t6 = data[6]["test"]
    wins_all = sorted(t6.window.unique())
    dates = [f"{w[1:5]}-{w[5:7]}-{w[7:9]}" for w in wins_all]
    cls, rule = classify(dates)
    cls["window"] = wins_all
    cls.to_csv(OUTD / "classes.csv", index=False)
    rng = np.random.default_rng(0)
    rows = []
    for c_name in sorted(cls.cls.unique()):
        wins = sorted(cls[cls.cls == c_name].window)
        per_fold = {}
        for f in FOLDS:
            t = data[f]["test"]
            o = data[f].get("oracle")
            assert set(wins) <= set(t.window.unique())
            n = len(wins)
            Wf = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=B)]).astype(float)
            est = {}
            for m in ("M4", "M5", "M6"):
                seeds = sorted(t[t.method == m].seed.unique())
                fr = []
                for s in seeds:
                    mgs = sorted(t[(t.method == m) & (t.seed == s)].margin.round(4).unique())
                    xs = [at_margin(t, wins, m, s, mg) for mg in mgs]
                    if all(x is not None for x in xs):
                        fr.append(frontier_at(Wf, xs, float(levels[str(f)]), "energy_kwh", "compliant", 1000))
                est[(m, "matched", "endpoint")] = np.nanmean(np.stack(fr), 0) if len(fr) == len(seeds) else np.full(B + 1, np.nan)
                for k, v in METRICS.items():
                    xs = [at_margin(t, wins, m, s, 0.0) for s in seeds]
                    est[(m, "m0", k)] = np.mean([pooled(Wf, x, *v) for x in xs], 0)
            for m, mg in (("M0", tm[("M0", 0)]), ("M4", tm[("M4", 0)])):
                x = at_margin(t, wins, m, 0, mg)
                for k, v in METRICS.items():
                    est[(m, "tuned", k)] = pooled(Wf, x, *v)
            if o is not None:
                x = o[o.window.isin(wins)].set_index("window").reindex(wins).reset_index()
                for k, v in METRICS.items():
                    est[("OR", "tuned", k)] = pooled(Wf, x, *v)
            per_fold[f] = est
        scopes = {f"fold_{f}": [f] for f in FOLDS}
        scopes["pooled_6_4_2"] = list(FOLDS)
        for sc, fl in scopes.items():
            F = len(fl)
            M = np.vstack([np.ones(F), rng.multinomial(F, np.ones(F) / F, size=B)]).astype(float) if F > 1 else np.ones((B + 1, 1))
            est = combine(per_fold, fl, M)
            comps = [("M6-M5", ("M6", "matched", "endpoint"), ("M5", "matched", "endpoint"), "matched SLO"),
                     ("M6-M4", ("M6", "matched", "endpoint"), ("M4", "matched", "endpoint"), "matched SLO")]
            for k in METRICS:
                comps += [("M6-M5", ("M6", "m0", k), ("M5", "m0", k), "equal margin 0"),
                          ("M4-M0", ("M4", "tuned", k), ("M0", "tuned", k), "tuned margins (M4 0, M0 0.1)"),
                          ("OR-M4", ("OR", "tuned", k), ("M4", "tuned", k), "oracle headroom vs tuned M4")]
            for name, a, b, view in comps:
                if a not in est or b not in est:
                    continue
                d = est[a] - est[b]
                lo, hi, share = ci(d)
                base = est[b][0]
                rows.append(dict(weather=c_name, n_dates=len(wins), scope=sc, comparison=name, view=view, metric=a[2],
                                 value_a=float(est[a][0]), value_b=float(base), diff=float(d[0]),
                                 rel=float(d[0] / base) if np.isfinite(base) and base else np.nan,
                                 rel_ci_lo=lo / base if np.isfinite(base) and base else np.nan,
                                 rel_ci_hi=hi / base if np.isfinite(base) and base else np.nan,
                                 p=pval(d), share_boot_valid=share, estimable=bool(np.isfinite(d[0]))))
    out = pd.DataFrame(rows)
    out.to_csv(OUTD / "comparisons.csv", index=False)
    (OUTD / "meta.json").write_text(json.dumps(dict(criteria="", decision="",
                                                    rule=rule, B=B, folds=list(FOLDS), class_counts=cls.cls.value_counts().to_dict()), indent=1))
    pd.set_option("display.width", 250)
    print(rule)
    print(cls[["pv_date", "k_mean", "cls"]].round(3).to_string())
    p = out[(out.scope == "pooled_6_4_2") & (out.metric.isin(["endpoint", "slo", "cost"]))]
    print(p[["weather", "n_dates", "comparison", "view", "metric", "rel", "rel_ci_lo", "rel_ci_hi", "diff", "p", "share_boot_valid"]].round(4).to_string())


if __name__ == "__main__":
    main()
