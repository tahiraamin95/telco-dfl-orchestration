"""Tier B /: what the DFL head learned (fixed in advance: A).
CPU only (no GPU environment is built). Test-day forecasts of M5 and M6 (seeds averaged) on folds 6, 4, 2 vs truth.
Demand (fleet work per step): median signed error relative to mean demand, coverage of q0.90 / q0.99, upper spread
(q0.90 - q0.50) relative to mean demand; per hour of day and overall; lead 1 (primary) and mean of leads 1..7.
PV (per site, per kWp, daytime steps = truth or median > 0): median signed error, coverage of q0.10 (share truth >= q0.10).
Link: per (fold, target step), Spearman of the M6 - M5 lead-1 upper-spread difference vs the M6 - M5 per-step c_slo at
margin 0 (windows and seeds averaged); per (fold, window, target step, daytime), Spearman of the M6 - M5 PV median bias
(fleet kWh, sites summed with kWp) vs M6 - M5 per-step c_grid at margin 0. A lead-1 forecast issued at step t targets
step t + 1, whose capacity it sized (1-step plan-to-ready delay). CIs: blocks of 4 steps (1 h) within fold, folds fixed,
B = 10,000 (seed 0). Descriptive.
  python scripts/v2/s5_mechanism.py -> results_v2/ft/mechanism/{demand,pv,link}.csv, meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC  # noqa: E402
from s2_eval import FT, steps_path, windows_ft  # noqa: E402
from s2ft_analyze import FTR  # noqa: E402
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch.forecast import QL  # noqa: E402
from teleorch.system import system_from_workload  # noqa: E402

OUTD = FTR / "mechanism"
FOLDS = (6, 4, 2)
B = 10_000
QL = np.asarray(QL)
I50, I90, I99, I10 = (int(np.argmin(np.abs(QL - q))) for q in (0.5, 0.9, 0.99, 0.1))
LEADS = (1, 2, 3, 4, 5, 6, 7)


class _E:   # minimal stand-in for s2_eval.Env (windows_ft needs pvdf.index and do)
    pass


def block_boot(vals_by_fold, stat, rng, blk=4):
    """vals_by_fold: list of (T...) arrays per fold; resample 4-step blocks within each fold; stat(list) -> scalar."""
    out = np.empty(B)
    for b in range(B):
        res = []
        for v in vals_by_fold:
            T = len(v)
            nb = int(np.ceil(T / blk))
            starts = rng.integers(0, T - blk + 1, nb)
            idx = np.concatenate([np.arange(s, s + blk) for s in starts])[:T]
            res.append(v[idx])
        out[b] = stat(res)
    return out


def spearman(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    rx, ry = pd.Series(x[m]).rank().to_numpy(), pd.Series(y[m]).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cfg = Config()
    wl = load_workload(cfg)
    D = wl.D.to_numpy()
    kwp = system_from_workload(cfg, wl).pv_kwp
    pvdf = load_solar(cfg)["pv"]
    pv = pvdf.to_numpy()
    do, po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
    dpos, ppos = {int(o): i for i, o in enumerate(do)}, {int(o): i for i, o in enumerate(po)}
    env = _E()
    env.pvdf, env.do = pvdf, do
    dem_rows, pv_rows, link_rows = [], [], []
    per_fold_dem, per_fold_link_d, per_fold_link_p = {}, {}, {}
    for f in FOLDS:
        W = windows_ft(env, "test", f)
        t0, t1 = W[0]["t0"], W[0]["t1"]
        fc = {m: [(np.load(FT / f"f{f}" / f"demand_{m.lower()}_s{s}.npy", mmap_mode="r"),
                   np.load(FT / f"f{f}" / f"pv_{m.lower()}_s{s}.npy", mmap_mode="r")) for s in (0, 1)] for m in ("M5", "M6")}
        # demand: origins t in [t0 - 1, t1 - 2] so that lead-1 targets t0..t1-1 (target-step aligned)
        dstat = {}
        for m in ("M5", "M6"):
            q = np.mean([np.stack([np.asarray(d[dpos[t]]) for t in range(t0 - 1, t1 - 1) if t in dpos]) for d, _ in fc[m]], 0)
            dstat[m] = q                                                        # (T, H, Q), origin t0-1.. t1-2
        tt = np.arange(t0 - 1, t1 - 1)
        assert all(int(t) in dpos for t in tt), "missing demand origins on the test day"
        mD = D[t0:t1].mean()
        for lead_set, lname in (((1,), "lead1"), (LEADS, "lead1-7")):
            for m in ("M5", "M6"):
                q = dstat[m]
                err, c90, c99, spr = [], [], [], []
                for h in lead_set:
                    tgt = tt + h
                    ok = tgt < len(D)
                    y = D[tgt[ok]]
                    err.append((q[ok, h, I50] - y) / mD)
                    c90.append((y <= q[ok, h, I90]).astype(float))
                    c99.append((y <= q[ok, h, I99]).astype(float))
                    spr.append((q[ok, h, I90] - q[ok, h, I50]) / mD)
                dem_rows.append(dict(fold=f, method=m, leads=lname, median_bias_rel=float(np.mean(np.concatenate(err))),
                                     cov_q90=float(np.mean(np.concatenate(c90))), cov_q99=float(np.mean(np.concatenate(c99))),
                                     upper_spread_rel=float(np.mean(np.concatenate(spr)))))
        per_fold_dem[f] = {m: dict(bias=(dstat[m][:, 1, I50] - D[tt + 1]) / mD,
                                   spread=(dstat[m][:, 1, I90] - dstat[m][:, 1, I50]) / mD,
                                   c90=(D[tt + 1] <= dstat[m][:, 1, I90]).astype(float)) for m in ("M5", "M6")}
        hours = ((tt + 1) % 96) // 4
        for m in ("M5", "M6"):
            for hr in range(24):
                k = hours == hr
                dem_rows.append(dict(fold=f, method=m, leads="lead1", hour=hr,
                                     median_bias_rel=float(per_fold_dem[f][m]["bias"][k].mean()),
                                     cov_q90=float(per_fold_dem[f][m]["c90"][k].mean()),
                                     upper_spread_rel=float(per_fold_dem[f][m]["spread"][k].mean())))
        # PV per window, site, target step (lead 1)
        pvb = {}
        for m in ("M5", "M6"):
            arr_b, arr_c, arr_day = [], [], []
            for w in W:
                p0 = w["p0"]
                ps = np.arange(p0 - 1, p0 + (t1 - t0) - 1)                    # origins targeting the window's 96 steps
                q = np.mean([np.stack([np.asarray(p[ppos[int(p_)]]) if int(p_) in ppos else np.full(p.shape[1:], np.nan)
                                       for p_ in ps]) for _, p in fc[m]], 0)      # (T, K, H, Q)
                y = pv[ps + 1]                                                   # (T, K) per kWp
                med = q[:, :, 1, I50]
                arr_b.append(med - y)
                arr_c.append((y >= q[:, :, 1, I10]).astype(float))
                arr_day.append((y > 0) | (med > 0))
            pvb[m] = (np.stack(arr_b), np.stack(arr_c), np.stack(arr_day))       # (Wn, T, K)
        day = pvb["M5"][2] | pvb["M6"][2]
        for m in ("M5", "M6"):
            b_, c_, _ = pvb[m]
            for k in range(b_.shape[-1]):
                dk = day[..., k]
                pv_rows.append(dict(fold=f, method=m, site=k, median_bias_kwh_per_kwp=float(np.nanmean(b_[..., k][dk])),
                                    cov_q10=float(np.nanmean(c_[..., k][dk])), n_day_steps=int(dk.sum())))
        # link: per-step logs at margin 0, seeds averaged
        s = pd.read_parquet(steps_path(FTR / f"f{f}" / "closed_loop_test.csv"),
                            columns=["method", "seed", "margin", "window", "step", "c_slo", "c_grid"])
        s = s[s.method.isin(["M5", "M6"]) & np.isclose(s.margin, 0.0)]
        piv = {m: s[s.method == m].groupby(["window", "step"])[["c_slo", "c_grid"]].mean() for m in ("M5", "M6")}
        dd = (piv["M6"] - piv["M5"]).reset_index()
        wins = [w["wid"] for w in W]
        dslo = dd.groupby("step").c_slo.mean().reindex(range(t1 - t0)).to_numpy()
        dspread = per_fold_dem[f]["M6"]["spread"] - per_fold_dem[f]["M5"]["spread"]
        per_fold_link_d[f] = np.stack([dspread, dslo], 1)                         # (T, 2), target-step aligned
        cg = dd.pivot(index="window", columns="step", values="c_grid").loc[wins].to_numpy()   # (Wn, T)
        dpv = ((pvb["M6"][0] - pvb["M5"][0]) * kwp[None, None, :] * cfg.dt_h).sum(-1)       # fleet kWh (Wn, T)
        dayany = day.any(-1)
        per_fold_link_p[f] = np.stack([np.where(dayany, dpv, np.nan), np.where(dayany, cg, np.nan)], -1).transpose(1, 0, 2)  # (T, Wn, 2)
    dem = pd.DataFrame(dem_rows)
    pvt = pd.DataFrame(pv_rows)
    # M6 - M5 differences with block-bootstrap CIs (pooled = mean of per-fold means, folds fixed)
    diffs = []
    for key in ("bias", "spread", "c90"):
        vals = [per_fold_dem[f]["M6"][key] - per_fold_dem[f]["M5"][key] for f in FOLDS]
        est = float(np.mean([v.mean() for v in vals]))
        bs = block_boot(vals, lambda r: np.mean([x.mean() for x in r]), rng)
        diffs.append(dict(quantity=f"demand lead-1 {key} (M6 - M5)", value=est, ci_lo=float(np.percentile(bs, 2.5)),
                          ci_hi=float(np.percentile(bs, 97.5))))
        for f, v in zip(FOLDS, vals):
            diffs.append(dict(quantity=f"demand lead-1 {key} (M6 - M5), fold {f}", value=float(v.mean())))
    for name, d, fn in (("Spearman: M6-M5 demand upper spread vs M6-M5 per-step c_slo (fold x step)", per_fold_link_d,
                         lambda r: spearman(np.concatenate([x[:, 0] for x in r]), np.concatenate([x[:, 1] for x in r]))),
                        ("Spearman: M6-M5 PV median bias (fleet kWh) vs M6-M5 per-step c_grid (fold x window x daytime step)",
                         per_fold_link_p,
                         lambda r: spearman(np.concatenate([x[..., 0].ravel() for x in r]), np.concatenate([x[..., 1].ravel() for x in r])))):
        vals = [d[f] for f in FOLDS]
        est = fn(vals)
        bs = block_boot(vals, fn, rng)
        link_rows.append(dict(quantity=name, value=est, ci_lo=float(np.nanpercentile(bs, 2.5)), ci_hi=float(np.nanpercentile(bs, 97.5))))
    dem.to_csv(OUTD / "demand.csv", index=False)
    pvt.to_csv(OUTD / "pv.csv", index=False)
    pd.DataFrame(diffs + link_rows).to_csv(OUTD / "link.csv", index=False)
    (OUTD / "meta.json").write_text(json.dumps(dict(criteria="", decision="",
                                                    folds=list(FOLDS), B=B, quantile_index=dict(q50=I50, q90=I90, q99=I99, q10=I10)), indent=1))
    pd.set_option("display.width", 250)
    print(dem[dem.hour.isna()].round(4).to_string())
    print(pvt.groupby(["method"])[["median_bias_kwh_per_kwp", "cov_q10"]].mean().round(4))
    print(pd.DataFrame(diffs + link_rows).round(4).to_string())


if __name__ == "__main__":
    main()
