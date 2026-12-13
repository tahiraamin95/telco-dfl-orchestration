"""(post hoc, review 11 Dec): check of the equal-SLO interpolation with two added margins (-0.025, +0.05).

1. Direct check: for every day, method and seed, the energy measured at an added margin is compared with the energy
   that the original 7-margin curve interpolates at the SLO compliance that run reached (same windows, point values).
2. Dense-grid estimate: the primary comparison recomputed on the 9-margin grid, per day and pooled
   (days, then PV dates within days, B = 10,000), against Acc-head and against the matched Acc-head.
Inputs: closed_loop_test.csv + closed_loop_test_dense.csv; closed_loop_test_m5m.csv + closed_loop_test_m5m_dense.csv.
3. Perfect forecasts through the shared planner (PF, margins -0.1, -0.05, 0) against Base at the matched level.
Writes results_v2/paper/checks/dense_grid.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at  # noqa: E402
from s2ft_analyze_perfold import B, FTR, frames, load, matched_level, tuned_margins  # noqa: E402

FOLDS = (6, 4, 2)
ADDED = (-0.025, 0.05)
OUTP = FTR.parent / "paper" / "checks" / "dense_grid.json"


def tests(f):
    p = FTR / f"f{f}"
    base = pd.read_csv(p / "closed_loop_test.csv")
    base = base[base.method.isin(["M4", "M5", "M6"])]
    m5m = pd.read_csv(p / "closed_loop_test_m5m.csv")
    dense = pd.read_csv(p / "closed_loop_test_dense.csv")          # combined run: M4-M6, M5m (added margins) and PF
    pf = dense[dense.method == "PF"]
    orig = pd.concat([base, m5m], ignore_index=True)
    full = pd.concat([orig, dense[dense.method != "PF"]], ignore_index=True)
    return orig, full, pf


def main():
    tm = tuned_margins()
    rng = np.random.default_rng(51)
    out = dict(added_margins=ADDED, direct=[], dense={})
    lv, fr_full, fr_pf = {}, {}, {}
    for f in FOLDS:
        lv[f] = matched_level(load(f), tm)
        orig, full, pf = tests(f)
        fr_pf[f] = [x for x in (frames(pf, sorted(pf.window.unique()), 'PF', 0),) if x is not None]
        wins = sorted(orig.window.unique())
        one = np.ones((1, len(wins)))
        for m in ("M4", "M5", "M6", "M5m"):
            for s in sorted(full[full.method == m].seed.unique()):
                fo = frames(orig, wins, m, s)
                for mg in ADDED:
                    x = full[(full.method == m) & (full.seed == s) & (full.margin.round(4) == mg)].set_index("window").reindex(wins)
                    if x.requests.isna().any():
                        continue
                    sig = float(x.compliant.sum() / x.requests.sum())
                    e_obs = float(1000 * x.energy_kwh.sum() / x.compliant.sum())
                    e_int = float(frontier_at(one, fo, sig, "energy_kwh", "compliant", 1000)[0])
                    out["direct"].append(dict(day=f, method=m, seed=int(s), margin=mg, slo=sig, measured=e_obs,
                                              interpolated=e_int, err_pct=100 * (e_int / e_obs - 1)))
        fr_full[f] = {m: [x for x in (frames(full, wins, m, s) for s in sorted(full[full.method == m].seed.unique()))
                          if x is not None] for m in ("M4", "M5", "M6", "M5m")}
    d = pd.DataFrame(out["direct"])
    print(d.round(4).to_string(), flush=True)
    out["direct_summary"] = dict(n=len(d), mean_abs_err_pct=float(d.err_pct.abs().mean()),
                                 max_abs_err_pct=float(d.err_pct.abs().max()),
                                 mean_abs_err_pct_m0025=float(d[d.margin == -0.025].err_pct.abs().mean()),
                                 max_abs_err_pct_m0025=float(d[d.margin == -0.025].err_pct.abs().max()))
    print(out["direct_summary"], flush=True)
    nW = 13
    W = {f: np.vstack([np.ones(nW), rng.multinomial(nW, np.ones(nW) / nW, size=B)]).astype(float) for f in FOLDS}
    M = np.vstack([np.ones(3), rng.multinomial(3, np.ones(3) / 3, size=B)]).astype(float)
    e = {m: np.stack([np.nanmean(np.stack([frontier_at(W[f], x, lv[f], "energy_kwh", "compliant", 1000)
                                           for x in fr_full[f][m]]), 0) for f in FOLDS], 1) for m in ("M4", "M5", "M6", "M5m")}
    # PF reaches at most ~99.2-99.3 % at margin 0: compare PF with Base at min(sigma*, highest PF level) per day
    lvpf = {f: min(lv[f], max(float(x.compliant.sum() / x.requests.sum()) for x in fr_pf[f][0]) - 1e-6) for f in FOLDS}
    out["pf_level"] = {f"day{f}": lvpf[f] for f in FOLDS}
    e["PF"] = np.stack([frontier_at(W[f], fr_pf[f][0], lvpf[f], "energy_kwh", "compliant", 1000) for f in FOLDS], 1)
    e["M4pf"] = np.stack([np.nanmean(np.stack([frontier_at(W[f], x, lvpf[f], "energy_kwh", "compliant", 1000)
                                               for x in fr_full[f]["M4"]]), 0) for f in FOLDS], 1)
    out["pf_slo_by_margin"] = {f"day{f}": {float(round(x.margin.iloc[0], 4)): float(x.compliant.sum() / x.requests.sum())
                                         for x in fr_pf[f][0]} for f in FOLDS}
    print("PF SLO by margin", out["pf_slo_by_margin"], flush=True)
    for a, b in (("M6", "M5"), ("M6", "M5m"), ("M6", "M4"), ("PF", "M4pf")):
        r = {}
        for i, f in enumerate(FOLDS):
            rel = 100 * (e[a][:, i] / e[b][:, i] - 1)
            bt = rel[1:][np.isfinite(rel[1:])]
            if not len(bt):
                bt = np.array([np.nan])
            r[f"day{f}"] = dict(rel=float(rel[0]), ci_lo=float(np.quantile(bt, .025)), ci_hi=float(np.quantile(bt, .975)))
        pa, pb = (M * e[a]).sum(1) / M.sum(1), (M * e[b]).sum(1) / M.sum(1)
        rel = 100 * (pa / pb - 1)
        bt = rel[1:][np.isfinite(rel[1:])]
        r["pooled"] = dict(rel=float(rel[0]), ci_lo=float(np.quantile(bt, .025)), ci_hi=float(np.quantile(bt, .975)),
                           p=float(min(1, 2 * min((bt >= 0).mean(), (bt <= 0).mean()))))
        out["dense"][f"{a}-{b}"] = r
        print(a, b, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r.items()}, flush=True)
    OUTP.write_text(json.dumps(out, indent=1))
    print("written", OUTP)


if __name__ == "__main__":
    main()
