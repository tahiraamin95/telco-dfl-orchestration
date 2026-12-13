"""(post hoc, review 11 Dec): PV forecasts without weather covariates (s17_pv_noweather.py, s2_run.py --nw).

The PV base model is refitted without covariates; the trained PV heads of Acc-head, matched Acc-head and DFL-head (seed 0)
are applied to it unchanged (demand forecasts unchanged). Closed loop M4, M5, M6, M5m, seed 0, margins
(-0.05, 0) (M5 also +0.1), all three days.
Reported:
  * SLO compliance and energy per 1000 compliant requests per method and margin, with and without weather (same margins,
    same lanes, seed 0), and the change from removing weather;
  * DFL-head against Acc-head, matched Acc-head and Base: at equal margin, and at the matched level sigma* where both
    curves bracket it (per day; pooled over days, then PV dates, B = 10,000);
  * the same contrasts with weather (seed 0, the same margins) for comparison.
Writes results_v2/paper/checks/noweather.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at, pooled  # noqa: E402
from s2ft_analyze_perfold import B, FTR, frames, load, matched_level, tuned_margins  # noqa: E402

FOLDS = (6, 4, 2)
METHODS = ("M4", "M5", "M6", "M5m")
OUTP = FTR.parent / "paper" / "checks" / "noweather.json"


def tests(f):
    p = FTR / f"f{f}"
    nw = pd.read_csv(p / "closed_loop_test_nw.csv")
    nw = nw[nw.seed == 0]
    base = pd.read_csv(p / "closed_loop_test.csv")
    m5m = pd.read_csv(p / "closed_loop_test_m5m.csv")
    w = pd.concat([base[base.method.isin(["M4", "M5", "M6"])], m5m], ignore_index=True)
    w = w[w.seed == 0]
    # with weather: only the margins of the no-weather grid
    keep = []
    for m in METHODS:
        mg = set(nw[nw.method == m].margin.round(4))
        keep.append(w[(w.method == m) & w.margin.round(4).isin(mg)])
    return nw, pd.concat(keep, ignore_index=True)


def main():
    tm = tuned_margins()
    rng = np.random.default_rng(52)
    nW = 13
    W = {f: np.vstack([np.ones(nW), rng.multinomial(nW, np.ones(nW) / nW, size=B)]).astype(float) for f in FOLDS}
    M = np.vstack([np.ones(3), rng.multinomial(3, np.ones(3) / 3, size=B)]).astype(float)
    out = dict(points=[], equal_margin={}, matched={})
    fr = {"nw": {}, "w": {}}
    lv = {}
    for f in FOLDS:
        lv[f] = matched_level(load(f), tm)
        nw, w = tests(f)
        wins = sorted(nw.window.unique())
        for tag, d in (("nw", nw), ("w", w)):
            fr[tag][f] = {m: frames(d, wins, m, 0) for m in METHODS}
            for m in METHODS:
                for x in fr[tag][f][m] or []:
                    out["points"].append(dict(day=f, weather=tag == "w", method=m, margin=float(round(x.margin.iloc[0], 4)),
                                              slo=float(100 * x.compliant.sum() / x.requests.sum()),
                                              e1000=float(1000 * x.energy_kwh.sum() / x.compliant.sum()),
                                              cost=float(x.cost.mean())))
    pts = pd.DataFrame(out["points"])
    print(pts.round(4).to_string(), flush=True)
    out["levels"] = {f"day{f}": 100 * lv[f] for f in FOLDS}

    def em(tag, a, b, mg):
        """equal margin: relative energy per 1000 compliant and SLO difference, per day + pooled."""
        r = {}
        ea, eb, ca, cb = [], [], [], []
        for f in FOLDS:
            xa = [x for x in fr[tag][f][a] if round(x.margin.iloc[0], 4) == mg]
            xb = [x for x in fr[tag][f][b] if round(x.margin.iloc[0], 4) == mg]
            if not xa or not xb:
                return None
            ea.append(pooled(W[f], xa[0], "energy_kwh", "compliant", 1000))
            eb.append(pooled(W[f], xb[0], "energy_kwh", "compliant", 1000))
            ca.append(pooled(W[f], xa[0], "compliant", "requests", 100))
            cb.append(pooled(W[f], xb[0], "compliant", "requests", 100))
            rel = 100 * (ea[-1] / eb[-1] - 1)
            r[f"day{f}"] = dict(dE=float(rel[0]), dE_ci=[float(q) for q in np.quantile(rel[1:], [.025, .975])],
                                dSLO_pp=float(ca[-1][0] - cb[-1][0]))
        ea, eb, ca, cb = (np.stack(z, 1) for z in (ea, eb, ca, cb))
        pa, pb = (M * ea).sum(1) / M.sum(1), (M * eb).sum(1) / M.sum(1)
        rel = 100 * (pa / pb - 1)
        dc = (M * (ca - cb)).sum(1) / M.sum(1)
        r["pooled"] = dict(dE=float(rel[0]), dE_ci=[float(q) for q in np.quantile(rel[1:], [.025, .975])],
                           p=float(min(1, 2 * min((rel[1:] >= 0).mean(), (rel[1:] <= 0).mean()))),
                           dSLO_pp=float(dc[0]), dSLO_ci=[float(q) for q in np.quantile(dc[1:], [.025, .975])])
        return r

    def matched(tag, a, b):
        r = {}
        e = {}
        for m in (a, b):
            e[m] = np.stack([frontier_at(W[f], fr[tag][f][m], lv[f], "energy_kwh", "compliant", 1000) for f in FOLDS], 1)
        for i, f in enumerate(FOLDS):
            rel = 100 * (e[a][:, i] / e[b][:, i] - 1)
            bt = rel[1:][np.isfinite(rel[1:])]
            r[f"day{f}"] = dict(dE=float(rel[0]), bracketed=float(np.isfinite(rel[1:]).mean()),
                                dE_ci=[float(q) for q in np.quantile(bt, [.025, .975])] if len(bt) else None)
        if all(np.isfinite(e[m][0]).all() for m in (a, b)):
            pa = np.nansum(M * e[a], 1) / M.sum(1)
            pb = np.nansum(M * e[b], 1) / M.sum(1)
            ok = np.isfinite(e[a]).all(1) & np.isfinite(e[b]).all(1)
            rel = 100 * (pa / pb - 1)
            bt = rel[1:][ok[1:]]
            r["pooled"] = dict(dE=float(rel[0]), bracketed=float(ok[1:].mean()),
                               dE_ci=[float(q) for q in np.quantile(bt, [.025, .975])],
                               p=float(min(1, 2 * min((bt >= 0).mean(), (bt <= 0).mean()))))
        return r

    for tag in ("nw", "w"):
        for a, b in (("M6", "M5"), ("M6", "M5m"), ("M6", "M4"), ("M5", "M4")):
            for mg in (-0.05, 0.0):
                r = em(tag, a, b, mg)
                if r:
                    out["equal_margin"][f"{tag}_{a}-{b}_{mg:+.2f}"] = r
                    print(tag, a, b, mg, {k: round(v["dE"], 3) for k, v in r.items()}, "pooled", r["pooled"], flush=True)
            out["matched"][f"{tag}_{a}-{b}"] = matched(tag, a, b)
            print(tag, a, b, "matched", out["matched"][f"{tag}_{a}-{b}"], flush=True)
    # effect of removing weather on each method (same margin): energy and SLO
    eff = {}
    for m in METHODS:
        for mg in sorted(pts[(pts.method == m)].margin.unique()):
            a = pts[(pts.method == m) & (pts.margin == mg) & ~pts.weather]
            b = pts[(pts.method == m) & (pts.margin == mg) & pts.weather]
            if len(a) == 3 and len(b) == 3:
                eff[f"{m}_{mg:+.2f}"] = dict(dSLO_pp=float((a.slo.to_numpy() - b.slo.to_numpy()).mean()),
                                             dE_pct=float(100 * (a.e1000.to_numpy() / b.e1000.to_numpy() - 1).mean()),
                                             dCost_pct=float(100 * (a.cost.to_numpy() / b.cost.to_numpy() - 1).mean()))
    out["weather_effect_mean_over_days"] = eff
    print(json.dumps(eff, indent=1), flush=True)
    OUTP.write_text(json.dumps(out, indent=1))
    print("written", OUTP)


if __name__ == "__main__":
    main()
