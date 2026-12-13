"""(post hoc, review 11 Dec): resampling sensitivity and per-seed effects of the primary comparison.

Energy per 1,000 on-time requests at the matched level (same interpolation as s2ft_analyze_perfold.py), pooled over
test days 6, 4, 2. Three bootstrap schemes, B = 10,000 each:
  A 'paper': days resampled, then PV dates resampled independently within each day (as in the paper)
  B 'crossed': days resampled, and ONE PV-date resample shared by all days (keeps the 13 shared PV dates together)
  C 'days fixed': the three days kept, one shared PV-date resample (uncertainty conditional on these workload days)
Per seed: the point estimate of DFL-head seed s against Acc-head seed s (and against Base), per day and pooled.
Run once per Acc-head variant: S2_M5_VARIANT unset (Acc-head fixed in advance) or =m5m (matched Acc-head).
Writes results_v2/paper/checks/resampling{,_m5m}.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_variant as MV  # noqa: E402
from s2_analyze import frontier_at  # noqa: E402
from s2ft_analyze_perfold import B, FTR, frames, load, matched_level, tuned_margins  # noqa: E402

FOLDS = (6, 4, 2)
OUTP = FTR.parent / "paper" / "checks" / f"resampling{MV.SFX}.json"


def curves(data, m):
    t = data["test"]
    wins = sorted(t.window.unique())
    return wins, [x for x in (frames(t, wins, m, s) for s in sorted(t[t.method == m].seed.unique())) if x is not None]


def est(W, fr, level):
    """seed-averaged energy at the level for each weight row of W."""
    return np.nanmean(np.stack([frontier_at(W, x, level, "energy_kwh", "compliant", 1000) for x in fr]), 0)


def main():
    tm = tuned_margins()
    rng = np.random.default_rng(50)
    data = {f: load(f) for f in FOLDS}
    lv = {f: matched_level(data[f], tm) for f in FOLDS}
    wins = {f: sorted(data[f]["test"].window.unique()) for f in FOLDS}
    assert all(wins[f] == wins[FOLDS[0]] for f in FOLDS), "the PV dates must be the same in every fold"
    nW = len(wins[FOLDS[0]])
    mult = lambda n: rng.multinomial(n, np.ones(n) / n, size=B).astype(float)
    W_shared = np.vstack([np.ones(nW), mult(nW)])
    W_indep = {f: np.vstack([np.ones(nW), mult(nW)]) for f in FOLDS}
    M_days = np.vstack([np.ones(len(FOLDS)), mult(len(FOLDS))])
    M_fixed = np.ones((B + 1, len(FOLDS)))
    schemes = {"A_paper": (W_indep, M_days), "B_crossed": ({f: W_shared for f in FOLDS}, M_days),
               "C_days_fixed": ({f: W_shared for f in FOLDS}, M_fixed)}
    out = dict(variant=MV.V or "original", folds=FOLDS, B=B, matched_levels=lv, schemes={}, per_seed={})
    fr = {f: {m: curves(data[f], m)[1] for m in ("M4", "M5", "M6")} for f in FOLDS}
    for name, (W, M) in schemes.items():
        e = {m: np.stack([est(W[f], fr[f][m], lv[f]) for f in FOLDS], 1) for m in ("M4", "M5", "M6")}   # (B+1, F)
        pool = {m: (M * e[m]).sum(1) / M.sum(1) for m in e}
        res = {}
        for a, b in (("M6", "M5"), ("M6", "M4")):
            rel = 100 * (pool[a] / pool[b] - 1)
            bt = rel[1:][np.isfinite(rel[1:])]
            res[f"{a}-{b}"] = dict(rel=float(rel[0]), ci_lo=float(np.quantile(bt, .025)), ci_hi=float(np.quantile(bt, .975)),
                                   p=float(min(1, 2 * min((bt >= 0).mean(), (bt <= 0).mean()))), share_valid=float(len(bt) / B))
        out["schemes"][name] = res
        print(name, {k: (round(v["rel"], 3), round(v["ci_lo"], 3), round(v["ci_hi"], 3), round(v["p"], 3)) for k, v in res.items()}, flush=True)
    one = np.ones((1, nW))
    for s in (0, 1):
        r, vs = {}, {}
        cmp_ = lambda v: {"M6-M5": 100 * (v["M6"] / v["M5"] - 1), "M6-M4": 100 * (v["M6"] / v["M4"] - 1),
                          "M5-M4": 100 * (v["M5"] / v["M4"] - 1)}
        for f in FOLDS:
            t = data[f]["test"]
            x = {m: frames(t, wins[f], m, s if m != "M4" else 0) for m in ("M4", "M5", "M6")}   # Base has one seed
            vs[f] = {m: float(frontier_at(one, x[m], lv[f], "energy_kwh", "compliant", 1000)[0]) for m in x}
            r[f"day{f}"] = cmp_(vs[f])
        r["pooled"] = cmp_({m: float(np.mean([vs[f][m] for f in FOLDS])) for m in ("M4", "M5", "M6")})
        out["per_seed"][f"seed{s}"] = r
        print(f"seed {s}", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r.items()}, flush=True)
    OUTP.parent.mkdir(parents=True, exist_ok=True)
    OUTP.write_text(json.dumps(out, indent=1))
    print("written", OUTP)


if __name__ == "__main__":
    main()
