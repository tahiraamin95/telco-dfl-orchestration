"""(post hoc, review 11 Dec): analysis of the extra runs of extra_chain.sh.

  fcgrid (comment 7): Persistence (M1) and Zero-shot (M3) at margins -0.05, 0 (original) and +0.05, against Base,
          the matched Acc-head and DFL-head at sigma* (same interpolation, per day and pooled over days then PV dates).
  sizing (comment 1): day 2 with fleet / request / PV sizing that excludes day 2 (train_days 0, 1, 3).
  sens_* (comment 9): day 2 with SLO penalty x2, idle power x0.5 (full load unchanged), capacity headroom 1.2.
          For sizing and sens_*, sigma* is not defined (no validation run): methods are compared at the SLO compliance
          of Base at margin 0 in the same run, with the same seed-0 comparison on the original runs as reference.
Writes results_v2/paper/checks/extra_runs.json (parts whose inputs are missing are skipped).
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
OUTP = FTR.parent / "paper" / "checks" / "extra_runs.json"
nW = 13
SIGMA = {6: 0.993655, 4: 0.990971, 2: 0.993606}   # sigma* per day (noweather.json levels)


def boot(rng, n=nW):
    return np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=B)]).astype(float)


def rel_ci(ea, eb):
    rel = 100 * (ea / eb - 1)
    bt = rel[1:][np.isfinite(rel[1:])]
    if not len(bt) or not np.isfinite(rel[0]):
        return dict(rel=float(rel[0]), ci=None, bracketed=float(np.isfinite(rel[1:]).mean()))
    return dict(rel=float(rel[0]), ci=[float(q) for q in np.quantile(bt, [.025, .975])],
                p=float(min(1, 2 * min((bt >= 0).mean(), (bt <= 0).mean()))), bracketed=float(np.isfinite(rel[1:]).mean()))


def fcgrid(rng, out):
    tm = tuned_margins()
    W = {f: boot(rng) for f in FOLDS}
    M = np.vstack([np.ones(3), rng.multinomial(3, np.ones(3) / 3, size=B)]).astype(float)
    e, slo0 = {}, {}
    for f in FOLDS:
        p = FTR / f"f{f}"
        if not (p / "closed_loop_test_fcgrid.csv").exists():
            return
        lv = matched_level(load(f), tm)
        base = pd.read_csv(p / "closed_loop_test.csv")
        m5m = pd.read_csv(p / "closed_loop_test_m5m.csv")
        new = pd.read_csv(p / "closed_loop_test_fcgrid.csv")
        if (p / "closed_loop_test_fcgrid2.csv").exists():
            new = pd.concat([new, pd.read_csv(p / "closed_loop_test_fcgrid2.csv")], ignore_index=True)
        d = pd.concat([base, m5m, new], ignore_index=True)
        wins = sorted(base.window.unique())
        for m in ("M1", "M3", "M4", "M5m", "M6"):
            fr = [x for x in (frames(d, wins, m, s) for s in sorted(d[d.method == m].seed.unique())) if x is not None]
            e.setdefault(m, []).append(np.nanmean(np.stack([frontier_at(W[f], x, lv, "energy_kwh", "compliant", 1000) for x in fr]), 0))
            if m in ("M1", "M3"):
                slo0[f"day{f}_{m}"] = {float(round(x.margin.iloc[0], 3)): float(100 * x.compliant.sum() / x.requests.sum()) for x in fr[0]}
    e = {m: np.stack(v, 1) for m, v in e.items()}
    res = {}
    for a, b in (("M1", "M4"), ("M3", "M4"), ("M3", "M1"), ("M6", "M3"), ("M5m", "M3")):
        r = {f"day{f}": rel_ci(e[a][:, i], e[b][:, i]) for i, f in enumerate(FOLDS)}
        pa, pb = (M * e[a]).sum(1) / M.sum(1), (M * e[b]).sum(1) / M.sum(1)
        r["pooled"] = rel_ci(pa, pb)
        res[f"{a}-{b}"] = r
        print("fcgrid", a, b, {k: (round(v["rel"], 3), v["ci"] and [round(c, 3) for c in v["ci"]]) for k, v in r.items()}, flush=True)
    out["fcgrid"] = dict(compare=res, slo_by_margin=slo0,
                         energy_pooled={m: float(((M * e[m]).sum(1) / M.sum(1))[0]) for m in e})


def variant(rng, out, tag, f=2, with_m7=False):
    p = FTR / f"f{f}"
    if not (p / f"closed_loop_test_{tag}.csv").exists():
        return
    W = boot(rng)
    res = {}
    for name, d in (("variant", pd.read_csv(p / f"closed_loop_test_{tag}.csv")),
                    ("original", pd.concat([pd.read_csv(p / "closed_loop_test.csv"), pd.read_csv(p / "closed_loop_test_m5m.csv")],
                                           ignore_index=True))):
        d = d[d.seed == 0]
        d = pd.concat([d[(d.method == m) & d.margin.round(4).isin(g)] for m, g in
                       (("M4", (0.0,)), ("M5", (0.0, 0.1)), ("M6", (-0.05, 0.0)), ("M5m", (-0.05, 0.0)), ("M7", (-0.1, -0.05)))])
        wins = sorted(d.window.unique())
        b0 = d[(d.method == "M4") & (d.margin.round(4) == 0.0)]
        lv = float(b0.compliant.sum() / b0.requests.sum())
        fr = {m: frames(d, wins, m, 0) for m in ("M5", "M6", "M5m")}
        m7 = frames(d, wins, "M7", 0) if with_m7 else None
        # compare at sigma* of the day (fixed on validation) when every method brackets it, else at Base margin 0
        sig = SIGMA[f]
        rng_ok = all(min(x.compliant.sum() / x.requests.sum() for x in fr[m]) <= sig <=
                     max(x.compliant.sum() / x.requests.sum() for x in fr[m]) for m in fr)
        if rng_ok:
            lv = sig
        if m7:
            fr["M7"] = m7
        e = {m: frontier_at(W, fr[m], lv, "energy_kwh", "compliant", 1000) for m in fr}
        b0w = b0.set_index("window").reindex(wins)
        e["M4"] = 1000 * (W @ b0w.energy_kwh.to_numpy()) / (W @ b0w.compliant.to_numpy())   # Base at its own level
        r = dict(level=100 * lv, at_sigma=bool(rng_ok), energy={m: float(e[m][0]) for m in e})
        for a, b in (("M6", "M5"), ("M6", "M5m"), ("M6", "M4")) + ((("M7", "M6"),) if "M7" in e else ()):
            r[f"{a}-{b}"] = rel_ci(e[a], e[b])
        r["slo"] = {f"{m}_{float(round(x.margin.iloc[0], 3)):+.2f}": float(100 * x.compliant.sum() / x.requests.sum())
                    for m in fr for x in fr[m]}
        r["slo"]["M4_+0.00"] = 100 * lv
        res[name] = r
        print(tag, name, round(100 * lv, 3), {k: (round(v["rel"], 3), v["ci"] and [round(c, 3) for c in v["ci"]])
                                              for k, v in r.items() if "-" in k}, flush=True)
    res["energy_change_pct"] = {m: 100 * (res["variant"]["energy"][m] / res["original"]["energy"][m] - 1) for m in res["variant"]["energy"]}
    out[tag] = res


def main():
    rng = np.random.default_rng(54)
    out = {}
    fcgrid(rng, out)
    for tag in ("sizing", "sens_cu2", "sens_idle05", "sens_head12", "sens_speed08"):
        variant(rng, out, tag)
    for tag in ("sens_scen32", "sens_rho08"):            # review A: DFL+CVaR included (seed 0, margins -0.1, -0.05)
        variant(rng, out, tag, with_m7=True)
    OUTP.write_text(json.dumps(out, indent=1))
    print("written", OUTP, list(out))


if __name__ == "__main__":
    main()
