"""(post hoc, review 11 Dec, comment E): work-based version of the primary endpoint.

Energy per 1000 work units served on time (reference replica-seconds), instead of per 1000 on-time requests, at the same
matched level sigma* (request compliance) and with the same interpolation and bootstrap as the primary analysis.
Within a step, the evaluation gives every request the step's mean work, so on-time work = sum_t compliant_t * D_t / R_t;
the measure therefore reweights steps by their mean request size (the request-level replay, s18, adds the request-size
effect within steps). Original 7-margin grid; seeds averaged per day as in the primary analysis.
Writes results_v2/paper/checks/work_measure.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at  # noqa: E402
from s2ft_analyze_perfold import B, FTR, frames, load, matched_level, tuned_margins  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_workload  # noqa: E402

FOLDS = (6, 4, 2)
KEYS = ["method", "margin", "seed", "window"]
OUTP = FTR.parent / "paper" / "checks" / "work_measure.json"


def with_work(csv, steps, wq):
    d = pd.read_csv(csv)
    d = d[d.method.isin(["M4", "M5", "M6", "M5m"])].copy()
    s = pd.read_parquet(steps, columns=KEYS + ["t", "compliant", "requests"])
    s = s[s.method.isin(["M4", "M5", "M6", "M5m"])].copy()
    s["ontime_work"] = s.compliant * wq[s.t.to_numpy()]
    s["work"] = s.requests * wq[s.t.to_numpy()]
    for x in (d, s):
        x["mg"] = x.margin.round(4)
    g = s.groupby(["method", "mg", "seed", "window"])[["ontime_work", "work"]].sum().reset_index()
    m = d.merge(g, on=["method", "mg", "seed", "window"], how="left", validate="1:1")
    # day 6: Acc-head seed 0 is Base (untrained checkpoint kept, results_v2/ft/f6/m5_identity.json); its lanes at
    # some margins were copied from Base without step logs -> take Base's step totals (energy asserted equal)
    miss = m.ontime_work.isna() & (m.method == "M5") & (m.seed == 0)
    if miss.any():
        b4 = m[m.method == "M4"].set_index(["mg", "window"])
        k = list(zip(m.loc[miss, "mg"], m.loc[miss, "window"]))
        assert np.allclose(b4.loc[k, "energy_kwh"].to_numpy(), m.loc[miss, "energy_kwh"].to_numpy())
        m.loc[miss, ["ontime_work", "work"]] = b4.loc[k, ["ontime_work", "work"]].to_numpy()
    assert m.ontime_work.notna().all(), csv
    return m


def main():
    wl = load_workload(Config())
    wq = (wl.D / wl.R).to_numpy()
    tm = tuned_margins()
    rng = np.random.default_rng(53)
    nW = 13
    W = {f: np.vstack([np.ones(nW), rng.multinomial(nW, np.ones(nW) / nW, size=B)]).astype(float) for f in FOLDS}
    M = np.vstack([np.ones(3), rng.multinomial(3, np.ones(3) / 3, size=B)]).astype(float)
    lv, fr = {}, {}
    out = {"levels": {}, "compare": {}, "work_share": {}}
    for f in FOLDS:
        lv[f] = matched_level(load(f), tm)
        p = FTR / f"f{f}"
        a = with_work(p / "closed_loop_test.csv", p / "closed_loop_test_steps.parquet", wq)
        b = with_work(p / "closed_loop_test_m5m.csv", p / "closed_loop_test_m5m_steps.parquet", wq)
        d = pd.concat([a[a.method.isin(["M4", "M5", "M6"])], b], ignore_index=True)
        wins = sorted(d.window.unique())
        fr[f] = {m: [x for x in (frames(d, wins, m, s) for s in sorted(d[d.method == m].seed.unique())) if x is not None]
                 for m in ("M4", "M5", "M6", "M5m")}
        out["levels"][f"day{f}"] = lv[f]
        for m in ("M4", "M5", "M6", "M5m"):
            x = d[d.method == m]
            out["work_share"][f"day{f}_{m}"] = dict(req_comp=float(x.compliant.sum() / x.requests.sum()),
                                                    work_comp=float(x.ontime_work.sum() / x.work.sum()))
    e = {m: np.stack([np.nanmean(np.stack([frontier_at(W[f], x, lv[f], "energy_kwh", "ontime_work", 1000) for x in fr[f][m]]), 0)
                      for f in FOLDS], 1) for m in ("M4", "M5", "M6", "M5m")}
    for a, b in (("M6", "M5"), ("M6", "M5m"), ("M6", "M4")):
        r = {}
        for i, f in enumerate(FOLDS):
            rel = 100 * (e[a][:, i] / e[b][:, i] - 1)
            bt = rel[1:][np.isfinite(rel[1:])]
            r[f"day{f}"] = dict(rel=float(rel[0]), ci=[float(q) for q in np.quantile(bt, [.025, .975])])
        pa, pb = (M * e[a]).sum(1) / M.sum(1), (M * e[b]).sum(1) / M.sum(1)
        rel = 100 * (pa / pb - 1)
        bt = rel[1:][np.isfinite(rel[1:])]
        r["pooled"] = dict(rel=float(rel[0]), ci=[float(q) for q in np.quantile(bt, [.025, .975])],
                           p=float(min(1, 2 * min((bt >= 0).mean(), (bt <= 0).mean()))))
        out["compare"][f"{a}-{b}"] = r
        print(a, b, json.dumps(r), flush=True)
    print(json.dumps(out["work_share"], indent=0))
    OUTP.write_text(json.dumps(out, indent=1))
    print("written", OUTP)


if __name__ == "__main__":
    main()
