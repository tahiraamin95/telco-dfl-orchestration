"""(POST HOC, descriptive): daytime (PV > 0) vs night-time (PV = 0) split of grid energy, total energy, SLO compliance
and total cost, from the per-step logs (closed_loop_test_steps.parquet; ). Requested after the Step 3 results were read;
not fixed in advance; no Holm family; no claim about the primary.

A step is 'day' if the PV available over all sites in that step (pv_avail_kwh, the window's PV date) is > 0, else 'night';
the split is the same for every method in a window (paired). Per window and part: grid kWh, total facility kWh, cost
(c_energy + c_grid + c_slo + c_start) summed over the part's steps; SLO = compliant / requests over the part's steps.
Seeds averaged (sums averaged over seeds). Levels are means per window (SLO: ratio of pooled sums) over the windows of the
folds in scope; pooled = all windows of the folds in scope, folds fixed. CIs: window-block bootstrap within fold
(B = 10,000, seed 0), same resample for every method (paired). p = two-sided bootstrap sign p.

Comparisons: M6 - M5 at each common test margin (equal-margin, descriptive as ); M4 - M0 at the pilot-validation-tuned
margins (M0 0.1, M4 0.0). Fold-6 M5 seed 0 at margins < 0 is not recomputed; those rows
are taken from M4 seed 0, after checking that M5 seed 0 equals M4 seed 0 step by step where both were logged.
A (method, fold) is used only if every window x step of every seed is logged; folds without complete per-step logs are listed
as missing (steps backfill pending), never filled in.
  python scripts/v2/s3_daynight.py
Writes results_v2/ft/posthoc_daynight/{levels,comparisons,coverage}.csv and meta.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_eval import steps_path  # noqa: E402
from s2ft_analyze import FTR as FT  # noqa: E402 (results_v2/ft)
from s2_run import tuned_margins  # noqa: E402

OUTD = FT / "posthoc_daynight"
FOLDS = (6, 4, 2)
B = 10_000
LABEL = "POST HOC: day (PV > 0) / night (PV = 0) split; descriptive; equal margin (M6-M5) or tuned margin (M4-M0)"
KEYS = ("grid_kwh", "energy_kwh", "cost", "compliant", "requests")
MARGINS = (-0.3, -0.2, -0.1, -0.05, 0.0, 0.1, 0.2)


def load(f):
    s = pd.read_parquet(steps_path(FT / f"f{f}" / "closed_loop_test.csv"))
    s = s[s.method.isin(["M0", "M4", "M5", "M6"])].copy()
    s["cost"] = s.c_energy + s.c_grid + s.c_slo + s.c_start
    s["margin"] = s.margin.round(4)
    return s


def per_window(s, m, mg, wins, T, day):
    """-> {key: (W, 2) array [day, night]} seeds averaged, or None if any seed is incomplete."""
    x = s[(s.method == m) & (s.margin == round(mg, 4))]
    seeds = sorted(x.seed.unique())
    if not seeds:
        return None, 0
    out = []
    for sd in seeds:
        y = x[x.seed == sd]
        if len(y) != len(wins) * T:
            return None, len(seeds)
        r = {}
        for k in KEYS:
            P = y.pivot(index="window", columns="step", values=k).loc[wins].to_numpy()
            r[k] = np.stack([(P * day).sum(1), (P * ~day).sum(1)], 1)
        out.append(r)
    return {k: np.mean([o[k] for o in out], 0) for k in KEYS}, len(seeds)


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    tm = tuned_margins()
    rng = np.random.default_rng(0)
    data, Wts, cov, checks = {}, {}, [], {}
    for f in FOLDS:
        s = load(f)
        T = int(s.step.max()) + 1
        ref = s[s.method == s.method.iloc[0]]
        wins = sorted(s.window.unique())
        pv = s.groupby(["window", "step"]).pv_avail_kwh.agg(["min", "max"])
        assert np.allclose(pv["min"], pv["max"]), "PV availability differs across lanes of a window"
        day = pv["max"].unstack().loc[wins].to_numpy() > 0
        # substitution check (fold 6): M5 seed 0 == M4 seed 0 where both are logged
        if f == 6:
            a = s[(s.method == "M5") & (s.seed == 0)].set_index(["margin", "window", "step"])[list(KEYS)]
            b = s[(s.method == "M4") & (s.seed == 0)].set_index(["margin", "window", "step"])[list(KEYS)]
            j = a.join(b, rsuffix="_m4", how="inner")
            checks["f6_M5s0_eq_M4s0_max_abs_diff"] = float(max((j[k] - j[k + "_m4"]).abs().max() for k in KEYS))
            checks["f6_M5s0_eq_M4s0_rows_compared"] = int(len(j))
            have = set(s[(s.method == "M5") & (s.seed == 0)].margin)
            sub = s[(s.method == "M4") & (s.seed == 0) & ~s.margin.isin(have)].assign(method="M5")
            s = pd.concat([s, sub], ignore_index=True)
            checks["f6_M5s0_margins_taken_from_M4s0"] = sorted(float(x) for x in sub.margin.unique())
        Wts[f] = np.vstack([np.ones(len(wins)), rng.multinomial(len(wins), np.ones(len(wins)) / len(wins), size=B)])
        cfgs = [(m, mg) for m in ("M5", "M6") for mg in MARGINS] + [("M0", tm[("M0", 0)]), ("M4", tm[("M4", 0)])]
        for m, mg in cfgs:
            r, ns = per_window(s, m, mg, wins, T, day)
            cov.append(dict(fold=f, method=m, margin=mg, n_seeds=ns, complete=r is not None, day_steps_per_window=float(day.sum(1).mean())))
            if r is not None:
                data[(f, m, mg)] = r
        del ref
    cov = pd.DataFrame(cov)
    cov.to_csv(OUTD / "coverage.csv", index=False)

    def stat(fl, m, mg):
        """-> {metric: (B+1, 2)} pooled over folds fl (folds fixed, windows resampled within fold)."""
        num = {k: 0 for k in KEYS}
        n = 0
        for f in fl:
            W = Wts[f]
            for k in KEYS:
                num[k] = num[k] + W @ data[(f, m, mg)][k]
            n = n + W.sum(1, keepdims=True)
        return {"grid_kwh": num["grid_kwh"] / n, "energy_kwh": num["energy_kwh"] / n, "cost": num["cost"] / n,
                "slo": num["compliant"] / num["requests"]}

    scopes = {f"fold_{f}": [f] for f in FOLDS}
    scopes["pooled_6_4_2"] = list(FOLDS)
    pairs = [("M6", "M5", mg, mg) for mg in MARGINS] + [("M4", "M0", tm[("M4", 0)], tm[("M0", 0)])]
    lv, cm = [], []
    for sc, fl in scopes.items():
        done = set()
        for a, b, ma, mb in pairs:
            ok = all((f, a, ma) in data and (f, b, mb) in data for f in fl)
            for m, mg in ((a, ma), (b, mb)):
                if (m, mg) in done:
                    continue
                done.add((m, mg))
                if not all((f, m, mg) in data for f in fl):
                    continue
                st = stat(fl, m, mg)
                for k, v in st.items():
                    for i, part in enumerate(("day", "night")):
                        lv.append(dict(label=LABEL, scope=sc, method=m, margin=mg, part=part, metric=k, value=float(v[0, i]),
                                       ci_lo=float(np.percentile(v[1:, i], 2.5)), ci_hi=float(np.percentile(v[1:, i], 97.5))))
            if not ok:
                cm.append(dict(label=LABEL, scope=sc, comparison=f"{a}-{b}", margin_a=ma, margin_b=mb, estimable=False,
                               note="per-step logs incomplete for a fold in scope (backfill pending)"))
                continue
            sa, sb = stat(fl, a, ma), stat(fl, b, mb)
            for k in sa:
                for i, part in enumerate(("day", "night")):
                    d = sa[k][:, i] - sb[k][:, i]
                    base = sb[k][0, i]
                    cm.append(dict(label=LABEL, scope=sc, comparison=f"{a}-{b}", margin_a=ma, margin_b=mb, part=part, metric=k,
                                   value_a=float(sa[k][0, i]), value_b=float(base), diff=float(d[0]),
                                   rel=float(d[0] / base) if base else np.nan,
                                   ci_lo=float(np.percentile(d[1:], 2.5)), ci_hi=float(np.percentile(d[1:], 97.5)),
                                   p=float(min(1.0, 2 * min((d[1:] <= 0).mean(), (d[1:] >= 0).mean()))), estimable=True))
    pd.DataFrame(lv).to_csv(OUTD / "levels.csv", index=False)
    cm = pd.DataFrame(cm)
    cm.to_csv(OUTD / "comparisons.csv", index=False)
    (OUTD / "meta.json").write_text(json.dumps(dict(
        decision="", label=LABEL, folds=list(FOLDS), B=B, day_definition="pv_avail_kwh summed over sites > 0 in the step",
        tuned_margins={"M0": tm[("M0", 0)], "M4": tm[("M4", 0)]}, checks=checks,
        inputs="results_v2/ft/f{6,4,2}/closed_loop_test_steps.parquet (existing results only; no new runs)",
        inference="descriptive; no Holm family; no claim about the primary"), indent=1))
    pd.set_option("display.width", 250)
    print(json.dumps(checks))
    print(cov[~cov.complete].to_string())
    e = cm[cm.estimable == True]  # noqa: E712
    print(e[["scope", "comparison", "margin_a", "part", "metric", "value_a", "value_b", "rel", "ci_lo", "ci_hi", "p"]].round(5).to_string())


if __name__ == "__main__":
    main()
