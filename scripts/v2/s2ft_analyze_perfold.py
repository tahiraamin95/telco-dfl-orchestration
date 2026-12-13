"""Fast-track analysis: Step 2 pilot (fold 6), Step 3 (folds 6, 4, 2 pooled) and reduced Step 5.
Criteria: step2_solar_first.json.

  * iso-SLO primary endpoint (kWh per 1,000 SLO-compliant requests) of M4-M7: linear interpolation along each
    method's margin frontier {0, 0.1, 0.2} at the fold's matched level (tuned M4 at the pilot margin, compliance on the
    fold's validation day) and at 99.0 % / 99.5 %; seeds averaged.
  * pilot: block bootstrap over the 13 weeks; pooled: hierarchical bootstrap (folds with replacement, then weeks
    within fold; one week draw per fold and replicate), 10,000 resamples; 95 % CIs; Holm over secondary comparisons.
  * Step 5 (reduced): iso-SLO frontier figure, savings breakdown M4 -> M5 -> M6 -> OR, accuracy-vs-decision ranking.
  * solar-first check and solar / grid shares per method.
Writes results_v2/ft/analysis/{results.json, iso_slo.csv, comparisons.csv, savings_breakdown.csv,
accuracy_vs_decision.csv, tuned_table.csv, solar_first.csv} and results_v2/figures/ft_{frontier,accuracy_vs_decision}.png.
Usage: s2ft_analyze.py [folds, default: every fold with test results]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC, OUT  # noqa: E402
import m5_variant as MV  # noqa: E402
from s2_analyze import SECONDARY, frontier_at, pooled, solar_first_report  # noqa: E402

FTR = OUT / "ft"
AN = FTR / ("analysis" + MV.SFX)
FT = OUT / "forecasts" / "ft"
B = 10_000
HEADS = ("M4", "M5", "M6", "M7")
ORIG_GRID = (0.0, 0.1, 0.2)                     # fixed in advance test grid; extended by step3_margin_extension.json
LEVELS = {"matched": None, "99.0": 0.990, "99.5": 0.995}
FINE = (-0.05,)                                 # (step3_margin_refinement.json): added to the M4-M6 test grid
fmt_m = lambda mg: f"{mg:+.1f}" if abs(mg * 10 - round(mg * 10)) < 1e-9 else f"{mg:+.2f}"   # -0.05 -> '-0.05' (no label clash)


def load(f):
    d = {}
    for k in ("val", "test"):
        p = FTR / f"f{f}" / f"closed_loop_{k}.csv"
        if p.exists():
            x = MV.read_csv(p)
            x["ttft_"] = x["ttft_p99_mean"] * x["requests"]
            d[k] = x
    p = FTR / f"f{f}" / "oracle_test.csv"
    if p.exists():
        x = pd.read_csv(p)
        x["ttft_"] = x["ttft_p99_mean"] * x["requests"]
        d["oracle"] = x
    paired_check(d, f)
    return d


def paired_check(d, f):
    """Paired design guard: within a fold, every test lane (all methods, seeds, margins) and the oracle must
    cover the same windows with the same number of planning steps per window; validation lanes likewise among
    themselves. Raises on any mismatch so a broken pairing can never reach the bootstrap."""
    for grp in (("test", "oracle"), ("val",)):
        parts = [d[k].assign(_src=k) for k in grp if k in d]
        if not parts:
            continue
        x = pd.concat(parts, ignore_index=True)
        x["_lane"] = x["_src"] + ":" + x.get("method", "OR").astype(str) + ":" + x.get("seed", 0).astype(str) + ":" +\
            x.get("margin", 0).astype(str) + ":" + x.get("cvar", 0).astype(str)
        st = x.groupby("window")["steps"].nunique()
        assert (st == 1).all(), f"fold {f} {grp}: step counts differ between lanes in windows {list(st[st > 1].index)}"
        wins = x.groupby("_lane")["window"].apply(lambda s: tuple(sorted(s)))
        assert wins.nunique() == 1, f"fold {f} {grp}: lanes cover different window sets: {wins.value_counts().to_dict()}"
        log_pair = f"fold {f} {'/'.join(grp)}: paired OK - {len(wins)} lanes x {len(wins.iloc[0])} windows x {int(x.steps.iloc[0])} steps"
        print(log_pair, flush=True)


def tuned_margins():
    v = MV.read_csv(FTR / "f6" / "closed_loop_val.csv")
    g = v.groupby(["method", "seed", "margin"]).cost.mean().reset_index()
    return {(m, int(s)): float(d.sort_values(["cost", "margin"]).iloc[0].margin) for (m, s), d in g.groupby(["method", "seed"])}


def matched_level(data, tm):
    v = data["val"]
    v4 = v[(v.method == "M4") & (v.margin.round(4) == round(tm[("M4", 0)], 4))]
    return float(v4.compliant.sum() / v4.requests.sum())


def frames(test, wins, method, seed):
    out = []
    t = test[(test.method == method) & (test.seed == seed)]
    for mg in sorted(t.margin.unique()):
        f = t[t.margin == mg].set_index("window").reindex(wins)
        if f.requests.isna().any():
            return None
        out.append(f.reset_index())
    return out if len(out) >= 2 else None


def at_margin(df, wins, method, seed, margin):
    f = df[(df.method == method) & (df.seed == seed) & (df.margin.round(4) == round(margin, 4))]
    f = f.set_index("window").reindex(wins)
    return None if f.requests.isna().any() else f.reset_index()


def per_fold_estimates(f, data, tm, Wf):
    """dict key -> (B+1,) array for one fold. Keys: (method, level, metric) for M4-M7 iso-SLO; (method, 'tuned',
    metric) for M0-M3, OR and M4-M7 at the tuned margin."""
    test = data["test"]
    wins = sorted(test.window.unique())
    lv = dict(LEVELS, matched=matched_level(data, tm))
    seeds = {m: sorted(test[test.method == m].seed.unique()) for m in test.method.unique()}
    est, lc = {}, {}
    metrics = {"endpoint": ("energy_kwh", "compliant", 1000), "slo": ("compliant", "requests", 1), **SECONDARY}
    for m in HEADS:
        fr = [frames(test, wins, m, s) for s in seeds.get(m, [])]
        fr = [x for x in fr if x is not None]
        if not fr:
            continue
        for ln, level in lv.items():
            for k, (num, den, sc) in metrics.items():
                if k == "slo":
                    continue
                est[(m, ln, k)] = np.nanmean(np.stack([frontier_at(Wf, x, level, num, den, sc) for x in fr]), 0)\
                    if len(fr) > 1 else frontier_at(Wf, fr[0], level, num, den, sc)
    for m in sorted(test.method.unique()):
        for s in seeds[m]:
            mg = tm.get((m, int(s)), tm.get((m, 0)))          # validation-tuned only: no default margin
            if mg is None:
                continue
            x = at_margin(test, wins, m, s, mg)
            if x is None:
                continue
            for k, (num, den, sc) in metrics.items():
                v = pooled(Wf, x, num, den, sc)
                key = (m, "tuned", k)
                est[key] = est.get(key, 0) + v / len(seeds[m])
    # sensitivity analyses. (a) equal margin (descriptive): every head method at every test margin, seeds averaged
    for m in HEADS:
        for mg in sorted(test[test.method == m].margin.round(4).unique()):
            xs = [at_margin(test, wins, m, s, mg) for s in seeds.get(m, [])]
            xs = [x for x in xs if x is not None]
            if not xs:
                continue
            for k, (num, den, sc) in metrics.items():
                est[(m, f"margin {fmt_m(mg)}", k)] = np.mean([pooled(Wf, x, num, den, sc) for x in xs], 0)
    # (b) lowest common level on the ORIGINAL grid {0, 0.1, 0.2} (post hoc): lowest SLO inside both methods' frontiers
    orig = test[test.margin.round(4).isin([round(x, 4) for x in ORIG_GRID]) | ~test.method.isin(HEADS)]
    c0 = lambda f_: pooled(Wf[:1], f_, "compliant", "requests", 1)[0]
    for a, b in (("M6", "M5"), ("M6", "M4")):
        fr = {m: [x for x in (frames(orig, wins, m, s) for s in seeds.get(m, [])) if x is not None] for m in (a, b)}
        if not fr[a] or not fr[b]:
            continue
        lo_ = max(min(c0(f_) for f_ in x) for m in (a, b) for x in fr[m])
        hi_ = min(max(c0(f_) for f_ in x) for m in (a, b) for x in fr[m])
        lc[(a, b)] = lo_ if lo_ <= hi_ else np.nan
        if not np.isfinite(lc[(a, b)]):
            continue
        for m in (a, b):
            for k, (num, den, sc) in metrics.items():
                if k != "slo":
                    est[(m, f"lowest_common_{a}{b}", k)] = np.nanmean(
                        np.stack([frontier_at(Wf, x, lc[(a, b)], num, den, sc) for x in fr[m]]), 0)
    # sensitivity: matched level on the 6-margin grid (without -0.05)
    g6 = test[~test.margin.round(4).isin([round(x, 4) for x in FINE])]
    for m in HEADS:
        fr = [x for x in (frames(g6, wins, m, s) for s in seeds.get(m, [])) if x is not None]
        if fr:
            for k, (num, den, sc) in metrics.items():
                if k != "slo":
                    est[(m, "matched_grid6", k)] = np.nanmean(np.stack([frontier_at(Wf, x, lv["matched"], num, den, sc) for x in fr]), 0)
    # original-grid estimability of the fixed in advance matched level
    for m in HEADS:
        fr = [x for x in (frames(orig, wins, m, s) for s in seeds.get(m, [])) if x is not None]
        if fr:
            est[(m, "matched_original_grid", "endpoint")] = np.nanmean(np.stack(
                [frontier_at(Wf, x, lv["matched"], "energy_kwh", "compliant", 1000) for x in fr]), 0)
    if "oracle" in data:
        x = data["oracle"].set_index("window").reindex(wins).reset_index()
        for k, (num, den, sc) in metrics.items():
            est[("OR", "tuned", k)] = pooled(Wf, x, num, den, sc)
    lv["lowest_common"] = lc
    return est, lv, wins


def combine(per_fold, folds, M):
    """Hierarchical combination: estimate_b = sum_f M[b, f] est_f[b] / sum_f M[b, f] (NaN where a fold's level is not
    attained in that resample)."""
    keys = set.intersection(*[set(per_fold[f].keys()) for f in folds])
    out = {}
    for k in keys:
        X = np.stack([per_fold[f][k] for f in folds], 1)                       # (B+1, F)
        bad = ((~np.isfinite(X)) & (M > 0)).any(1)
        v = (M * np.nan_to_num(X)).sum(1) / M.sum(1)
        out[k] = np.where(bad, np.nan, v)
    return out


def ci(v):
    b = v[1:][np.isfinite(v[1:])]
    if not len(b):
        return np.nan, np.nan, 0.0
    return float(np.quantile(b, .025)), float(np.quantile(b, .975)), float(len(b) / (len(v) - 1))


def pval(d):
    b = d[1:][np.isfinite(d[1:])]
    return float(min(1, 2 * min((b >= 0).mean(), (b <= 0).mean()))) if len(b) else np.nan


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.zeros(len(p)), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def accuracy(folds, tm):
    """Test-day forecast accuracy per fold and method (demand: fold test day; PV: the 13 test dates of 2023)."""
    from teleorch.config import Config
    from teleorch.data import load_solar, load_workload
    from teleorch.forecast import QL, SPD, _windows, pinball
    from teleorch.scenarios import pit
    cfg = Config()
    H = cfg.horizon
    D = load_workload(cfg).D.to_numpy()
    sol = load_solar(cfg)["pv"]
    pv, idx = sol.to_numpy(), sol.index
    do, po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
    dates = pd.date_range("2023-01-02", periods=13, freq="28D", tz="UTC")
    pdays = np.array([int(np.searchsorted(idx, d)) // SPD for d in dates])
    sp = np.isin(po // SPD, pdays)
    yP = np.stack([_windows(pv[:, k], po[sp], H) for k in range(pv.shape[1])], 1)
    rows = []
    for f in folds:
        sd = np.isin(do // SPD, [f]) & np.isin((do + H - 1) // SPD, [f])
        yD = _windows(D, do[sd], H)
        names = {"M1": f"f{f}/m1", "M2": f"f{f}/m2", "M3": "chronos_zs", "M4": f"f{f}/m4",
                 **{f"M{i}_s{s}": f"f{f}/m{i}{'m' if (i == 5 and MV.V) else ''}_s{s}" for i in (5, 6, 7) for s in (0, 1)}}   # M5 = M5m
        for m, n in names.items():
            if "/" in n:
                fold, key = n.split("/")
                dem, pvf = FT / fold / f"demand_{key}.npy", FT / fold / f"pv_{key}.npy"
                pvf = pvf if pvf.exists() else FT / f"pv_{key}.npy"
            else:
                dem, pvf = FC / f"demand_{n}.npy", FC / f"pv_{n}.npy"
            if not dem.exists() or not pvf.exists():
                continue
            qD = np.load(dem, mmap_mode="r")[sd]
            qP = np.asarray(np.load(pvf, mmap_mode="r")[sp])
            day = qP[..., -1] > 1e-6
            pD, pP = pit(np.asarray(qD), yD), pit(qP[day], yP[day])
            rows.append(dict(fold=f, method=m.split("_")[0], seed=int(m.split("_s")[1]) if "_s" in m else 0,
                             demand_pinball=float(pinball(np.asarray(qD), yD)), demand_mae=float(np.mean(abs(qD[..., 10] - yD))),
                             demand_calib_err=float(np.mean(abs(np.array([np.mean(pD <= l) for l in QL]) - QL))),
                             pv_pinball=float(pinball(qP[day], yP[day])),
                             pv_calib_err=float(np.mean(abs(np.array([np.mean(pP <= l) for l in QL]) - QL)))))
    return pd.DataFrame(rows)


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else np.nan


# secondary metrics at the matched level for M7 too, one Holm family per comparison (M6-M5 family unchanged)
SEC_PAIRS = (("M6", "M5"), ("M7", "M5"), ("M7", "M6"))
SLO_TARGET = 0.99                               # secondary level / SLO target


def slo_vs_target(folds, data, per_fold, tm):
    """(descriptive): pooled SLO compliance of every method at every test margin it was run at (seeds averaged),
    window-block bootstrap 95 % CI (folds fixed), vs the 99 % target; meets = point >= 99 %, meets_ci = CI lower >= 99 %.
    Also the share of test windows with compliance >= 99 % and the worst window. Pooled rows: request-weighted over folds."""
    rows, acc = [], {}
    for f in folds:
        t, Wf = data[f]["test"], per_fold[f]["_W"]
        wins = sorted(t.window.unique())
        groups = [(m, mg) for m in sorted(t.method.unique()) for mg in sorted(t[t.method == m].margin.round(4).unique())]
        if "oracle" in data[f]:
            groups.append(("OR", None))
        for m, mg in groups:
            if m == "OR":
                xs = [data[f]["oracle"].set_index("window").reindex(wins).reset_index()]
            else:
                xs = [at_margin(t, wins, m, s, mg) for s in sorted(t[t.method == m].seed.unique())]
                xs = [x for x in xs if x is not None]
            if not xs:
                continue
            v = np.mean([pooled(Wf, x, "compliant", "requests", 1) for x in xs], 0)
            req = float(np.mean([x.requests.sum() for x in xs]))
            ws = np.concatenate([(x.compliant / x.requests).to_numpy() for x in xs])
            lo, hi, _ = ci(v)
            tuned = (mg is not None and any(abs(tm.get((m, int(s)), np.inf) - mg) < 1e-9 for s in range(3)))
            rows.append(dict(scope=f"fold_{f}", method=m, margin=mg, tuned_margin=tuned or m == "OR", n_seeds=len(xs),
                             slo=float(v[0]), ci_lo=lo, ci_hi=hi, target=SLO_TARGET, gap_pp=100 * (float(v[0]) - SLO_TARGET),
                             meets=bool(v[0] >= SLO_TARGET), meets_ci=bool(lo >= SLO_TARGET),
                             share_windows_meeting=float((ws >= SLO_TARGET).mean()), worst_window=float(ws.min())))
            a = acc.setdefault((m, mg), [[], [], 0.0, [], set(), []])
            a[0].append(v * req); a[1].append(req); a[3].append(ws); a[4].add(f); a[5].append(rows[-1]["tuned_margin"])
    if len(folds) > 1:
        for (m, mg), (num, den, _, ws, fs, tu) in sorted(acc.items(), key=lambda kv: (kv[0][0], -9 if kv[0][1] is None else kv[0][1])):
            if len(fs) != len(folds):
                continue
            v = np.sum(num, 0) / np.sum(den)
            lo, hi, _ = ci(v)
            ws = np.concatenate(ws)
            rows.append(dict(scope=f"pooled_{'_'.join(map(str, folds))}", method=m, margin=mg, tuned_margin=all(tu), n_seeds=np.nan,
                             slo=float(v[0]), ci_lo=lo, ci_hi=hi, target=SLO_TARGET, gap_pp=100 * (float(v[0]) - SLO_TARGET),
                             meets=bool(v[0] >= SLO_TARGET), meets_ci=bool(lo >= SLO_TARGET),
                             share_windows_meeting=float((ws >= SLO_TARGET).mean()), worst_window=float(ws.min())))
    return pd.DataFrame(rows)


def main():
    folds = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else\
        [f for f in (6, 4, 2) if (FTR / f"f{f}" / "closed_loop_test.csv").exists() and (FTR / f"f{f}" / "closed_loop_val.csv").exists()]
    global AN
    if len(sys.argv) > 1:                                   # e.g. pilot only -> results_v2/ft/analysis_f6/
        AN = FTR / f"analysis_perfold_f{'_'.join(map(str, folds))}{MV.SFX}"
    AN.mkdir(parents=True, exist_ok=True)
    tm = tuned_margins()
    print(f"validation-tuned margins: {sorted(tm.items())}", flush=True)   # margins come from validation only
    rng = np.random.default_rng(0)
    data, per_fold, levels, wins = {}, {}, {}, {}
    for f in folds:
        data[f] = load(f)
        nW = data[f]["test"].window.nunique()
        Wf = np.vstack([np.ones(nW), rng.multinomial(nW, np.ones(nW) / nW, size=B)]).astype(float)
        per_fold[f], levels[f], wins[f] = per_fold_estimates(f, data[f], tm, Wf)
        per_fold[f]["_W"] = Wf
    res = dict(folds=folds, tuned_margins={f"{m}_s{s}": v for (m, s), v in tm.items()},
               matched_levels={f: lv["matched"] for f, lv in levels.items()}, B=B, scopes={})
    # estimability: a fold's primary is estimable if M5 and M6 attain the matched level at the point estimate
    est_rows, estimable = [], []
    nan1 = np.array([np.nan])
    for f in folds:
        pf = per_fold[f]
        ok = all(np.isfinite(pf.get((m, "matched", "endpoint"), nan1)[0]) for m in ("M5", "M6"))
        ok_orig = all(np.isfinite(pf.get((m, "matched_original_grid", "endpoint"), nan1)[0]) for m in ("M5", "M6"))
        r = dict(fold=f, matched_level=levels[f]["matched"], estimable_extended_grid=ok, estimable_original_grid=ok_orig,
                 lowest_common_M6M5=levels[f]["lowest_common"].get(("M6", "M5")),
                 lowest_common_M6M4=levels[f]["lowest_common"].get(("M6", "M4")))
        t = data[f]["test"]
        for m in HEADS:
            tm_ = t[t.method == m]
            for mg, g in tm_.groupby(tm_.margin.round(4)):
                r[f"slo_{m}_m{fmt_m(mg)}"] = g.compliant.sum() / g.requests.sum()
        est_rows.append(r)
        if ok:
            estimable.append(f)
    pd.DataFrame(est_rows).to_csv(AN / "estimability.csv", index=False)
    st = slo_vs_target(folds, data, per_fold, tm)
    st.to_csv(AN / "slo_vs_target.csv", index=False)
    print(f"SLO vs 99 % target: {int(st.meets.sum())}/{len(st)} method-margin points meet it (point estimate)", flush=True)
    print(f"estimable folds (extended grid): {estimable}; not estimable: {[f for f in folds if f not in estimable]}", flush=True)
    scopes = {"pilot_f6": [6]} if 6 in folds else {}  # per-fold scopes appended below (per-test-day report, CPU-only copy)
    if len(folds) > 1:
        scopes[f"pooled_{'_'.join(map(str, folds))}"] = folds
        if estimable and estimable != folds:
            scopes[f"pooled_estimable_{'_'.join(map(str, estimable))}"] = estimable
    for f_ in folds:
        scopes[f"fold_{f_}"] = [f_]
    res["estimable_folds"] = estimable
    res["amendment"] = ("test margin grid of M4-M7 extended to {-0.3..., 0.2}; "
                        "fold 6 (pilot): post-hoc amendment, its original-grid results had been seen; "
                        "-0.05 added to M4-M6; "
                        "-0.05 added to M7 (folds 4/2: amendment of the "
                        "fixed in advance grid before their M7 values were read; pilot: post hoc), where run")
    iso_rows, comp_rows, sav_rows, eqm_rows, lcl_rows, g6_rows = [], [], [], [], [], []
    for sc, fl in scopes.items():
        F = len(fl)
        M = np.vstack([np.ones(F), rng.multinomial(F, np.ones(F) / F, size=B)]).astype(float) if F > 1 else np.ones((B + 1, 1))
        est = combine({f: {k: v for k, v in per_fold[f].items() if k != "_W"} for f in fl}, fl, M)
        for (m, ln, k), v in sorted(est.items()):
            lo, hi, share = ci(v)
            iso_rows.append(dict(scope=sc, method=m, level=ln, metric=k, value=float(v[0]), ci_lo=lo, ci_hi=hi, share_boot_valid=share))
        # comparisons (primary endpoint, iso-SLO); M6 vs M5 at the matched level is THE primary comparison
        sec = []
        for a, b in (("M6", "M5"), ("M6", "M4"), ("M7", "M5"), ("M5", "M4"), ("M7", "M6")):
            for ln in LEVELS:
                if (a, ln, "endpoint") in est and (b, ln, "endpoint") in est:
                    d = est[(a, ln, "endpoint")] - est[(b, ln, "endpoint")]
                    lo, hi, share = ci(d)
                    comp_rows.append(dict(scope=sc, comparison=f"{a}-{b}", level=ln, metric="endpoint", diff=float(d[0]),
                                          rel=float(d[0] / est[(b, ln, "endpoint")][0]), ci_lo=lo, ci_hi=hi, p=pval(d),
                                          share_boot_valid=share, primary=(a, b, ln) == ("M6", "M5", "matched")))
            for k in SECONDARY:     # Holm family per comparison: M6-M5 (as fixed in advance); M7-M5, M7-M6
                if (a, "matched", k) in est and (b, "matched", k) in est and (a, b) in SEC_PAIRS:
                    d = est[(a, "matched", k)] - est[(b, "matched", k)]
                    lo, hi, share = ci(d)
                    sec.append(dict(scope=sc, comparison=f"{a}-{b}", level="matched", metric=k, diff=float(d[0]),
                                    rel=float(d[0] / est[(b, "matched", k)][0]) if est[(b, "matched", k)][0] else np.nan,
                                    ci_lo=lo, ci_hi=hi, p=pval(d), share_boot_valid=share, primary=False))
        for cmp_ in dict.fromkeys(r["comparison"] for r in sec):
            fam = [r for r in sec if r["comparison"] == cmp_]
            for r, a in zip(fam, holm([r["p"] for r in fam])):
                r["p_holm"] = a
                r["holm_family"] = f"{cmp_} secondary"
        comp_rows += sec
        # sensitivity: equal margin (descriptive) and lowest common level on the original grid (post hoc)
        lab = "post-hoc amendment (pilot fold 6 results seen,)" if 6 in fl else "fixed in advance "
        if any(data[f]["test"].margin.round(4).isin([round(x, 4) for x in FINE]).any() for f in fl):
            lab += "; -0.05 added (step3_margin_refinement.json" + ("; pilot: post hoc" if 6 in fl else "") + ")"
        if any(((data[f]["test"].method == "M7") & data[f]["test"].margin.round(4).isin([round(x, 4) for x in FINE])).any() for f in fl):
            lab += "; M7 at -0.05 added (" + ("; pilot: post hoc" if 6 in fl else "") + ")"
        for r in comp_rows:
            if r["scope"] == sc:
                r.setdefault("amendment", lab)
        for a, b in (("M6", "M5"), ("M6", "M4"), ("M7", "M5")):
            for ln in sorted({k[1] for k in est if k[1].startswith("margin ")}):
                for k in ("endpoint", "slo") + tuple(SECONDARY):
                    if (a, ln, k) in est and (b, ln, k) in est:
                        d = est[(a, ln, k)] - est[(b, ln, k)]
                        lo, hi, share = ci(d)
                        eqm_rows.append(dict(scope=sc, comparison=f"{a}-{b}", margin=ln, metric=k, value_a=float(est[(a, ln, k)][0]),
                                             value_b=float(est[(b, ln, k)][0]), diff=float(d[0]), ci_lo=lo, ci_hi=hi,
                                             label="descriptive"))
            ln = f"lowest_common_{a}{b}"
            for k in ("endpoint",) + tuple(SECONDARY):
                if (a, ln, k) in est and (b, ln, k) in est:
                    d = est[(a, ln, k)] - est[(b, ln, k)]
                    lo, hi, share = ci(d)
                    lcl_rows.append(dict(scope=sc, comparison=f"{a}-{b}", metric=k, levels={f: levels[f]["lowest_common"].get((a, b)) for f in fl},
                                         value_a=float(est[(a, ln, k)][0]), value_b=float(est[(b, ln, k)][0]), diff=float(d[0]),
                                         rel=float(d[0] / est[(b, ln, k)][0]) if est[(b, ln, k)][0] else np.nan, ci_lo=lo, ci_hi=hi,
                                         p=pval(d), share_boot_valid=share, label="post hoc: level chosen after test results"))
        for a, b in (("M6", "M5"), ("M6", "M4"), ("M5", "M4"), ("M7", "M5"), ("M7", "M6")):   # (+ M7, ): 6-margin grid (descriptive)
            for k in ("endpoint",) + tuple(SECONDARY):
                if (a, "matched_grid6", k) in est and (b, "matched_grid6", k) in est:
                    d = est[(a, "matched_grid6", k)] - est[(b, "matched_grid6", k)]
                    lo, hi, share = ci(d)
                    g6_rows.append(dict(scope=sc, comparison=f"{a}-{b}", metric=k, value_a=float(est[(a, "matched_grid6", k)][0]),
                                        value_b=float(est[(b, "matched_grid6", k)][0]), diff=float(d[0]),
                                        rel=float(d[0] / est[(b, "matched_grid6", k)][0]) if est[(b, "matched_grid6", k)][0] else np.nan,
                                        ci_lo=lo, ci_hi=hi, p=pval(d), share_boot_valid=share,
                                        label="sensitivity: 6-margin grid without -0.05"))
        # savings breakdown at the matched level: M4 -> M5 (accuracy head) -> M6 (DFL head) -> OR (perfect information)
        chain = [("M4", "matched"), ("M5", "matched"), ("M6", "matched"), ("OR", "tuned")]
        if all((m, ln, "endpoint") in est for m, ln in chain):
            e = {m: est[(m, ln, "endpoint")] for m, ln in chain}
            gap = e["M4"] - e["OR"]
            for frm, to, what in (("M4", "M5", "accuracy head (M4->M5)"), ("M5", "M6", "decision-focused head (M5->M6)"),
                                  ("M6", "OR", "remaining to oracle (M6->OR)"), ("M4", "OR", "total gap M4->OR")):
                d = e[frm] - e[to]
                lo, hi, _ = ci(d)
                sh = d / gap
                slo_, shi, _ = ci(sh)
                sav_rows.append(dict(scope=sc, step=what, saving_kwh_per_1k=float(d[0]), ci_lo=lo, ci_hi=hi,
                                     share_of_gap=float(sh[0]), share_ci_lo=slo_, share_ci_hi=shi,
                                     from_value=float(e[frm][0]), to_value=float(e[to][0])))
            if ("OR", "tuned", "slo") in est:
                res["scopes"].setdefault(sc, {})["oracle_slo"] = float(est[("OR", "tuned", "slo")][0])
        res["scopes"].setdefault(sc, {})["primary"] = next((r for r in comp_rows if r["scope"] == sc and r["primary"]), None)
    pd.DataFrame(iso_rows).to_csv(AN / "iso_slo.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(AN / "comparisons.csv", index=False)
    pd.DataFrame(sav_rows).to_csv(AN / "savings_breakdown.csv", index=False)
    pd.DataFrame(eqm_rows).to_csv(AN / "sensitivity_equal_margin.csv", index=False)
    pd.DataFrame(lcl_rows).to_csv(AN / "sensitivity_lowest_common.csv", index=False)
    pd.DataFrame(g6_rows).to_csv(AN / "sensitivity_grid6.csv", index=False)
    # tuned table per fold (all methods, seeds) incl. OR
    tab = []
    for f in folds:
        test = data[f]["test"]
        for (m, s), d in test.groupby(["method", "seed"]):
            mg = tm.get((m, int(s)), tm.get((m, 0)))          # validation-tuned only
            if mg is None:
                continue
            x = d[d.margin.round(4) == round(mg, 4)]
            if x.window.nunique() != len(wins[f]):
                continue
            tab.append(dict(fold=f, method=m, seed=int(s), margin=mg, kwh_per_1k=1000 * x.energy_kwh.sum() / x.compliant.sum(),
                            grid_kwh_per_1k=1000 * x.grid_kwh.sum() / x.compliant.sum(), slo=x.compliant.sum() / x.requests.sum(),
                            cost=x.cost.mean(), solar_share_energy=x.pv_used_kwh.sum() / x.energy_kwh.sum(),
                            gpu_hours=x.gpu_hours.mean(), starts=x.starts.mean()))
        if "oracle" in data[f]:
            x = data[f]["oracle"]
            tab.append(dict(fold=f, method="OR", seed=0, margin=0.0, kwh_per_1k=1000 * x.energy_kwh.sum() / x.compliant.sum(),
                            grid_kwh_per_1k=1000 * x.grid_kwh.sum() / x.compliant.sum(), slo=x.compliant.sum() / x.requests.sum(),
                            cost=x.cost.mean(), solar_share_energy=x.pv_used_kwh.sum() / x.energy_kwh.sum(),
                            gpu_hours=x.gpu_hours.mean(), starts=x.starts.mean(), milp_gap_median=float(x.milp_gap_median.median())))
    tab = pd.DataFrame(tab)
    tab.to_csv(AN / "tuned_table.csv", index=False)
    # solar-first check per fold + pooled over folds (tuned margins)
    sfs = []
    for f in folds:
        orf = FTR / f"f{f}" / "oracle_test.csv"
        t = solar_first_report(data[f]["test"], wins[f], {**tm, ("OR", 0): 0.0}, per_fold[f]["_W"], orf)
        if t is not None:
            t.insert(0, "fold", f)
            sfs.append(t)
    if sfs:
        sf = pd.concat(sfs, ignore_index=True)
        sf.to_csv(AN / "solar_first.csv", index=False)
        tt = sf[sf.tuned]
        g = tt.groupby("method").agg(n_steps=("n_steps", "sum"), n_event_steps=("n_event_steps", "sum"),
                                     avoidable_grid_kwh=("avoidable_grid_kwh_total", "sum"),
                                     net_energy_change_kwh=("net_energy_change_kwh_total", "sum"),
                                     solar_share_energy=("solar_share_energy", "mean"), solar_share_load=("solar_share_load", "mean"))
        g["event_share"] = g.n_event_steps / g.n_steps
        g["grid_share_energy"] = 1 - g.solar_share_energy
        g["grid_share_load"] = 1 - g.solar_share_load
        res["solar_first_pooled_tuned"] = g.reset_index().to_dict("records")
    # accuracy vs decision ranking (test): forecast accuracy vs closed-loop decision quality at the tuned margin
    acc = accuracy(folds, tm)
    if len(acc) and len(tab):
        a = acc.groupby(["fold", "method"])[["demand_pinball", "pv_pinball", "demand_calib_err", "pv_calib_err"]].mean().reset_index()
        dq = tab.groupby(["fold", "method"])[["cost", "kwh_per_1k", "slo"]].mean().reset_index()
        avd = a.merge(dq, on=["fold", "method"])
        for f in folds:
            x = avd[avd.fold == f]
            for col in ("demand_pinball", "pv_pinball", "cost", "kwh_per_1k"):
                avd.loc[avd.fold == f, f"rank_{col}"] = x[col].rank().to_numpy()
        avd.to_csv(AN / "accuracy_vs_decision.csv", index=False)
        pool = avd.groupby("method")[["demand_pinball", "pv_pinball", "cost", "kwh_per_1k", "slo"]].mean()
        res["accuracy_vs_decision"] = dict(
            per_method=pool.reset_index().to_dict("records"),
            spearman_demand_pinball_vs_cost=spearman(pool.demand_pinball, pool.cost),
            spearman_demand_pinball_vs_kwh=spearman(pool.demand_pinball, pool.kwh_per_1k),
            spearman_pv_pinball_vs_cost=spearman(pool.pv_pinball, pool.cost),
            most_accurate_demand=str(pool.demand_pinball.idxmin()), best_decision_cost=str(pool.cost.idxmin()))
    (AN / "results.json").write_text(json.dumps(res, indent=1, default=float))
    pass  # figures skipped in the per-fold copy
    print(json.dumps({k: v for k, v in res.items() if k not in ("accuracy_vs_decision",)}, indent=1, default=float)[:6000])


def figures(data, folds, levels, tm, avd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"M4": "#257de0", "M5": "#f47230", "M6": "#00b894", "M7": "#f2a600"}
    lab = {"M4": "M4 base", "M5": "M5 accuracy head", "M6": "M6 decision-focused head", "M7": "M7 M6 + CVaR/reserve"}
    mk = {"M0": "v", "M1": "^", "M2": "D", "M3": "P"}
    fig, axs = plt.subplots(1, len(folds), figsize=(4.6 * len(folds), 4.2), dpi=150, squeeze=False)
    for ax, f in zip(axs[0], folds):
        test = data[f]["test"]
        for m in HEADS:
            d = test[test.method == m].groupby("margin")
            if not len(d):
                continue
            c = (d.compliant.sum() / d.requests.sum()).to_numpy()
            e = (1000 * d.energy_kwh.sum() / d.compliant.sum()).to_numpy()
            o = np.argsort(c)
            ax.plot(100 * c[o], e[o], "-o", color=col[m], lw=2, ms=8, mec="white", mew=1.5, label=lab[m])
        for m in ("M0", "M1", "M2", "M3"):
            x = test[(test.method == m) & (test.margin.round(4) == round(tm.get((m, 0), -1.0), 4))]
            if len(x):
                ax.plot(100 * x.compliant.sum() / x.requests.sum(), 1000 * x.energy_kwh.sum() / x.compliant.sum(), mk[m],
                        color="#707070", ms=8, mec="white", mew=1.0, label=f"{m} (tuned margin)")
        if "oracle" in data[f]:
            x = data[f]["oracle"]
            ax.plot(100 * x.compliant.sum() / x.requests.sum(), 1000 * x.energy_kwh.sum() / x.compliant.sum(), "s",
                    color="#191919", ms=8, mec="white", mew=1.0, label="OR oracle")
        ax.axvline(100 * levels[f]["matched"], color="#9a9a9a", lw=1, ls="--")
        ax.set_title(f"Test day {f} x 13 weeks (2023)", fontsize=10)
        ax.set_xlabel("SLO compliance (%)")
        ax.grid(alpha=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0][0].set_ylabel("kWh per 1,000 SLO-compliant requests")
    axs[0][-1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("Iso-SLO frontier (seeds pooled; dashed: matched SLO level = tuned M4 on validation)", fontsize=10)
    (OUT / "figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"ft_frontier{'' if AN.name == 'analysis' else '_' + AN.name}.png")
    plt.close(fig)
    if avd is not None and len(avd):
        pool = avd.groupby("method")[["demand_pinball", "cost"]].mean()
        fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=150)
        ax.scatter(pool.demand_pinball, pool.cost, s=60, color="#257de0", edgecolor="white", linewidth=1.5, zorder=3)
        for m, r in pool.iterrows():
            ax.annotate(m, (r.demand_pinball, r.cost), textcoords="offset points", xytext=(6, 4), fontsize=8, color="#333333")
        ax.set_xlabel("Demand pinball loss on test day (lower = more accurate)")
        ax.set_ylabel("Mean closed-loop cost J at tuned margin")
        ax.set_title("Forecast accuracy vs decision quality (folds pooled)", fontsize=10)
        ax.grid(alpha=0.2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"ft_accuracy_vs_decision{'' if AN.name == 'analysis' else '_' + AN.name}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
