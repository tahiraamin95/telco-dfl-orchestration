"""Tail / per-step secondary analyses (fixed in advance: ).
Written before any per-step result existed.
Usage: s2ft_tail.py pilot -> fold 6 only, outputs results_v2/step2_tail_*
       s2ft_tail.py all -> folds 6, 4, 2 pooled, outputs results_v2/step3_tail_*
Per-step cost c_t (c_energy + c_grid + c_slo + c_start) and regret r_t = c_t - c_t(OR) on the same (fold, window,
step); main configuration = pilot-validation-tuned margin per (method, seed), steps averaged over seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_eval import OUT, steps_path  # noqa: E402
from s2ft_analyze import FTR as FT  # noqa: E402 (closed-loop results live in results_v2/ft, not results_v2/forecasts/ft)
from s2_run import tuned_margins  # noqa: E402
import m5_variant as MV  # noqa: E402

TERMS = ("c_slo", "c_grid", "c_start", "c_energy")
STATS = ("mean", "median", "p90", "p95", "cvar95")
NB, SEED = 10_000, 20261206
METHODS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7")


def stat(x, s):
    if s == "mean":
        return x.mean()
    if s == "median":
        return np.median(x)
    if s == "p90":
        return np.quantile(x, 0.9)
    if s == "p95":
        return np.quantile(x, 0.95)
    k = max(1, int(np.ceil(0.05 * len(x))))
    return np.sort(x)[-k:].mean()                                       # cvar95: mean of the worst 5 % of steps


def top5_share(x):
    k = max(1, int(np.ceil(0.05 * len(x))))
    tot = x.sum()
    return np.sort(x)[-k:].sum() / tot if tot > 0 else np.nan


def load(folds, margin_rule="tuned", seeds=None):
    """-> dict method -> {"c": (W, T), terms...}, oracle (W, T) array, window fold labels (W,), slo per method,
    integrity flags. margin_rule: 'tuned' or a float (M4-M7 at that margin; M0-M3 keep their tuned margin)."""
    tm = tuned_margins()
    per, orc, wf, slo, flags = {}, [], [], {}, {}
    for f in folds:
        d = FT / f"f{f}"
        s = MV.read_parquet(steps_path(d / "closed_loop_test.csv"))
        o = pd.read_parquet(steps_path(d / "oracle_test.csv"))
        csv = MV.read_csv(d / "closed_loop_test.csv")
        bf = d / "steps_backfill_test.json"
        flags[f] = json.loads(bf.read_text()).get("verified_all") if bf.exists() else None
        wins = sorted(o.window.unique())
        T = int(o.step.max()) + 1
        assert len(o) == len(wins) * T
        ow = o.pivot(index="window", columns="step", values="cost").loc[wins].to_numpy()
        orc.append(ow)
        wf += [f] * len(wins)
        for m in METHODS:
            sm = s[s.method == m]
            cm = csv[csv.method == m]
            if not len(sm):
                continue
            sd = sorted(sm.seed.unique()) if seeds is None else [x for x in seeds if x in set(sm.seed)]
            parts, sl = [], []
            for sd_ in sd:
                mg = tm[(m, int(sd_))] if (margin_rule == "tuned" or m in ("M0", "M1", "M2", "M3")) else float(margin_rule)
                x = sm[(sm.seed == sd_) & np.isclose(sm.margin, mg)]
                if not len(x):
                    continue
                assert len(x) == len(wins) * T, (f, m, sd_, mg, len(x))     # paired: same windows x steps as the oracle
                parts.append({k: x.pivot(index="window", columns="step", values=k).loc[wins].to_numpy() for k in ("cost",) + TERMS})
                c = cm[(cm.seed == sd_) & np.isclose(cm.margin, mg)]
                sl.append((c.compliant.sum(), c.requests.sum()))
            if not parts:
                continue
            avg = {k: np.mean([p[k] for p in parts], 0) for k in parts[0]}
            per.setdefault(m, []).append(avg)
            slo.setdefault(m, []).extend(sl)
    data = {m: {k: np.concatenate([p[k] for p in v], 0) for k in v[0]} for m, v in per.items() if len(v) == len(folds)}
    O = np.concatenate(orc, 0)
    for m in data:
        data[m]["r"] = data[m]["cost"] - O
    slo = {m: sum(a for a, _ in v) / sum(b for _, b in v) for m, v in slo.items() if m in data}
    return data, O, np.array(wf), slo, flags


def resamples(wf, rng, nb):
    """Window-index resamples: windows within fold (1 fold) or folds then windows within fold."""
    folds = np.unique(wf)
    by = {f: np.flatnonzero(wf == f) for f in folds}
    out = []
    for _ in range(nb):
        fs = folds if len(folds) == 1 else rng.choice(folds, len(folds), replace=True)
        out.append(np.concatenate([rng.choice(by[f], len(by[f]), replace=True) for f in fs]))
    return out


def per_method(data, slo):
    rows = []
    for m, v in data.items():
        for q, x in (("cost", v["cost"].ravel()), ("regret", v["r"].ravel())):
            r = dict(method=m, quantity=q, n_steps=x.size, slo_attainment_at_config=slo.get(m))
            r.update({s: stat(x, s) for s in STATS})
            r["worst5_share_of_total"] = top5_share(x) if q == "regret" else np.nan
            r["worst5_n_steps"] = max(1, int(np.ceil(0.05 * x.size)))
            rows.append(r)
    return pd.DataFrame(rows)


def p_two(d):
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def tests(data, R):
    pairs = [("M6", "M5", "T"), ("M6", "M4", "T"), ("M7", "M5", "desc"), ("M7", "M6", "desc")]
    rows = []
    for a, b, fam in pairs:
        if a not in data or b not in data:
            continue
        for q, key in (("regret", "r"), ("cost", "cost")):
            A, B = data[a][key], data[b][key]
            for s in STATS:
                obs = stat(A.ravel(), s) - stat(B.ravel(), s)
                bs = np.array([stat(A[ix].ravel(), s) - stat(B[ix].ravel(), s) for ix in R])
                rows.append(dict(a=a, b=b, quantity=q, stat=s, diff=obs, ci_lo=np.quantile(bs, 0.025),
                                 ci_hi=np.quantile(bs, 0.975), p=p_two(bs), family=fam if q == "regret" else "desc"))
    df = pd.DataFrame(rows)
    if len(df):
        t = df.family == "T"
        df.loc[t, "p_holm"] = holm(df.loc[t, "p"])
    return df


def sets(score, kind):
    if kind == "tail":
        return score >= np.quantile(score, 0.95)
    return (score >= np.quantile(score, 0.25)) & (score <= np.quantile(score, 0.75))


def breakdown(data, O, R):
    pairs = [("M6", "M5"), ("M6", "M4"), ("M7", "M5")]
    rows = []
    for a, b in pairs:
        if a not in data or b not in data:
            continue
        A, B = data[a], data[b]
        defs = {"symmetric": lambda A, B, O: (A["r"] + B["r"]) / 2, "oracle_cost": lambda A, B, O: O,
                f"{b}_regret": lambda A, B, O: B["r"], f"{a}_regret": lambda A, B, O: A["r"]}
        for dn, fn in defs.items():
            for kind in ("tail", "typical"):
                def comp(ix):
                    sub = lambda X: X if ix is None else X[ix]
                    Ai = {k: sub(A[k]) for k in A}
                    Bi = {k: sub(B[k]) for k in B}
                    m = sets(fn(Ai, Bi, sub(O)).ravel(), kind)
                    return {k: (Ai[k].ravel()[m] - Bi[k].ravel()[m]).mean() for k in TERMS + ("cost",)}, m, Ai, Bi
                obs, m, Ai, Bi = comp(None)
                bs = [comp(ix)[0] for ix in R]
                for k in TERMS + ("cost",):
                    v = np.array([x[k] for x in bs])
                    rows.append(dict(a=a, b=b, set_definition=dn, set=kind, term=k, n_steps=int(m.sum()),
                                     mean_diff_per_step=obs[k], ci_lo=np.quantile(v, 0.025), ci_hi=np.quantile(v, 0.975),
                                     share_of_total_diff=obs[k] / obs["cost"] if obs["cost"] != 0 else np.nan,
                                     level_a=Ai[k].ravel()[m].mean(), level_b=Bi[k].ravel()[m].mean()))
    return pd.DataFrame(rows)


def figure(data, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    sty = {"M5": ("#257de0", "-"), "M6": ("#f47230", "--"), "M7": ("#00b894", ":")}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    q = np.linspace(0.5, 1.0, 201)
    for m, (c, ls) in sty.items():
        if m in data:
            ax.plot(100 * q, np.quantile(data[m]["r"].ravel(), q), color=c, ls=ls, lw=2, label=m)
    ax.axvline(95, color=ink2, lw=0.8)
    ax.text(95.4, ax.get_ylim()[1], "worst 5 %", va="top", fontsize=8.5, color=ink2)
    ax.set_xlabel("percentile of test steps", fontsize=9, color=ink2)
    ax.set_ylabel("per-step regret vs oracle", fontsize=9, color=ink2)
    ax.grid(axis="y", color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=ink2, labelsize=8.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")


def main():
    mode = sys.argv[1]
    folds, pre = ([6], "step2") if mode == "pilot" else ([6, 4, 2], "step3")
    pre += MV.SFX                                                       # step3_m5m_tail_*
    nb = int(sys.argv[2]) if len(sys.argv) > 2 else NB
    data, O, wf, slo, flags = load(folds)
    rng = np.random.default_rng(SEED)
    R = resamples(wf, rng, nb)
    per_method(data, slo).to_csv(OUT / f"{pre}_tail_stats.csv", index=False)
    tests(data, R).to_csv(OUT / f"{pre}_tail_tests.csv", index=False)
    breakdown(data, O, R).to_csv(OUT / f"{pre}_tail_breakdown.csv", index=False)
    sens = []
    for mr in (0.0, 0.1, 0.2):
        d2, _, _, sl2, _ = load(folds, margin_rule=mr)
        sens.append(per_method({m: v for m, v in d2.items() if m in ("M4", "M5", "M6", "M7")}, sl2).assign(config=f"margin {mr}"))
    d3, _, _, sl3, _ = load(folds, seeds=[0])
    sens.append(per_method(d3, sl3).assign(config="seed 0 only"))
    pd.concat(sens).to_csv(OUT / f"{pre}_tail_sensitivity.csv", index=False)
    figure(data, OUT / f"{pre}_tail_regret_quantiles")
    (OUT / f"{pre}_tail_meta.json").write_text(json.dumps(dict(
        folds=folds, resamples=nb, backfill_verified=flags, methods=sorted(data),
        criteria=""), indent=1))
    print(f"{pre} tail analysis written; backfill verified: {flags}")


if __name__ == "__main__":
    main()
