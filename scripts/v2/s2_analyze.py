"""Step 2 analysis: iso-SLO primary endpoint, secondary endpoints,
block bootstrap over the 26 PV weeks (one test day in the pilot), forecast accuracy, iso-SLO frontier figure.
Writes results_v2/step2_results.json, step2_iso_slo.csv, step2_secondary.csv, step2_forecast_accuracy.csv,
results_v2/figures/step2_frontier.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC, OUT  # noqa: E402

FC2 = OUT / "forecasts"
B = 10_000
SUMS = ["energy_kwh", "grid_kwh", "compliant", "requests", "cost", "c_energy", "c_grid", "c_slo", "c_start", "pv_used_kwh",
        "pv_avail_kwh", "pv_wasted_kwh", "gpu_hours", "starts", "ttft_p99_wsum_", "dropped_req"]
SECONDARY = {"grid_kwh_per_1k": ("grid_kwh", "compliant", 1000), "cost": ("cost", None, 1), "c_energy": ("c_energy", None, 1),
             "c_grid": ("c_grid", None, 1), "c_slo": ("c_slo", None, 1), "c_start": ("c_start", None, 1),
             "solar_used_kwh": ("pv_used_kwh", None, 1), "solar_wasted_kwh": ("pv_wasted_kwh", None, 1),
             "solar_self_consumption": ("pv_used_kwh", "pv_avail_kwh", 1), "gpu_hours": ("gpu_hours", None, 1),
             "replica_starts": ("starts", None, 1), "ttft_p99_mean_s": ("ttft_", "requests", 1)}


def pooled(W, df, num, den, scale):
    """W (B, n_win) resampling weights; df rows aligned to windows -> (B,) pooled ratio (or mean per window)."""
    a = W @ df[num].to_numpy()
    if den is None:
        return scale * a / W.sum(1)
    return scale * a / (W @ df[den].to_numpy())


def frontier_at(W, frames, level, num="energy_kwh", den="compliant", scale=1000):
    """frames: list of per-margin DataFrames (rows aligned to windows). Interpolate metric at SLO level (B,)."""
    c = np.stack([pooled(W, f, "compliant", "requests", 1) for f in frames], 1)          # (B, M)
    e = np.stack([pooled(W, f, num, den, scale) for f in frames], 1)
    out = np.full(W.shape[0], np.nan)
    for b in range(W.shape[0]):
        o = np.argsort(c[b])
        cb, eb = c[b][o], e[b][o]
        if cb[0] <= level <= cb[-1]:
            out[b] = np.interp(level, cb, eb)
    return out


SF_COLS = ("steps", "sf_event_steps", "sf_cooccur_steps", "sf_avoidable_grid_kwh", "sf_net_energy_kwh", "grid_kwh",
           "pv_used_kwh", "energy_kwh", "solar_share_load")


def solar_first_report(test, wins, tuned, W, orf=None, out=None):
    """Solar-first check + solar / grid shares, per method x seed
    at the tuned margin (all margins for M4-M7 too), OR included; window-block bootstrap CIs (W rows 1..B)."""
    frames = [test]
    if orf is not None and Path(orf).exists():
        frames.append(pd.read_csv(orf))
    d = pd.concat(frames, ignore_index=True)
    if "sf_event_steps" not in d:
        return None
    rows = []
    for (m, s, mg), f in d.groupby(["method", "seed", "margin"]):
        f = f.set_index("window").reindex(wins)
        if f.steps.isna().any():
            continue
        x = {k: f[k].to_numpy(float) for k in SF_COLS}
        # load-weighted solar share is a per-window ratio; pool by served load (approx. equal per window: same day)
        r = dict(method=m, seed=int(s), margin=float(mg), tuned=bool(tuned.get((m, s), 0.0 if m == "OR" else None) == mg))
        stats = dict(event_share=("sf_event_steps", "steps"), cooccur_share=("sf_cooccur_steps", "steps"),
                     avoidable_grid_share=("sf_avoidable_grid_kwh", "grid_kwh"),
                     solar_share_energy=("pv_used_kwh", "energy_kwh"), grid_share_energy=("grid_kwh", "energy_kwh"))
        for k, (a, b) in stats.items():
            v = (W @ x[a]) / (W @ x[b])
            r[k], r[k + "_lo"], r[k + "_hi"] = v[0], np.quantile(v[1:], .025), np.quantile(v[1:], .975)
        v = (W @ x["solar_share_load"]) / W.sum(1)
        r["solar_share_load"], r["solar_share_load_lo"], r["solar_share_load_hi"] = v[0], np.quantile(v[1:], .025), np.quantile(v[1:], .975)
        r["grid_share_load"] = 1 - r["solar_share_load"]
        r["avoidable_grid_kwh_total"] = x["sf_avoidable_grid_kwh"].sum()
        r["avoidable_grid_kwh_per_window"] = x["sf_avoidable_grid_kwh"].mean()
        r["net_energy_change_kwh_total"] = x["sf_net_energy_kwh"].sum()
        r["n_event_steps"] = int(x["sf_event_steps"].sum())
        r["n_steps"] = int(x["steps"].sum())
        r["meets_expectation"] = bool(r["event_share"] <= 0.01 and r["avoidable_grid_share"] <= 0.005)
        rows.append(r)
    t = pd.DataFrame(rows)
    if out is not None:
        t.to_csv(out, index=False)
    return t


def main():
    val = pd.read_csv(OUT / "step2_closed_loop_val.csv")
    test = pd.read_csv(OUT / "step2_closed_loop_test.csv")
    for d in (val, test):
        d["ttft_"] = d["ttft_p99_mean"] * d["requests"]
    wins = sorted(test.window.unique())
    nW = len(wins)
    rng = np.random.default_rng(0)
    W = np.vstack([np.ones(nW), rng.multinomial(nW, np.ones(nW) / nW, size=B)]).astype(float)   # row 0 = observed
    # matched level: tuned M4 on validation
    g = val.groupby(["method", "seed", "margin"])
    vm = g.cost.mean().reset_index()
    tuned = {(m, s): float(d.sort_values(["cost", "margin"]).iloc[0].margin) for (m, s), d in vm.groupby(["method", "seed"])}
    v4 = val[(val.method == "M4") & (val.margin == tuned[("M4", 0)])]
    level = float(v4.compliant.sum() / v4.requests.sum())
    levels = {"matched": level, "99.0": 0.990, "99.5": 0.995}
    res = dict(matched_level=level, tuned_margins={f"{m}_s{s}": v for (m, s), v in tuned.items()}, n_windows=nW, B=B)

    def frames(method, seed):
        out = []
        for mg in sorted(test[(test.method == method) & (test.seed == seed)].margin.unique()):
            f = test[(test.method == method) & (test.seed == seed) & (test.margin == mg)].set_index("window").loc[wins].reset_index()
            out.append(f)
        return out

    seeds = {m: sorted(test[test.method == m].seed.unique()) for m in test.method.unique()}
    iso = {}
    for m in ("M4", "M5", "M6", "M7"):
        if m not in seeds:
            continue
        for lv_name, lv in levels.items():
            per_seed = np.stack([frontier_at(W, frames(m, s), lv) for s in seeds[m]])        # (seeds, B+1)
            iso[(m, lv_name)] = per_seed.mean(0)
            for k, (num, den, sc) in SECONDARY.items():
                ps = np.stack([frontier_at(W, frames(m, s), lv, num, den, sc) for s in seeds[m]])
                iso[(m, lv_name, k)] = ps.mean(0)
    rows = []
    for key, v in iso.items():
        if len(key) == 2:
            rows.append(dict(method=key[0], level=key[1], endpoint=v[0], ci_lo=np.nanquantile(v[1:], .025),
                             ci_hi=np.nanquantile(v[1:], .975), share_attained=float(np.isfinite(v[1:]).mean())))
    pd.DataFrame(rows).to_csv(OUT / "step2_iso_slo.csv", index=False)
    comps = {}
    for a, b in (("M6", "M5"), ("M6", "M4"), ("M7", "M5"), ("M5", "M4"), ("M7", "M6")):
        for lv_name in levels:
            if (a, lv_name) in iso and (b, lv_name) in iso:
                d = iso[(a, lv_name)] - iso[(b, lv_name)]
                db = d[1:][np.isfinite(d[1:])]
                rel = d[0] / iso[(b, lv_name)][0]
                comps[f"{a}-{b}@{lv_name}"] = dict(diff=float(d[0]), rel=float(rel),
                                                   ci=[float(np.quantile(db, .025)), float(np.quantile(db, .975))] if len(db) else None,
                                                   p_two_sided=float(min(1, 2 * min((db >= 0).mean(), (db <= 0).mean()))) if len(db) else None,
                                                   n_boot_valid=int(len(db)))
    res["primary"] = comps
    # secondary M6 vs M5 at the matched level, Holm-adjusted
    sec = []
    for k in SECONDARY:
        if ("M6", "matched", k) in iso and ("M5", "matched", k) in iso:
            d = iso[("M6", "matched", k)] - iso[("M5", "matched", k)]
            db = d[1:][np.isfinite(d[1:])]
            sec.append(dict(endpoint=k, M6=float(iso[("M6", "matched", k)][0]), M5=float(iso[("M5", "matched", k)][0]),
                            diff=float(d[0]), ci_lo=float(np.quantile(db, .025)) if len(db) else np.nan,
                            ci_hi=float(np.quantile(db, .975)) if len(db) else np.nan,
                            p=float(min(1, 2 * min((db >= 0).mean(), (db <= 0).mean()))) if len(db) else np.nan))
    sec = pd.DataFrame(sec)
    if len(sec):
        o = np.argsort(sec.p.to_numpy())
        m_ = len(sec)
        adj = np.zeros(m_)
        run = 0.0
        for r, i in enumerate(o):
            run = max(run, (m_ - r) * sec.p.iloc[i])
            adj[i] = min(1.0, run)
        sec["p_holm"] = adj
        sec.to_csv(OUT / "step2_secondary.csv", index=False)
    # per method at its tuned margin (all methods incl. M0-M3, OR)
    tab = []
    for (m, s), d in test.groupby(["method", "seed"]):
        mg = tuned.get((m, s), 0.0)
        f = d[d.margin == mg]
        if len(f) != nW:
            continue
        tab.append(dict(method=m, seed=s, margin=mg, kwh_per_1k=1000 * f.energy_kwh.sum() / f.compliant.sum(),
                        grid_kwh_per_1k=1000 * f.grid_kwh.sum() / f.compliant.sum(), slo=f.compliant.sum() / f.requests.sum(),
                        cost=f.cost.mean(), solar_self_consumption=f.pv_used_kwh.sum() / f.pv_avail_kwh.sum(),
                        gpu_hours=f.gpu_hours.mean(), starts=f.starts.mean()))
    orf = OUT / "step2_oracle_test.csv"
    if orf.exists():
        f = pd.read_csv(orf)
        tab.append(dict(method="OR", seed=0, margin=0.0, kwh_per_1k=1000 * f.energy_kwh.sum() / f.compliant.sum(),
                        grid_kwh_per_1k=1000 * f.grid_kwh.sum() / f.compliant.sum(), slo=f.compliant.sum() / f.requests.sum(),
                        cost=f.cost.mean(), solar_self_consumption=f.pv_used_kwh.sum() / f.pv_avail_kwh.sum(),
                        gpu_hours=f.gpu_hours.mean(), starts=f.starts.mean(), milp_gap_median=float(f.milp_gap_median.median())))
    pd.DataFrame(tab).to_csv(OUT / "step2_tuned_table.csv", index=False)
    sf = solar_first_report(test, wins, tuned, W, orf, OUT / "step2_solar_first.csv")
    if sf is not None:
        t_ = sf[sf.tuned]
        res["solar_first"] = {f"{r.method}_s{r.seed}": dict(event_share=r.event_share, avoidable_grid_kwh=r.avoidable_grid_kwh_total,
                                                            avoidable_grid_share=r.avoidable_grid_share,
                                                            solar_share_energy=r.solar_share_energy, solar_share_load=r.solar_share_load,
                                                            meets_expectation=r.meets_expectation) for r in t_.itertuples()}
    res["accuracy"] = accuracy()
    (OUT / "step2_results.json").write_text(json.dumps(res, indent=1, default=float))
    figure(test, wins, level, seeds)
    print(json.dumps({k: v for k, v in res.items() if k != "accuracy"}, indent=1, default=float))


def accuracy():
    from teleorch.config import Config
    from teleorch.data import load_solar, load_workload
    from teleorch.forecast import QL, SPD, _windows, coverage, pinball
    from teleorch.scenarios import pit
    cfg = Config()
    H = cfg.horizon
    D = load_workload(cfg).D.to_numpy()
    pv = load_solar(cfg)["pv"].to_numpy()
    do, po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
    sd = (do >= 6 * SPD) & (do + H <= 7 * SPD)
    yD = _windows(D, do[sd], H)
    import pandas as pd_
    idx = load_solar(cfg)["pv"].index
    s23 = np.isin(po, po[idx.year.to_numpy()[po] == 2023])
    yP = np.stack([_windows(pv[:, k], po[s23], H) for k in range(pv.shape[1])], 1)
    names = dict(M1="persist", M2="lgbm", M3="chronos_zs", M4="m4", **{f"M{i}_s{s}": f"m{i}_s{s}" for i in (5, 6, 7) for s in (0, 1, 2)})
    rows = []
    for m, n in names.items():
        base = FC2 if (FC2 / f"demand_{n}.npy").exists() else FC
        if not (base / f"demand_{n}.npy").exists():
            continue
        qD = np.load(base / f"demand_{n}.npy")[sd]
        qP = np.load(base / f"pv_{n}.npy", mmap_mode="r")[s23]
        day = qP[..., -1] > 1e-6
        pD, pP = pit(qD, yD), pit(np.asarray(qP)[day], yP[day])
        rows.append(dict(method=m, demand_mae=float(np.mean(abs(qD[..., 10] - yD))), demand_pinball=float(pinball(qD, yD)),
                         demand_cov80=coverage(qD, yD), demand_cov98=coverage(qD, yD, 0.01, 0.99),
                         demand_calib_err=float(np.mean(abs(np.array([np.mean(pD <= l) for l in QL]) - QL))),
                         pv_mae=float(np.mean(abs(np.asarray(qP)[day][..., 10] - yP[day]))), pv_pinball=float(pinball(np.asarray(qP)[day], yP[day])),
                         pv_cov80=coverage(np.asarray(qP)[day], yP[day]), pv_calib_err=float(np.mean(abs(np.array([np.mean(pP <= l) for l in QL]) - QL)))))
    acc = pd_.DataFrame(rows)
    acc.to_csv(OUT / "step2_forecast_accuracy.csv", index=False)
    return acc.to_dict("records")


def figure(test, wins, level, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"M4": "#257de0", "M5": "#f47230", "M6": "#00b894", "M7": "#f2a600"}
    lab = {"M4": "M4 base (ft + recal)", "M5": "M5 accuracy head", "M6": "M6 DFL head", "M7": "M7 DFL + CVaR/reserve"}
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for m in ("M4", "M5", "M6", "M7"):
        if m not in seeds:
            continue
        d = test[test.method == m].groupby("margin")
        c = d.compliant.sum() / d.requests.sum()
        e = 1000 * d.energy_kwh.sum() / d.compliant.sum()
        o = np.argsort(c.to_numpy())
        ax.plot(100 * c.to_numpy()[o], e.to_numpy()[o], "-o", color=col[m], lw=2, ms=6, label=lab[m])
    orf = OUT / "step2_oracle_test.csv"
    if orf.exists():
        f = pd.read_csv(orf)
        ax.plot(100 * f.compliant.sum() / f.requests.sum(), 1000 * f.energy_kwh.sum() / f.compliant.sum(), "s", color="#191919",
                ms=8, label="OR oracle")
    ax.axvline(100 * level, color="#666666", lw=1, ls="--")
    ax.text(100 * level, ax.get_ylim()[1], " matched SLO (tuned M4, validation)", color="#666666", fontsize=8, va="top")
    ax.set_xlabel("SLO compliance (%)")
    ax.set_ylabel("kWh per 1,000 SLO-compliant requests")
    ax.set_title("Step 2 pilot (test day 6 x 26 weeks 2023): iso-SLO frontier, seeds pooled", fontsize=10)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    (OUT / "figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "step2_frontier.png")


if __name__ == "__main__":
    main()
