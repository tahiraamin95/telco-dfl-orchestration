"""Step 1: calibrate the differentiable surrogate (smoothing tau) against the exact evaluation cost.

Validation instances: workload day 4 origins x held-out 2022 PV days (as v1 tuning).
For each tau and each forecaster (v1 forecast files), the v2 smooth planner produces a multi-step
plan from 16 copula scenarios; its realised multi-step cost (steps t.. t+H-1) is computed
  (a) surrogate: smoothed cost at the continuous plan (what DFL training differentiates)
  (b) surr_int: smoothed cost at the committed integer plan (smoothing error only)
  (c) exact: exact evaluation cost at the committed integer plan
and regret = cost(plan) - cost(oracle plan) on each scale. Writes
results_v2/step1_surrogate_calibration.csv (correlations, per term) and
results_v2/step1_calibration_instances.parquet.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from teleorch.config import RESULTS, Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch.forecast import SPD  # noqa: E402
from teleorch.system import system_from_workload  # noqa: E402
from teleorch.v2.cost import TERMS, Model, rollout  # noqa: E402
from teleorch.v2.instances import Instances, deployed_uniforms, scenarios  # noqa: E402
from teleorch.v2.planner import SmoothPlanner  # noqa: E402

FC = RESULTS / "forecasts"
OUT = Path(__file__).resolve().parents[2] / "results_v2"
DEV = "cuda"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def main(n_inst=384, taus=(0.01, 0.03, 0.1, 0.3)):
    cfg = Config()
    wl = load_workload(cfg)
    sysm = system_from_workload(cfg, wl)
    pvdf = load_solar(cfg)["pv"]
    pv, pvidx = pvdf.to_numpy(), pvdf.index
    D, R, Wp = wl.D.to_numpy(), wl.R.to_numpy(), wl.Wpre.to_numpy()
    H = cfg.horizon
    do, po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
    ppos = {int(o): i for i, o in enumerate(po)}
    rng = np.random.default_rng(11)
    dva = do[(do >= 4 * SPD) & (do + H <= 5 * SPD)]
    days = np.load(FC / "pv_days_val2022.npy")
    t = rng.choice(dva, n_inst)
    p = rng.choice(days, n_inst) * SPD + t % SPD
    inst = Instances(sysm, D, R, Wp, pv, t, p, device=DEV)
    corr = np.load(FC / "copula_corr.npy")
    U = deployed_uniforms(corr, cfg.n_scenarios, sysm.K, DEV, torch.float32)
    kwp = torch.as_tensor(sysm.pv_kwp, dtype=torch.float32, device=DEV)
    m32 = Model(sysm, DEV, torch.float32)
    m64 = Model(sysm, DEV, torch.float64)
    dpos = {int(o): i for i, o in enumerate(do)}
    di = np.array([dpos[int(x)] for x in t])
    pi = np.array([ppos.get(int(x), -1) for x in p])
    methods = ["persist", "lgbm", "chronos_zs", "chronos_ft", "cal"]
    wq_s, wp_s = inst.plan_w(cfg.n_scenarios)
    d64 = lambda a: a.double()
    S = cfg.n_scenarios
    Do, PVo, wqo, wpo = inst.oracle_inputs()
    ins = {"oracle": (Do.expand(-1, S, -1), PVo.expand(-1, S, -1, -1), wqo.expand(-1, S, -1), wpo.expand(-1, S, -1))}
    for mth in methods:
        qD = torch.as_tensor(np.load(FC / f"demand_{mth}.npy")[di], device=DEV)
        qPall = np.load(FC / f"pv_{mth}.npy", mmap_mode="r")
        qP = np.zeros((n_inst,) + qPall.shape[1:], np.float32)
        ok = pi >= 0
        qP[ok] = qPall[pi[ok]]
        D_s, PV_s = scenarios(qD.float(), torch.as_tensor(qP, device=DEV), U, kwp)
        ins[mth] = (D_s, PV_s, wq_s, wp_s)
    names = list(ins)
    cat = lambda j: torch.cat([ins[k][j] for k in names])
    D_all, PV_all, wq_all, wp_all = cat(0), cat(1), cat(2), cat(3)
    rep = lambda a: a.repeat(len(names), *[1] * (a.dim() - 1))
    n0, lb = rep(inst.n0), rep(inst.lb)
    real = [rep(a).double() for a in (inst.D, inst.wq, inst.wp, inst.PV)]
    rows = []
    for tau in taus:
        pl = SmoothPlanner(m32, tau=tau)
        x = pl.solve(n0, lb, D_all, PV_all, wq_all, wp_all)
        xi = pl.integer_plan(x, n0, lb, D_all, PV_all, wq_all, wp_all)
        ncont = torch.cat([n0[:, None], x], 1).double()
        nint = torch.cat([n0[:, None], xi], 1).double()
        sur = rollout(m64, ncont, *real, tau=tau, parallel=True)      # training surrogate
        sint = rollout(m64, nint, *real, tau=tau, parallel=True)
        ex = rollout(m64, nint, *real, tau=None)                       # exact (sequential, backlog)
        for b, mth in enumerate(names):
            sl = slice(b * n_inst, (b + 1) * n_inst)
            for i in range(n_inst):
                rows.append(dict(tau=tau, method=mth, inst=i, t=int(t[i]), p=int(p[i]),
                                 pv_date=str(pvidx[int(p[i])].date()),
                                 **{f"sur_{k}": float(sur[k][sl][i]) for k in TERMS + ("cost",)},
                                 **{f"sint_{k}": float(sint[k][sl][i]) for k in TERMS + ("cost",)},
                                 **{f"ex_{k}": float(ex[k][sl][i]) for k in TERMS + ("cost",)}))
        log(f"tau {tau} done")
    df = pd.DataFrame(rows)
    # regrets vs the oracle plan of the same tau / instance
    orc = df[df.method == "oracle"].set_index(["tau", "inst"])
    for pre in ("sur", "sint", "ex"):
        df[f"{pre}_regret"] = df[f"{pre}_cost"].to_numpy() - orc.loc[list(zip(df.tau, df.inst)), f"{pre}_cost"].to_numpy()
    df.to_parquet(OUT / "step1_calibration_instances.parquet")
    summ = []
    for tau, d in df.groupby("tau"):
        nd = d[d.method != "oracle"]
        for q in TERMS + ("cost", "regret"):
            for pre, lab in (("sur", "surrogate(continuous plan)"), ("sint", "surrogate(integer plan)")):
                a, b = nd[f"{pre}_{q}"].to_numpy(), nd[f"ex_{q}"].to_numpy()
                if np.std(a) < 1e-12 or np.std(b) < 1e-12:
                    continue
                slope, icpt = np.polyfit(a, b, 1)
                summ.append(dict(tau=tau, quantity=q, compare=lab, pearson=pearsonr(a, b)[0],
                                 spearman=spearmanr(a, b).correlation, mean_surrogate=a.mean(), mean_exact=b.mean(),
                                 rel_bias=(a.mean() - b.mean()) / max(abs(b.mean()), 1e-9), ols_slope=slope, ols_intercept=icpt))
        mr = nd.groupby("method")[["sur_regret", "ex_regret"]].mean()
        summ.append(dict(tau=tau, quantity="method_mean_regret", compare="surrogate(continuous plan)",
                         spearman=spearmanr(mr.sur_regret, mr.ex_regret).correlation,
                         pearson=pearsonr(mr.sur_regret, mr.ex_regret)[0]))
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "step1_surrogate_calibration.csv", index=False)
    print(s.round(4).to_string())
    print(df.groupby(["tau", "method"])[["sur_regret", "ex_regret", "ex_slo", "ex_grid"]].mean().round(4).to_string())




def choose():
    """tau = best validation regret Spearman among tau values passing the fixed in advance gradient
    criteria (results_v2/); SLO-term scale overall and per season
    -> results_v2/step1_slo_scale_by_season.csv."""
    import json
    s = pd.read_csv(OUT / "step1_surrogate_calibration.csv")
    c = s[s["compare"] == "surrogate(continuous plan)"]
    passing = []
    for f in sorted(OUT.glob("step1_gradcheck_tau*_summary.json")):
        g = json.loads(f.read_text())
        ok = g["pearson"] >= 0.90 and g["sign_agreement"] >= 0.90 and 0.80 <= g["ols_slope_fd_on_ift"] <= 1.25
        print(f"gradient check tau={g['tau']}: pearson {g['pearson']:.3f} sign {g['sign_agreement']:.3f} "
              f"slope {g['ols_slope_fd_on_ift']:.3f} -> {'PASS' if ok else 'fail'}")
        if ok:
            passing.append(float(g["tau"]))
    if not passing:
        print("no tau passes the gradient criteria: stop (do not proceed to Step 2)")
        return None
    r = c[(c.quantity == "regret") & (c.tau.isin(passing))].sort_values(["spearman", "tau"])
    best = r.spearman.max()
    tau = float(r[r.spearman >= best - 0.005].tau.max())
    d = pd.read_parquet(OUT / "step1_calibration_instances.parquet")
    d = d[(d.tau == tau) & (d.method != "oracle")].copy()
    mon = pd.to_datetime(d.pv_date).dt.month
    d["season"] = np.select([mon.isin([12, 1, 2]), mon.isin([3, 4, 5]), mon.isin([6, 7, 8])],
                            ["DJF (winter)", "MAM (spring)", "JJA (summer)"], "SON (autumn)")
    rng = np.random.default_rng(0)
    rows = []
    for sea, g in list(d.groupby("season")) + [("all", d)]:
        ratio = g.ex_slo.sum() / g.sur_slo.sum()
        ids = g.inst.unique()                                    # bootstrap over instances (all methods kept)
        bs = []
        for _ in range(2000):
            pick = rng.choice(ids, len(ids))
            gg = g.set_index("inst").loc[pick]
            bs.append(gg.ex_slo.sum() / gg.sur_slo.sum())
        rows.append(dict(season=sea, n_instances=len(ids), n_pv_days=g.pv_date.nunique(), slo_scale=ratio,
                         ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975),
                         mean_exact_slo=g.ex_slo.mean(), mean_surrogate_slo=g.sur_slo.mean()))
    sea = pd.DataFrame(rows)
    sea.to_csv(OUT / "step1_slo_scale_by_season.csv", index=False)
    print(sea.round(4).to_string())
    out = dict(tau=tau, slo_scale=float(sea[sea.season == "all"].slo_scale.iloc[0]), passing_taus=passing,
               rule="tau = argmax validation Spearman(surrogate regret, exact regret) among tau passing the "
                    "fixed in advance gradient criteria (ties within 0.005 -> larger tau); slo_scale = sum exact "
                    "SLO term / sum surrogate SLO term at that tau (validation)")
    (OUT / "step1_calibration_choice.json").write_text(json.dumps(out, indent=1))
    print(out)
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["choose"]:
        main()
    choose()
