"""Shared validation setup for the Step 1 scripts (validation data only)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from teleorch.config import RESULTS, Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch.forecast import SPD  # noqa: E402
from teleorch.system import system_from_workload  # noqa: E402
from teleorch.v2.instances import Instances, deployed_uniforms, scenarios  # noqa: E402

FC = RESULTS / "forecasts"
OUT = Path(__file__).resolve().parents[2] / "results_v2"
METHODS = ["persist", "lgbm", "chronos_zs", "chronos_ft", "cal"]


def val_setup(n_inst=384, seed=11, device="cuda", dtype=torch.float32, methods=METHODS, t=None, p=None):
    """Validation instances (day 4 x held-out 2022 PV days) and, per forecaster + oracle, planner inputs
    stacked along the batch: returns dict(cfg, sys, inst, names, n0, lb, D, PV, wq, wp, real)."""
    cfg = Config()
    wl = load_workload(cfg)
    sysm = system_from_workload(cfg, wl)
    pvdf = load_solar(cfg)["pv"]
    pv = pvdf.to_numpy()
    D, R, Wp = wl.D.to_numpy(), wl.R.to_numpy(), wl.Wpre.to_numpy()
    H = cfg.horizon
    do, po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
    ppos = {int(o): i for i, o in enumerate(po)}
    dpos = {int(o): i for i, o in enumerate(do)}
    rng = np.random.default_rng(seed)
    dva = do[(do >= 4 * SPD) & (do + H <= 5 * SPD)]
    days = np.load(FC / "pv_days_val2022.npy")
    if t is None:                       # default draw (unchanged); explicit (t, p) for rolling protocols
        t = rng.choice(dva, n_inst)
        p = rng.choice(days, n_inst) * SPD + t % SPD
    t, p = np.asarray(t), np.asarray(p)
    n_inst = len(t)
    inst = Instances(sysm, D, R, Wp, pv, t, p, device=device, dtype=dtype)
    S = cfg.n_scenarios
    U = deployed_uniforms(np.load(FC / "copula_corr.npy"), S, sysm.K, device, dtype)
    kwp = torch.as_tensor(sysm.pv_kwp, dtype=dtype, device=device)
    di = np.array([dpos[int(x)] for x in t])
    pi = np.array([ppos.get(int(x), -1) for x in p])
    wq_s, wp_s = inst.plan_w(S)
    Do, PVo, wqo, wpo = inst.oracle_inputs()
    ins = {"oracle": (Do.expand(-1, S, -1), PVo.expand(-1, S, -1, -1), wqo.expand(-1, S, -1), wpo.expand(-1, S, -1))}
    for mth in methods:
        qD = torch.as_tensor(np.load(FC / f"demand_{mth}.npy")[di], dtype=dtype, device=device)
        qPall = np.load(FC / f"pv_{mth}.npy", mmap_mode="r")
        qP = np.zeros((n_inst,) + qPall.shape[1:], np.float32)
        ok = pi >= 0
        qP[ok] = qPall[pi[ok]]
        D_s, PV_s = scenarios(qD, torch.as_tensor(qP, dtype=dtype, device=device), U, kwp)
        ins[mth] = (D_s, PV_s, wq_s, wp_s)
    names = list(ins)
    cat = lambda j: torch.cat([ins[k][j] for k in names])
    rep = lambda a: a.repeat(len(names), *[1] * (a.dim() - 1))
    return dict(cfg=cfg, sys=sysm, inst=inst, names=names, n_inst=n_inst, t=t, p=p, pvidx=pvdf.index,
                n0=rep(inst.n0), lb=rep(inst.lb), D=cat(0), PV=cat(1), wq=cat(2), wp=cat(3),
                real=[rep(a) for a in (inst.D, inst.wq, inst.wp, inst.PV)])
