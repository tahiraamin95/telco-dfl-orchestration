"""Step 1 (after fixes A and B): gradient checks, criteria in results_v2/.

From one set of solves this script reports
  * the ORIGINAL check unchanged (results_v2/): eps = 1, pairs with
    |FD| > 1e-3 max |FD| for sign agreement, Pearson >= 0.9, sign >= 0.9, slope 0.8-1.25;
  * the REDESIGNED check (C): eps in {1, 0.3, 0.1}, per-instance solver-noise floor, noise filter
    |r+ - r-| > 3 sigma_i, cliff share, pass/fail judged at eps = 0.1 on kept pairs, fail if > 20 %
    of pairs are excluded;
  * the DESCENT check (D, final draw only): 3 % step along the negative IFT gradient of each
    instance's forecast; exact regret (committed integer plans, exact cost) before vs after.
Validation data only. float64. Usage:
  s1_gradcheck_v2.py screen 0.01 0.03 0.1 0.3 -> screening draw (seed 5, 64 x 2), per tau
  s1_gradcheck_v2.py final <tau> -> final draw (seed 6, 128 x 3) + descent check
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC, OUT  # noqa: E402
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch.forecast import QL, SPD  # noqa: E402
from teleorch.system import system_from_workload  # noqa: E402
from teleorch.v2.cost import Model, rollout  # noqa: E402
from teleorch.v2.dfl import Regret  # noqa: E402
from teleorch.v2.instances import Instances, deployed_uniforms, scenarios  # noqa: E402

DEV, DT = "cuda", torch.float64
EPS = (1.0, 0.3, 0.1)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def slo_scale_for(tau):
    s = pd.read_csv(OUT / "step1_surrogate_calibration.csv")
    r = s[(s["compare"] == "surrogate(continuous plan)") & (s.quantity == "slo") & (np.isclose(s.tau, tau))].iloc[0]
    return float(r.mean_exact / r.mean_surrogate)


def metrics(ift, fd):
    out = dict(n=len(fd))
    if len(fd) < 3:
        return out
    big = np.abs(fd) > 1e-3 * np.abs(fd).max()
    out.update(pearson=pearsonr(ift, fd)[0], spearman=spearmanr(ift, fd).correlation,
               sign_agreement=float(np.mean(np.sign(ift[big]) == np.sign(fd[big]))),
               ols_slope_fd_on_ift=float(np.polyfit(ift, fd, 1)[0]))
    return out


def passes(mm):
    return bool(mm.get("pearson", 0) >= 0.90 and mm.get("sign_agreement", 0) >= 0.90
                and 0.80 <= mm.get("ols_slope_fd_on_ift", 0) <= 1.25)


def setup(seed, n_inst):
    cfg = Config()
    wl = load_workload(cfg)
    sysm = system_from_workload(cfg, wl)
    pv = load_solar(cfg)["pv"].to_numpy()
    D, R, Wp = wl.D.to_numpy(), wl.R.to_numpy(), wl.Wpre.to_numpy()
    H = cfg.horizon
    do, po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
    ppos = {int(o): i for i, o in enumerate(po)}
    dpos = {int(o): i for i, o in enumerate(do)}
    rng = np.random.default_rng(seed)
    dva = do[(do >= 4 * SPD) & (do + H <= 5 * SPD)]
    days = np.load(FC / "pv_days_val2022.npy")
    t, p = [], []
    while len(t) < n_inst:                                     # daytime instances, as the first check
        tt = int(rng.choice(dva))
        pp = int(rng.choice(days)) * SPD + tt % SPD
        if pp in ppos and pv[pp:pp + H].max() > 0.05:
            t.append(tt)
            p.append(pp)
    t, p = np.array(t), np.array(p)
    inst = Instances(sysm, D, R, Wp, pv, t, p, device=DEV, dtype=DT)
    qD0 = torch.as_tensor(np.load(FC / "demand_chronos_zs.npy")[[dpos[int(x)] for x in t]], dtype=DT, device=DEV)
    qP0 = torch.as_tensor(np.load(FC / "pv_chronos_zs.npy", mmap_mode="r")[[ppos[int(x)] for x in p]], dtype=DT, device=DEV)
    U = deployed_uniforms(np.load(FC / "copula_corr.npy"), cfg.n_scenarios, sysm.K, DEV, DT)
    kwp = torch.as_tensor(sysm.pv_kwp, dtype=DT, device=DEV)
    return cfg, sysm, inst, qD0, qP0, U, kwp, t, p


def directions(qD0, qP0, K, n_inst, n_dir):
    """Same structured random directions as the first check (seeds 100 + d)."""
    Qc = torch.as_tensor(QL - 0.5, dtype=DT, device=DEV)
    lo = (Qc < 0).to(DT)
    out = []
    for d in range(n_dir):
        g = torch.Generator(device="cpu").manual_seed(100 + d)
        z = lambda *s: torch.randn(*s, generator=g, dtype=DT).to(DEV)
        q50D = qD0[..., 10:11]
        aD, bl, bu = 0.03 * z(n_inst, 1, 1), 0.10 * z(n_inst, 1, 1), 0.10 * z(n_inst, 1, 1)
        dD = aD * q50D + (bl * lo + bu * (1 - lo)) * (qD0 - q50D)
        q50P = qP0[..., 10:11]
        aP, cl, cu = 0.03 * z(n_inst, K, 1, 1), 0.10 * z(n_inst, K, 1, 1), 0.10 * z(n_inst, K, 1, 1)
        dP = aP * (q50P + 0.02) + (cl * lo + cu * (1 - lo)) * (qP0 - q50P)
        out.append((dD, torch.where(qP0[..., -1:] > 1e-6, dP, torch.zeros_like(dP))))
    return out


def exact_regret(reg, inst, qD, qP, U, kwp, xo_int, c_or_exact):
    """Exact regret of the committed integer plan from forecast quantiles (qD, qP)."""
    pl, m = reg.pl, reg.m
    D_s, PV_s = scenarios(qD, qP, U, kwp)
    wq, wp = inst.plan_w(D_s.shape[1])
    x = pl.solve(inst.n0, inst.lb, D_s, PV_s, wq, wp)
    xi = pl.integer_plan(x, inst.n0, inst.lb, D_s, PV_s, wq, wp)
    n = torch.cat([inst.n0[:, None], xi], 1)
    return rollout(m, n, inst.D, inst.wq, inst.wp, inst.PV, tau=None)["cost"] - c_or_exact


def run(tau, seed, n_inst, n_dir, tag, descent):
    cfg, sysm, inst, qD0, qP0, U, kwp, t, p = setup(seed, n_inst)
    scale = slo_scale_for(tau)
    m = Model(sysm, DEV, DT)
    reg = Regret(m, tau=tau, slo_scale=scale)
    pl = reg.pl
    xo, c_or = reg.oracle(inst)
    log(f"tau {tau}: oracle solved (slo_scale {scale:.4f})")
    qD = qD0.clone().requires_grad_(True)
    qP = qP0.clone().requires_grad_(True)
    D_s, PV_s = scenarios(qD, qP, U, kwp)
    r, x_star = reg(D_s, PV_s, inst, c_or, grad=True)
    r.sum().backward()
    gD, gP = qD.grad.detach(), qP.grad.detach()
    r = r.detach()
    # solver-noise floor at the unperturbed forecast
    with torch.no_grad():
        Ds0, Ps0 = scenarios(qD0, qP0, U, kwp)
        r_w, _ = reg(Ds0, Ps0, inst, c_or, x_warm=x_star, grad=False)
        gen = torch.Generator(device="cpu").manual_seed(seed + 50)
        xp = pl.project(x_star + (torch.rand(x_star.shape, generator=gen, dtype=DT) * 3 - 1.5).to(DEV), inst.n0, inst.lb)
        r_p, _ = reg(Ds0, Ps0, inst, c_or, x_warm=xp, grad=False)
    sigma = torch.maximum((r_w - r).abs(), (r_p - r).abs())
    log(f"IFT gradients + noise floor done; median sigma {sigma.median().item():.4f}, median regret {r.median().item():.3f}")
    rows = []
    for d, (dD, dP) in enumerate(directions(qD0, qP0, sysm.K, n_inst, n_dir)):
        ift = (gD * dD).sum((1, 2)) + (gP * dP).sum((1, 2, 3))
        rec = dict()
        for eps in EPS:
            rr = []
            for sgn in (1.0, -1.0):
                Ds, Ps = scenarios(qD0 + sgn * eps * dD, (qP0 + sgn * eps * dP).clamp(min=0), U, kwp)
                with torch.no_grad():
                    rv, _ = reg(Ds, Ps, inst, c_or, x_warm=x_star, grad=False)
                rr.append(rv)
            rec[eps] = (rr[0] - rr[1])
        for i in range(n_inst):
            row = dict(direction=d, inst=i, t=int(t[i]), p=int(p[i]), regret=float(r[i]), sigma=float(sigma[i]),
                       ift=float(ift[i]))
            for eps in EPS:
                row[f"diff_{eps}"] = float(rec[eps][i])
                row[f"fd_{eps}"] = float(rec[eps][i] / (2 * eps))
            rows.append(row)
        log(f"direction {d} done")
    df = pd.DataFrame(rows)
    # ---- original check, unchanged
    orig = metrics(df.ift.to_numpy(), df["fd_1.0"].to_numpy())
    orig["pass"] = passes(orig)
    # ---- redesigned check
    red = {}
    for eps in EPS:
        keep = df[f"diff_{eps}"].abs() > 3 * df.sigma
        mm = metrics(df.ift[keep].to_numpy(), df[f"fd_{eps}"][keep].to_numpy())
        mm["excluded_share"] = float(1 - keep.mean())
        mm["n_excluded"] = int((~keep).sum())
        red[str(eps)] = mm
    keep01 = df["diff_0.1"].abs() > 3 * df.sigma
    cliff = (df["fd_1.0"] - df["fd_0.1"]).abs() > 0.5 * df["fd_0.1"].abs()
    df["kept_eps0.1"] = keep01
    df["cliff"] = cliff & keep01
    red["cliff_share_of_kept"] = float(cliff[keep01].mean()) if keep01.any() else None
    r01 = red["0.1"]
    red["pass"] = bool(passes(r01) and r01["excluded_share"] <= 0.20)
    out = dict(tau=tau, seed=seed, n_inst=n_inst, n_dir=n_dir, slo_scale=scale, solver_iters=pl.iters,
               median_noise_sigma=float(sigma.median()), original_check=orig, redesigned_check=red)
    # ---- descent check
    if descent:
        with torch.no_grad():
            Do, PVo, wqo, wpo = inst.oracle_inputs()
            xo_i = pl.integer_plan(xo, inst.n0, inst.lb, Do, PVo, wqo, wpo)
            c_or_ex = rollout(m, torch.cat([inst.n0[:, None], xo_i], 1), inst.D, inst.wq, inst.wp, inst.PV, tau=None)["cost"]
            r0 = exact_regret(reg, inst, qD0, qP0, U, kwp, xo_i, c_or_ex)
            desc = {}
            for step in (0.03, 0.01, 0.10):
                nD = gD.flatten(1).norm(dim=1).clamp(min=1e-30)[:, None, None]
                nP = gP.flatten(1).norm(dim=1).clamp(min=1e-30)[:, None, None, None]
                sD = torch.where(gD.flatten(1).norm(dim=1)[:, None, None] > 0, step * qD0.flatten(1).norm(dim=1)[:, None, None] * gD / nD, torch.zeros_like(gD))
                sP = torch.where(gP.flatten(1).norm(dim=1)[:, None, None, None] > 0, step * qP0.flatten(1).norm(dim=1)[:, None, None, None] * gP / nP, torch.zeros_like(gP))
                qD1 = torch.cummax(qD0 - sD, -1).values
                qP1 = torch.cummax((qP0 - sP).clamp(min=0), -1).values
                r1 = exact_regret(reg, inst, qD1, qP1, U, kwp, xo_i, c_or_ex)
                ch = (r1 - r0).cpu().numpy()
                desc[str(step)] = dict(share_decreased=float(np.mean(ch < -1e-9)), share_unchanged=float(np.mean(np.abs(ch) <= 1e-9)),
                                       share_increased=float(np.mean(ch > 1e-9)), median_change=float(np.median(ch)),
                                       mean_change=float(np.mean(ch)), median_exact_regret_before=float(np.median(r0.cpu().numpy())))
                if step == 0.03:
                    df_d = pd.DataFrame(dict(inst=np.arange(n_inst), exact_regret_before=r0.cpu().numpy(), exact_regret_after=r1.cpu().numpy()))
                    df_d.to_csv(OUT / f"step1_descent{tag}.csv", index=False)
                log(f"descent step {step}: {desc[str(step)]}")
            desc["pass"] = bool(desc["0.03"]["share_decreased"] >= 0.80)
            out["descent_check"] = desc
    df.to_csv(OUT / f"step1_gradcheck_v2{tag}.csv", index=False)
    (OUT / f"step1_gradcheck_v2{tag}_summary.json").write_text(json.dumps(out, indent=1, default=float))
    log(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "screen":
        for tv in map(float, sys.argv[2:]):
            run(tv, seed=5, n_inst=64, n_dir=2, tag=f"_screen_tau{tv}", descent=False)
    elif mode == "final":
        tv = float(sys.argv[2])
        run(tv, seed=6, n_inst=128, n_dir=3, tag="_final", descent=True)
