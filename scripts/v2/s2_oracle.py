"""Step 2 oracle OR, closed loop: perfect demand, PV and request
sizes over the horizon; per step the MILP (S = 1, 60 s, 1 thread, LP-phase cuts as P1) with MIP start = the
practical-planner oracle plan (R1 start rule, seed 0); the better of the two plans by exact horizon cost is
committed (as the oracle cost of the training checks). Plan Guard and realisation as s2_eval.
The PP plans run on the GPU in this process (one GPU job); the MILPs in a CPU process pool.
Usage: s2_oracle.py test [n_windows] -> results_v2/ft/f<fold>/oracle_test.csv (fast track: fold from env S2_FOLD,
13 solar weeks via s2_eval.windows_ft)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_training_checks as T  # noqa: E402
from s2_eval import (DEV, DT, FOLD, MAX_KEYS, OUTF, STEP_KEYS, SUM_KEYS, append_steps, finalise, log, make_env, min_on_lb,  # noqa: E402
                     realise, step_frame, steps_path, windows_ft)  # noqa: E402
from teleorch.simulator import initial_allocation  # noqa: E402


def w_milp(d):
    """MILP oracle step (worker): returns the committed plan (H-1, K), its exact cost and the MILP gap."""
    n0, lb = d["n0"], d["lb"]
    pl = T._W["Planner"](T._W["sys"], T._W["net"], threads=1, time_limit=60.0, mip_gap=1e-4, max_rounds=0, lp_rounds=10)
    full = np.concatenate([n0[None], d["x_pp"]], 0)
    r = pl.solve(n0, lb, d["D"].reshape(1, -1, 1), d["PV"][None], d["wq"], d["wp"], warm=full)
    c_pp = T._exact(n0, d["x_pp"], d["D"], d["PV"], d["wq"], d["wp"])
    c_m = T._exact(n0, r.x[1:], d["D"], d["PV"], d["wq"], d["wp"]) if r.x is not None else np.inf
    x = r.x[1:] if c_m < c_pp else d["x_pp"]
    return dict(i=d["i"], x=x, c=min(c_pp, c_m), milp_better=bool(c_m < c_pp), gap=float(r.gap), status=r.status)


def run_oracle(env, wins, workers=13):            # 13 = one MILP per window: one 60 s round per step
    cfg, sys_, H, K = env.cfg, env.sys, env.H, env.K
    Ln = len(wins)
    t0, t1 = wins[0]["t0"], wins[0]["t1"]
    nmax = torch.as_tensor(sys_.nmax, dtype=DT, device=DEV)
    ramp = torch.as_tensor(env.ramp, dtype=DT, device=DEV)
    n_init = np.stack([initial_allocation(sys_, env.D[t0 - 1]) for _ in wins])
    hist = torch.as_tensor(np.repeat(n_init[:, None], 2, 1), dtype=DT, device=DEV)
    backlog = torch.zeros(Ln, dtype=torch.float64, device=DEV)
    acc = {k: np.zeros(Ln) for k in SUM_KEYS + MAX_KEYS}
    steps = {k: [] for k in STEP_KEYS}                                 # per-step log
    gaps, better, statuses = [], [], []
    ex = ProcessPoolExecutor(workers, initializer=T._init)
    nT = len(env.D)
    for t in range(t0, t1):
        n_t = hist[:, -1]
        lbt = min_on_lb(hist, cfg)
        if t + 1 < t1:
            idx = np.minimum(np.arange(t, t + H), nT - 1)
            Dh = env.D[idx]
            wqh, wph = env.D[idx] / np.maximum(env.R[idx], 1e-9), env.Wp[idx] / np.maximum(env.R[idx], 1e-9)
            PVh = np.stack([env.pv[w["p0"] + (idx - t0)] * sys_.pv_kwp for w in wins])            # (L, H, K)
            lb = torch.ones(Ln, H - 1, K, dtype=DT, device=DEV)
            lb[:, 0] = torch.minimum(lbt, nmax)
            S = 16
            f = lambda a: torch.as_tensor(a, dtype=DT, device=DEV)
            x_pp = T.pp_plans(n_t, lb, f(np.broadcast_to(Dh, (Ln, S, H)).copy()),
                              f(np.broadcast_to(PVh[:, None], (Ln, S, H, K)).copy()),
                              f(np.broadcast_to(wqh, (Ln, S, H)).copy()), f(np.broadcast_to(wph, (Ln, S, H)).copy()), r1_seed=0)
            items = [dict(i=i, n0=n_t[i].cpu().numpy().astype(float), lb=lb[i].cpu().numpy().astype(float), x_pp=x_pp[i],
                          D=Dh.astype(float), PV=PVh[i].astype(float), wq=wqh.astype(float), wp=wph.astype(float))
                     for i in range(Ln)]
            res = sorted(ex.map(w_milp, items), key=lambda r: r["i"])
            gaps.append([r["gap"] for r in res])
            better.append([r["milp_better"] for r in res])
            statuses += [r["status"] for r in res]
            new = torch.as_tensor(np.stack([r["x"][0] for r in res]), dtype=DT, device=DEV)
            lo = torch.maximum(lbt, n_t - ramp)
            hi = torch.maximum(torch.minimum(nmax, n_t + ramp), lo)
            nxt = torch.minimum(torch.maximum(torch.round(new), lo), hi)
        else:
            nxt = n_t.clone()
        g = lambda a: torch.as_tensor(np.full(Ln, a), dtype=torch.float64, device=DEV)
        wq, wp = env.D[t] / max(env.R[t], 1e-9), env.Wp[t] / max(env.R[t], 1e-9)
        PV = torch.as_tensor(np.stack([env.pv[w["p0"] + (t - t0)] * sys_.pv_kwp for w in wins]), dtype=torch.float64, device=DEV)
        o, backlog = realise(env, n_t, nxt, g(env.D[t]), g(env.R[t]), g(wq), g(wp), PV, backlog)
        for k in SUM_KEYS:
            acc[k] += o[k].cpu().numpy()
        for k in MAX_KEYS:
            acc[k] = np.maximum(acc[k], o[k].cpu().numpy())
        for k in STEP_KEYS:
            steps[k].append(o[k].cpu().numpy().astype(np.float64))
        hist = torch.stack([n_t, nxt], 1)
        if (t - t0) % 8 == 7:
            log(f"oracle step {t - t0 + 1}/{t1 - t0}; median MILP gap so far {np.median(gaps):.4f}")
    ex.shutdown()
    G, B = np.array(gaps), np.array(better)
    rows = []
    for i, w in enumerate(wins):
        r = finalise({k: float(acc[k][i]) for k in acc})
        r.update(method="OR", fc=None, margin=0.0, cvar=0.0, reserve=False, seed=0, policy="R1", window=w["wid"],
                 pv_date=w["pv_date"], milp_gap_median=float(np.median(G[:, i])), milp_gap_p90=float(np.quantile(G[:, i], .9)),
                 milp_better_share=float(B[:, i].mean()))
        rows.append(r)
    log(f"MILP statuses: {pd.Series(statuses).value_counts().to_dict()}")
    df = pd.DataFrame(rows)
    df.attrs["steps"] = step_frame(rows, steps, t0)
    return df


if __name__ == "__main__":
    env = make_env()
    W = windows_ft(env, sys.argv[1], FOLD)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    OUTF.mkdir(parents=True, exist_ok=True)
    out = OUTF / f"oracle_{sys.argv[1]}{'' if n is None else '_smoke'}.csv"
    if out.exists():
        log(f"{out} exists; skipping")
        sys.exit(0)
    df = run_oracle(env, W[:n])
    df["fold"] = FOLD
    sp = steps_path(out)
    if sp.exists():
        sp.unlink()                                                   # stale steps of an interrupted run
    append_steps(out, df.attrs.pop("steps"))
    df.to_csv(out, index=False)
    log(df[["window", "kwh_per_1k_slo_req", "slo_attainment", "cost", "milp_gap_median"]].to_string())
