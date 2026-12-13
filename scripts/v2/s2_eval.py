"""Step 2 closed-loop evaluator.

A lane = (method config, window). Lanes are batched on the GPU and rolled over the 96 steps of a day:
per step t, every forecast lane builds S = 16 scenarios from its quantiles (deployed copula uniforms),
applies its margin (and adaptive reserve), plans with the practical planner (restart policy R1 / R3),
the Plan Guard commits the replicas ready at t + 1, and step t is realised with the shared routing
problem (GPU router; check P0) on the realised demand + one-step backlog, PV and request sizes, with
the exact accounting of teleorch/v2/cost.step (Erlang-C tail, backlog then dropped).
M0 (reactive) lanes skip the planner. The oracle (OR) is in s2_oracle.py (MILP, CPU).
"""
from __future__ import annotations

import json
import math
import zlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC, OUT  # noqa: E402
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch.forecast import QL, SPD  # noqa: E402
from teleorch.simulator import initial_allocation  # noqa: E402
from teleorch.system import system_from_workload  # noqa: E402
from teleorch.v2.cost import Model, tail_at, tail_table  # noqa: E402
from teleorch.v2.instances import deployed_uniforms, scenarios  # noqa: E402
from teleorch.v2.practical import PracticalPlanner  # noqa: E402

torch.use_deterministic_algorithms(True, warn_only=True)
DEV, DT = os.environ.get("S2_DEV", "cuda"), torch.float32         # S2_DEV=cpu: CPU smoke tests only
FC2 = OUT / "forecasts"
FT = FC2 / "ft"
MARGINS_FT = (0.0, 0.1, 0.2)
MARGINS_TEST = (-0.3, -0.2, -0.1) + MARGINS_FT                        # test grid of M4-M7
MARGINS_TEST_M4M6 = tuple(sorted(MARGINS_TEST + (-0.05,)))           # M4-M6 add -0.05; M7 keeps MARGINS_TEST
FOLD = int(os.environ.get("S2_FOLD", "6"))                         # fast track fold (test day); 6 = pilot
OUTF = OUT / "ft" / f"f{FOLD}"                                      # per-fold closed-loop results
PILOT = OUT / "ft" / "f6"
MED = int(np.argmin(abs(QL - 0.5)))
MARGINS = (0.0, 0.05, 0.1, 0.2, 0.3)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------- data / windows
class Env:
    def __init__(self):
        from p3_runtime import PP_KW
        cfg = Config()
        if os.environ.get("S2_WARM_FRAC"):                              # warm-up sensitivity: planner AND closed loop
            import dataclasses as dc
            cfg = dc.replace(cfg, warm_frac=float(os.environ["S2_WARM_FRAC"]))
        if os.environ.get("S2_PV_RATIO"):                               # solar-share sensitivity: PV sizing (truth + forecasts)
            import dataclasses as dc
            cfg = dc.replace(cfg, pv_ratio=float(os.environ["S2_PV_RATIO"]))
        if os.environ.get("S2_CFG"):                                    # model sensitivities: JSON of Config fields
            import dataclasses as dc
            import json as _json
            kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in _json.loads(os.environ["S2_CFG"]).items()}
            cfg = dc.replace(cfg, **kw)
        self.cfg = cfg
        if os.environ.get("S2_SPEED_SCALE"):                            # throughput sensitivity: replica speed x a, power per
            import dataclasses as dc                                    # replica unchanged (e_dyn / a); fleet, capacity tables, budgets
            import teleorch.system as tsys                              # and PV sizing all rebuilt from the scaled speed
            a_ = float(os.environ["S2_SPEED_SCALE"])
            tsys.SITES = tuple(dc.replace(s_, gpu=dc.replace(s_.gpu, speed=a_ * s_.gpu.speed)) for s_ in tsys.SITES)
        wl = self.wl = load_workload(cfg)
        self.sys = system_from_workload(cfg, wl)
        if os.environ.get("S2_IDLE_SCALE"):                             # idle power x a, full-load power unchanged
            import dataclasses as dc
            a = float(os.environ["S2_IDLE_SCALE"])
            s_ = self.sys
            self.sys = dc.replace(s_, p_idle=a * s_.p_idle, e_dyn=s_.e_dyn + (1 - a) * s_.p_idle / s_.speed)
        self.D, self.R, self.Wp = wl.D.to_numpy(), wl.R.to_numpy(), wl.Wpre.to_numpy()
        sol = load_solar(cfg)
        self.pvdf = sol["pv"]
        self.pv = self.pvdf.to_numpy()
        self.do, self.po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
        self.dpos = {int(o): i for i, o in enumerate(self.do)}
        self.ppos = {int(o): i for i, o in enumerate(self.po)}
        self.m = Model(self.sys, DEV, DT)
        self.pp = PracticalPlanner(self.m, **PP_KW)
        self.H, self.K, self.S = cfg.horizon, self.sys.K, cfg.n_scenarios
        self.U = deployed_uniforms(np.load(FC / "copula_corr.npy"), self.S, self.K, DEV, DT)
        if os.environ.get("S2_SCEN_RHO"):                               # (review A): latent normal scores follow an AR(1) over
            from scipy.stats import norm as _n                          # the lead times (lag-1 correlation rho), cross-series copula
            rho = float(os.environ["S2_SCEN_RHO"])                      # kept at each lead; lead 0 = the standard draws
            from teleorch.scenarios import latent_uniforms
            cr = np.load(FC / "copula_corr.npy")
            z = _n.ppf(np.clip(np.stack([latent_uniforms(self.S, cr, 1 + self.K, seed=h) for h in range(self.H)]), 1e-6, 1 - 1e-6))
            for h in range(1, self.H):
                z[h] = rho * z[h - 1] + np.sqrt(1 - rho ** 2) * z[h]
            self.U = torch.as_tensor(_n.cdf(z).transpose(1, 0, 2), dtype=DT, device=DEV)   # (S, H, 1+K)
        self.kwp = torch.as_tensor(self.sys.pv_kwp, dtype=DT, device=DEV)
        self.share = self.sys.nmax * self.sys.speed / np.sum(self.sys.nmax * self.sys.speed)
        self.ramp = np.maximum(2, np.round(cfg.max_ramp_frac * self.sys.nmax))
        self.fc = {}

    def pp_unaware(self):
        """planner of the start-up-UNAWARE ablation (v1 experiment._Unaware): its model has c_start = 0 and
        warm_frac = 0. Closed-loop accounting (realise) keeps the physical model and costs."""
        if getattr(self, "_pp_u", None) is None:
            import dataclasses as dc
            from p3_runtime import PP_KW
            cfg_u = dc.replace(self.cfg, c_start=0.0, warm_frac=0.0)
            self._pp_u = PracticalPlanner(Model(system_from_workload(cfg_u, self.wl), DEV, DT), **PP_KW)
        return self._pp_u

    def forecasts(self, name):
        if name not in self.fc and "/" in name:                         # fast track: "f<fold>/<key>" (step2_fasttrack.json)
            fold, key = name.split("/")
            dem = FT / fold / f"demand_{key}.npy"
            pvf = FT / fold / f"pv_{key}.npy"
            self.fc[name] = (np.load(dem, mmap_mode="r"), np.load(pvf if pvf.exists() else FT / f"pv_{key}.npy", mmap_mode="r"))
        if name not in self.fc:
            base = FC2 if (FC2 / f"demand_{name}.npy").exists() else FC
            self.fc[name] = (np.load(base / f"demand_{name}.npy", mmap_mode="r"),
                             np.load(base / f"pv_{name}.npy", mmap_mode="r"))
        return self.fc[name]


def windows(env, kind):
    """kind 'val' (day 5 x 26 PV days 2022) or 'test' (day 6 x 26 dates 2023). (wid, t0, t1, p0)."""
    if kind == "val":
        days = np.sort(np.load(FC / "pv_days_val2022.npy"))
        days = days[np.round(np.linspace(0, len(days) - 1, 26)).astype(int)]
        dates = [pd.Timestamp("2022-01-01", tz="UTC") + pd.Timedelta(days=int(d)) for d in days]
        day = 5
    else:
        dates = list(pd.date_range("2023-01-02", periods=26, freq="14D", tz="UTC"))
        day = 6
    t0, t1 = day * SPD, (day + 1) * SPD
    out = []
    for d in dates:
        p0 = int(np.searchsorted(env.pvdf.index, d)) + (t0 % SPD)
        out.append(dict(wid=f"{kind[0].upper()}{d:%Y%m%d}", t0=t0, t1=t1, p0=p0, pv_date=f"{d:%Y-%m-%d}"))
    return out


def windows_ft(env, kind, fold, n=13):
    """Fast track: kind 'val' = fold validation day x n validation PV days (2022 holdout, odd cycles, evenly spaced);
    'test' = fold test day x n dates of 2023 every 28 days. Day indices are absolute PV-record days."""
    from s2ft_base import FOLDS
    if kind == "val":
        days = np.sort(np.load(FT / "pv_days_val.npy"))
        days = days[np.round(np.linspace(0, len(days) - 1, n)).astype(int)]
        p0s = [int(d) * SPD for d in days]
        day = FOLDS[fold]["val"]
    else:
        dates = list(pd.date_range("2023-01-02", periods=n, freq="28D", tz="UTC"))
        p0s = [int(np.searchsorted(env.pvdf.index, d)) for d in dates]
        day = fold
    t0, t1 = max(day * SPD, int(np.min(env.do))), (day + 1) * SPD    # day 1: no demand origins before step 100
    out = []
    for p0 in p0s:
        d = env.pvdf.index[p0]
        out.append(dict(wid=f"{kind[0].upper()}{d:%Y%m%d}", t0=t0, t1=t1, p0=p0 + (t0 % SPD), pv_date=f"{d:%Y-%m-%d}"))
    return out


# ---------------------------------------------------------------------- solar-first check
SF_TOL_KWH = 0.01          # an event = avoidable grid energy > 10 Wh in the step (~0.04 % of mean step energy)


def solar_first(env, n, load, P, PV, wq, wp, iters=40):
    """Per step and lane: grid energy that could have been avoided by moving served load from sites drawing grid
    power to sites with unused PV AND spare ready capacity (replicas already on) that keeps the receiving site's
    per-request SLO tail P(wait > budget) <= eps. Idle and warm-up power are not movable. Sites are paired greedily:
    the absorbable solar load goes first to the grid site with the highest dynamic energy per load unit.
    n, load, P, PV (L, K); wq, wp (L,). Returns dict of (L,) tensors (float64)."""
    from teleorch.v2.router import tail_t
    m, cfg = env.m64, env.cfg
    eps = 1.0 - cfg.slo_quantile
    e = m.e_dyn                                                        # kW per load unit (K,)
    grid = (P - PV).clamp(min=0.0)
    unused = (PV - P).clamp(min=0.0)
    cap = 0.98 * n * m.speed
    bud = cfg.ttft_slo_s - wp[:, None] / m.speed - m.rtt
    w = wq[:, None]
    ok0 = tail_t(m.speed, bud, w, n, load, m.N) <= eps
    lo, hi = load.clone(), torch.maximum(cap, load)
    for _ in range(iters):                                             # largest SLO-feasible load (tail monotone in L)
        mid = 0.5 * (lo + hi)
        good = tail_t(m.speed, bud, w, n, mid, m.N) <= eps
        lo, hi = torch.where(good, mid, lo), torch.where(good, hi, mid)
    spare = torch.where(ok0 & (n > 0), (lo - load).clamp(min=0.0), torch.zeros_like(load))
    ab_k = torch.minimum(spare, unused / e)                            # load units each solar site can take
    absorb = ab_k.sum(-1)
    movable = torch.minimum(load, grid / e)                            # load whose removal cuts grid one-for-one
    order = torch.argsort(e, descending=True)
    left, avoid = absorb.clone(), torch.zeros_like(absorb)
    for k in order.tolist():
        x = torch.minimum(movable[:, k], left)
        avoid += x * e[k]
        left -= x
    moved, recv = absorb - left, torch.zeros_like(absorb)              # receivers: lowest e_j first
    rem = moved.clone()
    for k in torch.argsort(e).tolist():
        x = torch.minimum(ab_k[:, k], rem)
        recv += x * e[k]
        rem -= x
    avoid_kwh = avoid * cfg.dt_h
    co = (grid.sum(-1) > 1e-9) & (unused.sum(-1) > 1e-9)
    cov = torch.where(P > 0, torch.minimum(PV, P) / P.clamp(min=1e-12), torch.zeros_like(P))
    return dict(steps=torch.ones_like(avoid), sf_cooccur_steps=co.double(), sf_event_steps=(avoid_kwh > SF_TOL_KWH).double(),
                sf_avoidable_grid_kwh=avoid_kwh, sf_absorbable_kwh=(ab_k * e).sum(-1) * cfg.dt_h,
                sf_net_energy_kwh=(recv - avoid) * cfg.dt_h,
                load_solar_w=(load * cov).sum(-1), load_w=load.sum(-1))


# ---------------------------------------------------------------------- exact realisation of one step
def erlang_c_t(n, a, N):
    """Erlang-C (n, a) in torch for integer n (broadcast)."""
    B = torch.ones_like(a)
    for j in range(1, N + 1):
        B = torch.where(j <= n, a * B / (j + a * B), B)
    ok = a < n
    return torch.where(ok, n * B / torch.where(ok, n - a * (1 - B), torch.ones_like(B)), torch.ones_like(B))


def realise(env, n, n_next, D, R, wq, wp, PV, backlog, starts=None, warm_mult=1.0):
    """Step accounting as cost.step (exact, integer n) with loads from the shared routing problem.
    All (L,) or (L, K) tensors (float64 accounting). Returns metrics dict and new backlog."""
    m, cfg = env.m, env.cfg
    starts = (n_next - n).clamp(min=0.0) if starts is None else starts
    warm = m.p_idle * cfg.warm_frac * starts * warm_mult
    d_eff = D + backlog
    tbl = env.pp.router.tables(wq.to(DT), wp.to(DT))
    ti = torch.arange(n.shape[0], device=DEV)
    r = env.pp.router.route(n.to(DT), d_eff.to(DT), PV.to(DT), warm.to(DT), tbl, ti)
    f8 = lambda x: x.to(torch.float64)
    load, unserved = f8(r["load"]), f8(r["unserved"])
    n, starts, warm, PV, D, backlog, wq, wp = map(f8, (n, starts, warm, PV, D, backlog, wq, wp))
    pidle, edyn, speed = f8(m.p_idle), f8(m.e_dyn), f8(m.speed)
    P = pidle * n + edyn * load + warm
    grid = (P - PV).clamp(min=0.0)
    dropped = torch.minimum(backlog, unserved)
    new_backlog = unserved - dropped
    served = load.sum(-1)
    ff = 1.0 - torch.where(served > 0, (backlog - dropped) / served.clamp(min=1e-12), torch.zeros_like(served))
    m64 = env.m64
    v = tail_at(m64, tail_table(m64, load, wq, wp), n, False)
    comp = (load * (1.0 - v)).sum(-1) * ff * cfg.dt_s
    req = D * cfg.dt_s
    viol = (req - torch.minimum(comp, req) - m64.eps * req).clamp(min=0.0)
    req_n = R * cfg.dt_s                                           # requests in the step
    comp_n = torch.minimum(comp / wq, req_n)                       # compliant requests
    # p99 TTFT per site (v1 simulator.ttft_p99), weighted by arrival rate
    lam = load / wq[:, None]
    mu = speed / wq[:, None]
    a = load / speed
    C = erlang_c_t(n, a, m.N)
    epsq = 1.0 - cfg.slo_quantile
    stable = (lam < n * mu) & (n > 0)
    wt = torch.where(stable & (C > epsq), torch.log(C.clamp(min=1e-300) / epsq) / (n * mu - lam).clamp(min=1e-12),
                     torch.zeros_like(C))
    tp = torch.where(stable, wt + wp[:, None] / speed + m64.rtt, torch.full_like(C, 60.0)).clamp(max=60.0)
    tp = torch.where(load > 0, tp, torch.zeros_like(tp))
    lam_tot = lam.sum(-1).clamp(min=1e-9)
    out = dict(energy_kwh=P.sum(-1) * cfg.dt_h, grid_kwh=grid.sum(-1) * cfg.dt_h, pv_avail_kwh=PV.sum(-1) * cfg.dt_h,
               pv_used_kwh=(P.sum(-1) - grid.sum(-1)) * cfg.dt_h, requests=req_n, compliant=comp_n,
               starts=starts.sum(-1), replica_h=n.sum(-1) * cfg.dt_h, dropped_req=dropped * cfg.dt_s / wq,
               viol_work=viol, c_energy=cfg.dt_h * cfg.c_energy * P.sum(-1), c_grid=cfg.dt_h * cfg.c_grid * grid.sum(-1),
               c_slo=cfg.c_unserved * viol, c_start=cfg.c_start * starts.sum(-1), warm_kwh=warm.sum(-1) * cfg.dt_h,
               ttft_p99_wsum=(tp * lam).sum(-1) / lam_tot * req_n, peak_grid_kw=grid.sum(-1),
               ttft_p99_max=tp.max(-1).values)
    out.update(solar_first(env, n, load, P, PV, wq, wp))
    if LOG_SITES:                                                  # per-site state for the request-level replay
        for k in range(n.shape[1]):
            out[f"n{k}"], out[f"L{k}"] = n[:, k], load[:, k]
        out["ffresh"], out["backlog_in"], out["unserved"] = ff, backlog, unserved
    return out, new_backlog


ACT_DELAY = float(os.environ.get("S2_ACT_DELAY", "0"))              # (review 9): within-slot activation


def realise_act(env, n, n_next, D, R, wq, wp, PV, backlog, delay):
    """Within-slot activation: the replicas started for slot t+1 begin loading at the start of slot t and serve
    from a fraction `delay` of slot t onward (not from the boundary). Slot t = part A (length delay: n ready replicas, the
    loading replicas draw the warm-up energy of a full-slot start-up) + part B (n + starts serve). Shutdowns stay at the
    boundary. Starts, start cost and warm-up energy are those of the boundary model; flows are time-weighted."""
    s = (n_next - n).clamp(min=0.0)
    oA, bA = realise(env, n, None, D, R, wq, wp, PV, backlog, starts=s, warm_mult=1.0 / delay)
    oB, bB = realise(env, n + s, None, D, R, wq, wp, PV, backlog, starts=torch.zeros_like(s))
    o = {}
    for k in oA:
        if k in ("starts", "c_start"):
            o[k] = oA[k]
        elif k in MAX_KEYS:
            o[k] = torch.maximum(oA[k], oB[k])
        else:
            o[k] = delay * oA[k] + (1 - delay) * oB[k]
    return o, delay * bA + (1 - delay) * bB


SUM_KEYS = ("energy_kwh", "grid_kwh", "pv_avail_kwh", "pv_used_kwh", "requests", "compliant", "starts", "replica_h",
            "dropped_req", "viol_work", "c_energy", "c_grid", "c_slo", "c_start", "ttft_p99_wsum",
            "steps", "sf_cooccur_steps", "sf_event_steps", "sf_avoidable_grid_kwh", "sf_absorbable_kwh", "sf_net_energy_kwh", "load_solar_w", "load_w",
            "warm_kwh")   # warm-up energy of starting replicas (part of energy_kwh), logged from 07 Dec 18:18
MAX_KEYS = ("peak_grid_kw", "ttft_p99_max")
# per-step log: one row per (lane, step) next to every closed-loop / oracle CSV, <csv stem>_steps.parquet.
# Pure logging: the same realised numbers that are summed into the CSV row (sums asserted equal).
STEP_KEYS = ("c_energy", "c_grid", "c_slo", "c_start", "energy_kwh", "grid_kwh", "pv_used_kwh", "pv_avail_kwh",
             "requests", "compliant", "viol_work", "starts")
LOG_SITES = os.environ.get("S2_LOG_SITES") == "1"                  # extra per-site step columns (off by default)
if LOG_SITES:
    STEP_KEYS = STEP_KEYS + tuple(f"n{k}" for k in range(5)) + tuple(f"L{k}" for k in range(5)) + ("ffresh", "backlog_in", "unserved")
LANE_KEYS = ("method", "fc", "margin", "cvar", "reserve", "seed", "policy", "window")


def step_frame(rows, steps, t0):
    """rows: list of per-lane dicts (LANE_KEYS); steps: {k: list over steps of (L,) arrays}. -> long DataFrame."""
    T = len(steps[STEP_KEYS[0]])
    L = len(rows)
    out = {k: np.repeat([("" if r.get(k) is None or (isinstance(r.get(k), float) and r.get(k) != r.get(k)) else r[k])
                         if k == "fc" else r[k] for r in rows], T) for k in LANE_KEYS}
    out["step"] = np.tile(np.arange(T), L)
    out["t"] = out["step"] + t0
    for k in STEP_KEYS:
        out[k] = np.stack(steps[k], 0).T.reshape(-1)                 # (T, L) -> lane-major
    df = pd.DataFrame(out)
    df["cost"] = df.c_energy + df.c_grid + df.c_slo + df.c_start
    return df


def steps_path(csv):
    csv = Path(csv)
    return csv.with_name(csv.stem + "_steps.parquet")


def append_steps(csv, sdf):
    """Append per-step rows to <csv stem>_steps.parquet (atomic replace; a re-run lane replaces its old rows)."""
    p = steps_path(csv)
    if p.exists():
        old = pd.read_parquet(p)
        sdf = pd.concat([old, sdf], ignore_index=True).drop_duplicates(list(LANE_KEYS) + ["step"], keep="last")
    tmp = p.with_suffix(".tmp.parquet")
    sdf.to_parquet(tmp, index=False)
    os.replace(tmp, p)


def finalise(acc):
    m = dict(acc)
    m["cost"] = m["c_energy"] + m["c_grid"] + m["c_slo"] + m["c_start"]
    m["ttft_p99_mean"] = m.pop("ttft_p99_wsum") / max(m["requests"], 1)
    m["slo_attainment"] = m["compliant"] / max(m["requests"], 1)
    m["kwh_per_1k_slo_req"] = 1000 * m["energy_kwh"] / max(m["compliant"], 1)
    m["grid_kwh_per_1k_slo_req"] = 1000 * m["grid_kwh"] / max(m["compliant"], 1)
    m["pv_wasted_kwh"] = m["pv_avail_kwh"] - m["pv_used_kwh"]
    m["solar_self_consumption"] = m["pv_used_kwh"] / max(m["pv_avail_kwh"], 1e-9)
    m["gpu_hours"] = 4 * m["replica_h"]
    # solar-first check and solar / grid shares of served load
    m["sf_event_share"] = m["sf_event_steps"] / max(m["steps"], 1)
    m["sf_cooccur_share"] = m["sf_cooccur_steps"] / max(m["steps"], 1)
    m["sf_avoidable_grid_share"] = m["sf_avoidable_grid_kwh"] / max(m["grid_kwh"], 1e-9)
    m["solar_share_energy"] = m["pv_used_kwh"] / max(m["energy_kwh"], 1e-9)
    m["grid_share_energy"] = m["grid_kwh"] / max(m["energy_kwh"], 1e-9)
    m["solar_share_load"] = m.pop("load_solar_w") / max(m["load_w"], 1e-12)
    m["grid_share_load"] = 1.0 - m["solar_share_load"]
    m.pop("load_w")
    return m


# ---------------------------------------------------------------------- closed loop
def min_on_lb(hist, cfg):
    """Plan Guard lower bound for the next step (minimum on-time, cfg.min_on_steps, teleorch/config.py).
    A replica that became ready at t cannot be stopped at t+1 (on for >= min_on_steps = 2 steps); at least 1 replica per site.
    hist holds the last two committed rows (t-1, t), so only min_on_steps = 2 is implemented (fails loudly otherwise,
    like the lead == 1 assert in teleorch/v2/planner.py). Arithmetic identical to the pre-change inline expression."""
    if cfg.min_on_steps != 2:
        raise NotImplementedError(f"v2 Plan Guard implements min_on_steps = 2 only (got {cfg.min_on_steps})")
    Ln, K = hist.shape[0], hist.shape[-1]
    return torch.maximum(torch.ones(Ln, K, device=DEV, dtype=DT), (hist[:, -1] - hist[:, -2]).clamp(min=0.0))


def scenarios_h(qD, qP, U, kwp):
    """scenarios with a latent uniform per lead time: U (S, H, 1+K)."""
    from teleorch.scenarios import interp_quantiles_torch
    N, H, Q = qD.shape
    K, S = qP.shape[1], U.shape[0]
    uD = U[:, :H, 0].unsqueeze(0).expand(N, S, H)
    D_s = interp_quantiles_torch(qD[:, None].expand(N, S, H, Q), uD)
    uP = U[:, :H, 1:].unsqueeze(0).expand(N, S, H, K)
    PV_s = interp_quantiles_torch(qP.permute(0, 2, 1, 3)[:, None].expand(N, S, H, K, Q), uP)
    return D_s.clamp(min=0.0), PV_s.clamp(min=0.0) * kwp


def plan_lanes(env, qD, qP, n0, lb, cvar_w, prev, seeds, keys, t, policy, unaware=False):
    """Practical-planner plans for forecast lanes. qD (L, H, Q), qP (L, K, H, Q) torch; prev (L, H-1, K) or None.
    Restart policy R1: starts capacity-share, generous, prev shifted, prev shifted + seeded noise (or capacity-share
    start + noise at the first step). R3: best of 3 R1 runs (seeds s, s+1, s+2) by the exact objective."""
    pp = env.pp_unaware() if unaware else env.pp
    D_s, PV_s = scenarios(qD, qP, env.U, env.kwp) if env.U.dim() == 2 else scenarios_h(qD, qP, env.U, env.kwp)
    D_s, PV_s = D_s * env.lane_scale[:, None, None], PV_s
    D_s = D_s + env.lane_res[:, None, None] * (torch.arange(env.H, device=DEV) >= 1).to(DT)[None, None]
    if unaware:      # capacity of step t+1+h sized with the scenarios of step t+h (1-step delay ignored)
        D_s = torch.cat([D_s[:, :, :1], D_s[:, :, :-1]], 2)
        PV_s = torch.cat([PV_s[:, :, :1], PV_s[:, :, :-1]], 2)
    L = n0.shape[0]
    wq = torch.full((L, env.S, env.H), env.sys.w_req, dtype=DT, device=DEV)
    wp = torch.full((L, env.S, env.H), env.sys.w_prefill, dtype=DT, device=DEV)
    if prev is not None:
        shift = torch.cat([prev[:, 1:], prev[:, -1:]], 1)
    else:
        shift = pp.sp.init(n0, D_s)
    best_x, best_f = None, None
    for r in range(3 if policy == "R3" else 1):
        noise = torch.stack([torch.rand(shift.shape[1:], generator=torch.Generator().manual_seed(
            int((s + r) * 1_000_003 + k * 1009 + t))) for s, k in zip(seeds, keys)]).to(DEV, DT) * 3 - 1.5
        pert = pp.sp.project(shift + noise, n0, lb)
        x0 = [shift, pert] if prev is not None else [pert]
        x, f = pp.plan(n0, lb, D_s, PV_s, wq, wp, cvar_w=cvar_w, x0=x0)
        if best_x is None:
            best_x, best_f = x, f
        else:
            better = f < best_f
            best_x = torch.where(better[:, None, None], x, best_x)
            best_f = torch.where(better, f, best_f)
    return best_x, qD[:, 1, MED]                     # raw forecast median of step t+1 (adaptive reserve)


def run_lanes(env, lanes, policy="R1", tag=None):
    """lanes: list of dict(method, margin, cvar, reserve, seed, win). Returns DataFrame (one row per lane)."""
    cfg, sys_, H, K = env.cfg, env.sys, env.H, env.K
    Ln = len(lanes)
    t0, t1 = lanes[0]["win"]["t0"], lanes[0]["win"]["t1"]
    assert all(l_["win"]["t0"] == t0 for l_ in lanes)
    nmax = torch.as_tensor(sys_.nmax, dtype=DT, device=DEV)
    ramp = torch.as_tensor(env.ramp, dtype=DT, device=DEV)
    n_init = np.stack([initial_allocation(sys_, env.D[t0 - 1]) for _ in lanes])
    hist = torch.as_tensor(np.repeat(n_init[:, None], 2, 1), dtype=DT, device=DEV)   # committed rows t-1, t
    nxt = hist[:, -1].clone()                                                          # committed t + 1 (filled)
    backlog = torch.zeros(Ln, dtype=torch.float64, device=DEV)
    acc = {k: np.zeros(Ln) for k in SUM_KEYS + MAX_KEYS}
    steps = {k: [] for k in STEP_KEYS}
    fcl = [i for i, l_ in enumerate(lanes) if l_["method"] != "M0"]
    rea = [i for i, l_ in enumerate(lanes) if l_["method"] == "M0"]
    groups = {}
    for i in fcl:
        groups.setdefault((float(lanes[i]["cvar"]), bool(lanes[i].get("unaware", False))), []).append(i)
    prev = {c: None for c in groups}
    errs = [[] for _ in lanes]
    pend = [dict() for _ in lanes]
    keys = [zlib.crc32(l_["win"]["wid"].encode()) % 100_003 for l_ in lanes]   # stable across processes
    plan_s = 0.0
    for t in range(t0, t1):
        n_t = hist[:, -1]
        lbt = min_on_lb(hist, cfg)
        new = torch.full((Ln, K), float("nan"), device=DEV, dtype=DT)
        if t + 1 < t1:
            tic = time.time()
            for (c, ua), ix in groups.items():
                qD = torch.stack([torch.as_tensor(np.asarray(env.forecasts(lanes[i]["fc"])[0][env.dpos[t]]))
                                  for i in ix]).to(DEV, DT)
                qPl = []
                for i in ix:
                    j = env.ppos.get(int(lanes[i]["win"]["p0"] + (t - t0)))
                    qPl.append(torch.as_tensor(np.asarray(env.forecasts(lanes[i]["fc"])[1][j])) if j is not None
                               else torch.zeros(K, H, len(QL)))
                qP = torch.stack(qPl).to(DEV, DT)
                env.lane_scale = torch.as_tensor([1 + lanes[i]["margin"] for i in ix], dtype=DT, device=DEV)
                res = []
                for i in ix:
                    e = errs[i]
                    res.append(max(0.0, float(np.quantile(e, 0.9))) if (lanes[i]["reserve"] and len(e) >= 4) else 0.0)
                env.lane_res = torch.as_tensor(res, dtype=DT, device=DEV)
                lb = torch.ones(len(ix), H - 1, K, dtype=DT, device=DEV)
                lb[:, 0] = torch.minimum(lbt[ix], nmax)
                x, med1 = plan_lanes(env, qD, qP, n_t[ix], lb, c, prev[(c, ua)], [lanes[i]["seed"] for i in ix],
                                     [keys[i] for i in ix], t, policy, unaware=ua)
                prev[(c, ua)] = x
                new[ix] = x[:, 0]
                for a, i in enumerate(ix):
                    pend[i][t + 1] = float(med1[a])
            for i in rea:
                target = env.D[t - 1] * (1 + lanes[i]["margin"])
                n = [next((j for j in range(sys_.nmax[k] + 1) if sys_.cap_table[k, j] >= env.share[k] * target),
                          sys_.nmax[k]) for k in range(K)]
                new[i] = torch.as_tensor(n, dtype=DT, device=DEV)
            plan_s += time.time() - tic
            # Plan Guard
            lo = torch.maximum(lbt, n_t - ramp)
            hi = torch.maximum(torch.minimum(nmax, n_t + ramp), lo)
            fin = torch.isfinite(new).all(-1, keepdim=True)
            nxt = torch.where(fin, torch.minimum(torch.maximum(torch.round(new), lo), hi), torch.maximum(n_t, lbt))
        else:
            nxt = n_t.clone()
        # realise step t
        f = lambda a: torch.as_tensor(np.full(Ln, a), dtype=torch.float64, device=DEV)
        wq, wp = env.D[t] / max(env.R[t], 1e-9), env.Wp[t] / max(env.R[t], 1e-9)
        PV = torch.as_tensor(np.stack([env.pv[l_["win"]["p0"] + (t - t0)] * sys_.pv_kwp for l_ in lanes]),
                             dtype=torch.float64, device=DEV)
        if ACT_DELAY:
            o, backlog = realise_act(env, n_t, nxt, f(env.D[t]), f(env.R[t]), f(wq), f(wp), PV, backlog, ACT_DELAY)
        else:
            o, backlog = realise(env, n_t, nxt, f(env.D[t]), f(env.R[t]), f(wq), f(wp), PV, backlog)
        for k in SUM_KEYS:
            acc[k] += o[k].cpu().numpy()
        for k in MAX_KEYS:
            acc[k] = np.maximum(acc[k], o[k].cpu().numpy())
        for k in STEP_KEYS:
            steps[k].append(o[k].cpu().numpy().astype(np.float64))
        for i in range(Ln):
            if t in pend[i]:
                errs[i] = (errs[i] + [env.D[t] - pend[i].pop(t)])[-24:]
        hist = torch.stack([n_t, nxt], 1)
        if (t - t0) % 24 == 23:
            log(f"{tag or ''} step {t - t0 + 1}/{t1 - t0}  plan {plan_s:.0f}s")
    rows = []
    for i, l_ in enumerate(lanes):
        r = finalise({k: float(acc[k][i]) for k in acc})
        r.update(method=l_["method"], fc=l_.get("fc"), margin=l_["margin"], cvar=l_["cvar"], reserve=l_["reserve"],
                 seed=l_["seed"], policy=policy, window=l_["win"]["wid"], pv_date=l_["win"]["pv_date"],
                 plan_time_s=plan_s / Ln)
        if l_.get("unaware"):
            r["unaware"] = True
        rows.append(r)
    df = pd.DataFrame(rows)
    sdf = step_frame(rows, steps, t0)
    for k in ("c_energy", "c_grid", "c_slo", "c_start", "compliant"):        # per-step log sums to the lane row
        s = sdf.groupby(sdf.index // (t1 - t0))[k].sum().to_numpy()
        assert np.allclose(s, df[k].to_numpy(), rtol=1e-12, atol=1e-9), k
    df.attrs["steps"] = sdf
    return df


def lane(method, fc, margin, win, cvar=0.0, reserve=False, seed=0, unaware=False):
    d = dict(method=method, fc=fc, margin=margin, cvar=cvar, reserve=reserve, seed=seed, win=win)
    if unaware:
        d["unaware"] = True                                          # ablation lanes only
    return d


def run_batched(env, lanes, out_csv, policy="R1", batch=48, tag=""):
    """Run lanes in GPU batches of <= batch, checkpointing each batch to out_csv (resume: skip done lanes)."""
    out_csv = Path(out_csv)
    nf = lambda x: "" if x is None or (isinstance(x, float) and x != x) else str(x)
    key = lambda d: (d["method"], nf(d["fc"]), round(float(d["margin"]), 4), float(d["cvar"]), bool(d["reserve"]),
                     int(d["seed"]), d["window"] if "window" in d else d["win"]["wid"], policy)
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    have = set()
    if len(done):
        for _, r in done.iterrows():
            have.add((r.method, nf(r.fc), round(float(r.margin), 4), float(r.cvar), bool(r.reserve), int(r.seed),
                      r.window, r.policy))
    todo = [l_ for l_ in lanes if key(l_) not in have]
    log(f"{tag}: {len(lanes) - len(todo)} lanes cached, {len(todo)} to run")
    for s in range(0, len(todo), batch):
        df = run_lanes(env, todo[s:s + batch], policy, tag=f"{tag} batch {s // batch + 1}/{math.ceil(len(todo) / batch)}")
        append_steps(out_csv, df.attrs.pop("steps"))                 # before the CSV: a lane in the CSV has its steps
        try:
            from p3_runtime import win_gpu_mem
            mem = win_gpu_mem(os.getpid())
            log(f"{tag}: GPU memory local {mem.get('python_self_local_mib')} MiB, non-local "
                f"{mem.get('python_self_non_local_mib')} MiB, adapter shared {mem.get('adapter_shared_mib')} MiB")
        except Exception:
            pass
        done = pd.concat([done, df], ignore_index=True)
        done.to_csv(out_csv, index=False)
    return done


def gpu_priority():
    """GPU jobs run at AboveNormal CPU priority so the planner's CPU side does not queue behind the head-training
    worker pool. Pool children are not affected (Windows does not inherit AboveNormal)."""
    # the end of Step 3 is CPU-bound -> GPU jobs back at Normal priority (boost cost ~2.5 h overall)
    if os.name == "nt" and os.environ.get("S2_GPU_PRIORITY") == "above":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x8000)


def make_env():
    gpu_priority()
    env = Env()
    env.m64 = Model(env.sys, DEV, torch.float64)
    return env
