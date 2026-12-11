"""Closed-loop rolling-horizon simulation of a policy on one evaluation window.

Per step t: the policy plans with information up to t-1; the Plan Guard commits ready
replicas for step t+lead; then step t is replayed with *actual* demand and PV:
pooled PV-first routing (overflow to the hard cap, then a one-step backlog), M/M/n tail
latency per site, facility power incl. warm-up of starting replicas, grid import.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .planner import PlanGuard
from .system import System, erlang_c, step_cost, tail_violation


def ttft_p99(n, lam, mu, prefill, rtt, eps=0.01):
    if lam <= 0:
        return prefill + rtt
    if n <= 0 or lam >= n * mu:
        return float("inf")
    c = erlang_c(n, lam / mu)
    w = 0.0 if c <= eps else math.log(c / eps) / (n * mu - lam)
    return w + prefill + rtt


def initial_allocation(sys: System, D: float, margin: float = 0.2) -> np.ndarray:
    """Capacity-share allocation meeting (1+margin) D at SLO (used as common initial state)."""
    share = sys.nmax * sys.speed / np.sum(sys.nmax * sys.speed)
    n = np.zeros(sys.K)
    for k in range(sys.K):
        need = share[k] * D * (1 + margin)
        n[k] = next((j for j in range(sys.nmax[k] + 1) if sys.cap_table[k, j] >= need), sys.nmax[k])
    return np.maximum(n, 1)


def simulate(sys: System, policy, D, R, Wpre, PV_kw, t0: int, t1: int, guard: PlanGuard,
             record: bool = False):
    """D, R, Wpre: (T,) arrays on the demand axis; PV_kw: (T, K) aligned to the same axis."""
    cfg = sys.cfg
    K, lead, H = sys.K, cfg.lead, cfg.horizon
    T = len(D)
    n_init = initial_allocation(sys, D[t0 - 1])
    committed = np.tile(n_init, (t1 + lead + 1, 1)).astype(float)   # rows >= t0 are overwritten
    hist_start = max(0, t0 - cfg.min_on_steps - 1)
    rtt_max = sys.rtt_ms.max(0) / 1000.0
    m = dict(energy_kwh=0.0, grid_kwh=0.0, pv_avail_kwh=0.0, requests=0.0, compliant=0.0, served_req=0.0,
             dropped_req=0.0, starts=0.0, replica_h=0.0, peak_grid_kw=0.0, cost=0.0, unserved_work=0.0, viol_work=0.0,
             ttft_p99_wsum=0.0, ttft_p99_max=0.0, plan_time_s=0.0, plan_fail=0)
    backlog = 0.0
    trace = []
    pending_med = {}
    for t in range(t0, t1):
        # ---- plan for t+lead
        if t + lead < t1:
            lb = guard.lower_bounds(committed[hist_start:t + lead], H, lead)
            tic = time.perf_counter()
            plan, med = policy.plan(t, committed[t:t + lead], lb, guard.reserve(H))
            m["plan_time_s"] += time.perf_counter() - tic
            if plan is None:
                m["plan_fail"] += 1
            raw = None if plan is None else plan[lead]
            committed[t + lead] = guard.enforce(raw, committed[t + lead - 1], lb[lead])
            if med is not None:
                pending_med[t + lead] = med
        if t in pending_med:
            guard.record_error(pending_med.pop(t), D[t])
        # ---- replay step t with actual demand / PV
        n = committed[t]
        starts_next = np.maximum(committed[t + 1] - n, 0) if t + 1 < t1 else np.zeros(K)
        warm_kw = sys.p_idle * cfg.warm_frac * starts_next
        d_eff = D[t] + backlog
        r = step_cost(sys, torch.tensor(n[None], dtype=torch.float64), torch.tensor([d_eff], dtype=torch.float64),
                      torch.tensor(PV_kw[t][None], dtype=torch.float64), overflow=True)
        load = r["load"][0].numpy()
        P = r["P"][0].numpy() + warm_kw
        grid = np.maximum(P - PV_kw[t], 0.0)
        unserved = float(r["unserved"][0])
        dropped_work = min(backlog, unserved)              # old backlog that still cannot be served is dropped
        new_backlog = unserved - dropped_work
        served_backlog = backlog - dropped_work
        w_req = D[t] / max(R[t], 1e-9)
        prefill = Wpre[t] / max(R[t], 1e-9)
        served_work = load.sum()
        frac_fresh = 1.0 - (served_backlog / served_work if served_work > 0 else 0.0)
        compliant = 0.0
        p99_w = 0.0
        p99_max = 0.0
        for k in range(K):
            if load[k] <= 0:
                continue
            lam = load[k] / w_req
            mu = sys.speed[k] / w_req
            budget = cfg.ttft_slo_s - prefill / sys.speed[k] - rtt_max[k]
            pv_ = tail_violation(int(round(n[k])), lam, mu, budget)
            compliant += lam * cfg.dt_s * (1 - pv_) * frac_fresh
            tp = ttft_p99(int(round(n[k])), lam, mu, prefill / sys.speed[k], rtt_max[k])
            tp = min(tp, 60.0)
            p99_w += tp * lam
            p99_max = max(p99_max, tp)
        req_t = R[t] * cfg.dt_s
        m["requests"] += req_t
        m["compliant"] += min(compliant, req_t)
        m["served_req"] += served_work / w_req * cfg.dt_s
        m["dropped_req"] += dropped_work / w_req * cfg.dt_s
        m["energy_kwh"] += P.sum() * cfg.dt_h
        m["grid_kwh"] += grid.sum() * cfg.dt_h
        m["pv_avail_kwh"] += PV_kw[t].sum() * cfg.dt_h
        m["starts"] += starts_next.sum()
        m["replica_h"] += n.sum() * cfg.dt_h
        m["peak_grid_kw"] = max(m["peak_grid_kw"], grid.sum())
        m["unserved_work"] += unserved * cfg.dt_s
        # SLO-violating work beyond the p99 tail budget (late, backlogged or dropped requests),
        # priced as the planner prices work above SLO capacity
        eps = 1.0 - cfg.slo_quantile
        viol_work = max(req_t - min(compliant, req_t) - eps * req_t, 0.0) * w_req
        m["viol_work"] += viol_work
        m["cost"] += (cfg.dt_h * (cfg.c_energy * P.sum() + cfg.c_grid * grid.sum())
                      + cfg.c_unserved * viol_work + cfg.c_start * starts_next.sum())
        lam_tot = served_work / w_req if served_work > 0 else 0
        m["ttft_p99_wsum"] += p99_w / max(lam_tot, 1e-9) * req_t
        m["ttft_p99_max"] = max(m["ttft_p99_max"], p99_max)
        backlog = new_backlog
        if record:
            trace.append(dict(t=t, D=D[t], n=n.copy(), load=load, P=P, PV=PV_kw[t].copy(), grid=grid,
                              unserved=unserved, compliant=compliant, req=req_t))
    m["ttft_p99_mean"] = m.pop("ttft_p99_wsum") / max(m["requests"], 1)
    m["slo_attainment"] = m["compliant"] / max(m["requests"], 1)
    m["kwh_per_1k_slo_req"] = 1000 * m["energy_kwh"] / max(m["compliant"], 1)
    m["grid_kwh_per_1k_slo_req"] = 1000 * m["grid_kwh"] / max(m["compliant"], 1)
    m["pv_used_kwh"] = m["energy_kwh"] - m["grid_kwh"]
    m["solar_utilisation"] = m["pv_used_kwh"] / max(m["pv_avail_kwh"], 1e-9)
    m["gpu_hours"] = 4 * m["replica_h"]
    m["guard_interventions"] = guard.interventions
    return m, trace
