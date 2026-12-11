"""Physical system model shared by the exact planner, the simulator and the
differentiable surrogate: Erlang-C tail-latency capacity, power, PV, and the
closed-form pooled-routing recourse.

Work unit: one *reference replica-second* (4xH100 serving a 70B-class model).
Demand D is in reference replica-seconds per second (i.e. busy reference replicas).
"""
from __future__ import annotations

import dataclasses as dc
import math

import numpy as np
import torch

from .config import SITES, Config


# --------------------------------------------------------------------------- queueing
def erlang_c(n: int, a: float) -> float:
    """Probability of waiting in M/M/n with offered load a = lambda/mu (a < n)."""
    if n <= 0:
        return 1.0
    if a <= 0:
        return 0.0
    if a >= n:
        return 1.0
    b = 1.0
    for k in range(1, n + 1):
        b = a * b / (k + a * b)
    return n * b / (n - a * (1.0 - b))


def tail_violation(n: int, lam: float, mu: float, budget: float) -> float:
    """P(wait > budget) for M/M/n, = C(n,a) * exp(-(n mu - lam) budget)."""
    if lam <= 0:
        return 0.0
    if n <= 0 or lam >= n * mu or budget <= 0:
        return 1.0
    return erlang_c(n, lam / mu) * math.exp(-(n * mu - lam) * budget)


def capacity_at_slo(n: int, mu: float, budget: float, eps: float) -> float:
    """Largest arrival rate lambda with P(wait > budget) <= eps (bisection)."""
    if n <= 0 or budget <= 0:
        return 0.0
    lo, hi = 0.0, n * mu * (1 - 1e-9)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if tail_violation(n, mid, mu, budget) <= eps:
            lo = mid
        else:
            hi = mid
    return lo


def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


# --------------------------------------------------------------------------- system
@dc.dataclass
class System:
    cfg: Config
    codes: list
    speed: np.ndarray       # (K,) work units/s per replica
    p_idle: np.ndarray      # (K,) facility kW per ready replica (incl. PUE)
    e_dyn: np.ndarray       # (K,) facility kW per work unit/s served (incl. PUE)
    nmax: np.ndarray        # (K,) int
    pv_kwp: np.ndarray      # (K,)
    rtt_ms: np.ndarray      # (K,K)
    cap_table: np.ndarray   # (K, Nmax+1) SLO-feasible work capacity (work units/s) at n replicas
    hard_cap: np.ndarray    # (K, Nmax+1) 0.98 * n * speed
    w_req: float            # mean reference work per request (s)
    w_prefill: float        # mean reference prefill work per request (s)
    budget: np.ndarray      # (K,) queueing-delay budget (s)

    @property
    def K(self):
        return len(self.codes)

    # ---- piecewise-linear capacity in continuous n (concave chords -> exact at integers)
    def cap(self, n, table=None):
        table = self.cap_table if table is None else table
        if isinstance(n, torch.Tensor):
            t = torch.as_tensor(table, dtype=n.dtype, device=n.device)
            nm = torch.as_tensor(self.nmax, dtype=n.dtype, device=n.device)
            nc = torch.minimum(torch.clamp(n, min=0.0), nm)
            lo = torch.clamp(torch.floor(nc), max=t.shape[1] - 2).long()
            fr = nc - lo
            idx = torch.arange(self.K, device=n.device).expand_as(lo)
            return t[idx, lo] * (1 - fr) + t[idx, lo + 1] * fr
        n = np.clip(np.asarray(n, float), 0, self.nmax)
        lo = np.minimum(np.floor(n).astype(int), table.shape[1] - 2)
        fr = n - lo
        k = np.arange(self.K)[None, :] if n.ndim == 2 else np.arange(self.K)
        return table[k, lo] * (1 - fr) + table[k, lo + 1] * fr

    def summary(self):
        rows = []
        for k, c in enumerate(self.codes):
            rows.append(dict(site=c, gpu=SITES[k].gpu.name, nmax=int(self.nmax[k]),
                             ref_capacity=float(self.nmax[k] * self.speed[k]),
                             slo_capacity=float(self.cap_table[k, self.nmax[k]]),
                             pv_kwp=round(float(self.pv_kwp[k]), 1),
                             p_idle_kw=round(float(self.p_idle[k]), 3), e_dyn_kw=round(float(self.e_dyn[k]), 3),
                             queue_budget_s=round(float(self.budget[k]), 3)))
        return rows


def build_system(cfg: Config, train_demand: np.ndarray, w_req: float, w_prefill: float) -> System:
    K = len(SITES)
    speed = np.array([s.gpu.speed for s in SITES])
    p_idle = cfg.pue * np.array([s.gpu.p_idle_kw for s in SITES])
    e_dyn = cfg.pue * np.array([(s.gpu.p_max_kw - s.gpu.p_idle_kw) / s.gpu.speed for s in SITES])
    share = np.array([s.cap_share for s in SITES])
    fleet_ref = cfg.fleet_headroom * float(np.max(train_demand))
    nmax = np.ceil(share * fleet_ref / speed).astype(int)
    rtt = np.zeros((K, K))
    for i, a in enumerate(SITES):
        for j, b in enumerate(SITES):
            rtt[i, j] = 0.0 if i == j else cfg.rtt_base_ms + cfg.rtt_ms_per_km * haversine_km((a.lat, a.lon), (b.lat, b.lon))
    eps = 1.0 - cfg.slo_quantile
    budget = np.array([cfg.ttft_slo_s - w_prefill / speed[k] - rtt[:, k].max() / 1000 for k in range(K)])
    N = int(nmax.max())
    cap = np.zeros((K, N + 2))
    hard = np.zeros((K, N + 2))
    for k in range(K):
        mu = speed[k] / w_req
        for n in range(N + 2):
            nn = min(n, nmax[k])
            cap[k, n] = capacity_at_slo(nn, mu, budget[k], eps) * w_req
            hard[k, n] = 0.98 * nn * speed[k]
    # PV sizing: total kWp = pv_ratio * mean facility power at mean demand (replicas at 80 % util)
    dm = float(np.mean(train_demand))
    p_mean = float(np.sum(share * (dm / 0.8 / speed * p_idle + dm * e_dyn)))
    w = np.array([s.pv_weight for s in SITES]) * share
    pv_kwp = cfg.pv_ratio * p_mean * w / w.sum()
    return System(cfg, [s.code for s in SITES], speed, p_idle, e_dyn, nmax, pv_kwp, rtt,
                  cap, hard, w_req, w_prefill, budget)


# --------------------------------------------------------------------------- recourse cost
def _relu(x, tau):
    """max(x,0); if tau: quadratically smoothed hinge (C1, exact for x<=0 and x>=tau, no bias below 0)."""
    if not tau:
        return torch.clamp(x, min=0.0)
    xc = torch.clamp(x, 0.0, tau)
    return torch.where(x >= tau, x - tau / 2, xc * xc / (2 * tau))


def _clamp(x, hi, tau):
    """clamp(x, 0, hi) (smooth if tau)."""
    return hi - _relu(hi - _relu(x, tau), tau) if tau else torch.minimum(torch.clamp(x, min=0.0), hi)


def step_cost(sys: System, n, D, pv_kw, tau: float | None = None, overflow: bool = False):
    """Single-step cost with optimal (pooled, PV-first) routing recourse.

    n: (..., K) ready replicas (float ok)
    D: (...) demand, work units/s
    pv_kw: (..., K) PV power available, kW
    tau: softplus temperature for a smooth surrogate (None = exact piecewise-linear)
    overflow: if True, load beyond SLO capacity is still served up to the hard cap
              (load balancer behaviour in the simulator); otherwise it is 'unserved'.
    Returns dict of tensors; cost is per step (cost units).
    """
    cfg = sys.cfg
    dt = cfg.dt_h
    f = lambda a: torch.as_tensor(a, dtype=n.dtype, device=n.device)
    cap = sys.cap(n)
    idle = f(sys.p_idle) * n
    e = f(sys.e_dyn)
    pv_free = _clamp((pv_kw - idle) / e, cap, tau)          # work servable on surplus PV
    grid_seg = cap - pv_free
    order = np.argsort(sys.e_dyn, kind="stable")
    segs = [(k, "pv") for k in order] + [(k, "grid") for k in order]
    rem = D
    sp = [None] * sys.K
    sg = [None] * sys.K
    for k, kind in segs:
        L = pv_free[..., k] if kind == "pv" else grid_seg[..., k]
        s = _clamp(rem, L, tau)
        rem = rem - s
        (sp if kind == "pv" else sg)[k] = s
    served_pv = torch.stack(sp, -1)
    served_grid = torch.stack(sg, -1)
    if overflow:
        extra = torch.clamp(_hard(sys, n) - cap, min=0.0)
        ov = [None] * sys.K
        for k in order:
            s = torch.minimum(torch.clamp(rem, min=0.0), extra[..., k])
            rem = rem - s
            ov[k] = s
        over = torch.stack(ov, -1)
    else:
        over = torch.zeros_like(n)
    unserved = _relu(rem, tau)
    load = served_pv + served_grid + over
    P = idle + e * load
    grid = _relu(idle - pv_kw, tau) + e * (served_grid + over)
    cost = dt * (cfg.c_energy * P.sum(-1) + cfg.c_grid * grid.sum(-1)) + cfg.c_unserved * cfg.dt_s * unserved
    return dict(cost=cost, P=P, grid=grid, load=load, over=over, unserved=unserved, cap=cap)


def _hard(sys, n):
    return 0.98 * n * torch.as_tensor(sys.speed, dtype=n.dtype, device=n.device)


def system_from_workload(cfg: Config, wl) -> System:
    """Pre-registered sizing from the *training* days only. Planning uses the 90th percentile
    of per-step mean work/prefill per request (conservative against request-mix shifts)."""
    tr = wl[wl.day.isin(cfg.train_days)]
    w_req = float((tr.D / tr.R).quantile(0.9))
    w_pre = float((tr.Wpre / tr.R).quantile(0.9))
    return build_system(cfg, tr.D.to_numpy(), w_req, w_pre)
