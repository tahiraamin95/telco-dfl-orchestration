"""v2 cost model: ONE latency / energy / SLO model shared by the planner, the decision-focused
training loss and the closed-loop evaluation.

Exact mode (tau=None, integer replica counts) reproduces the v1 simulator's per-step accounting
(teleorch/simulator.py:72-126) term by term:
  routing: pooled, solar-first, then grid-powered SLO capacity, then overflow to the hard cap
              (teleorch/system.py:159-205, overflow=True); one-step backlog, then dropped
  latency: per-site M/M/n waiting-time tail P(wait > budget_k), Erlang-C, with the step's
              *actual* mean work and prefill per request; budget_k = 1.5 s - prefill/speed - RTT
  SLO: non-compliant work beyond the 1 % (p99) budget, priced at c_unserved
  energy: facility power (IT x PUE) incl. warm-up of replicas starting next step
  grid: per site max(P - PV, 0); unused PV is curtailed
  starts: c_start per replica start
Smooth mode (tau > 0, continuous n) is the differentiable surrogate: hinges replaced by the
quadratic smoothed hinge, and the tail probability at non-integer n obtained by C1 cubic
(Catmull-Rom) interpolation of log P(wait > budget) between integers (exact at integers).
"""
from __future__ import annotations

import numpy as np
import torch

from ..system import System, _relu

TERMS = ("energy", "grid", "slo", "start")


class Model:
    """Torch constants of a System on a device."""

    def __init__(self, sys: System, device="cpu", dtype=torch.float64, rtt_in=None):
        self.sys, self.cfg, self.dev, self.dt = sys, sys.cfg, device, dtype
        f = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dtype, device=device)
        self.speed = f(sys.speed)
        self.p_idle = f(sys.p_idle)
        self.nmax = f(sys.nmax)
        self.N = int(sys.nmax.max())
        # worst-case RTT into each site (v1 convention, simulator.py:49)
        self.rtt = f(sys.rtt_ms.max(0) / 1000.0 if rtt_in is None else rtt_in)
        self.j = torch.arange(self.N + 1, dtype=dtype, device=device)
        self.eps = 1.0 - self.cfg.slo_quantile
        self.e_dyn = f(sys.e_dyn)
        self.cap_table = f(sys.cap_table)
        self.order = [int(k) for k in np.argsort(sys.e_dyn, kind="stable")]

    def t(self, a):
        return torch.as_tensor(a, dtype=self.dt, device=self.dev)


def _catmull(table, x, lo=0):
    """C1 cubic interpolation of table (K, M) along its last axis at x (..., K) (exact at integers)."""
    M = table.shape[-1]
    tp = torch.cat([table[:, :1], table, table[:, -1:], table[:, -1:]], -1)   # index i -> i+1
    x = x.clamp(0, M - 1)
    i = torch.floor(x).clamp(max=M - 2)
    u = x - i
    ii = i.long()
    K = table.shape[0]
    kk = torch.arange(K, device=x.device).expand_as(ii)
    p0, p1, p2, p3 = (tp[kk, ii + o] for o in (0, 1, 2, 3))
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


def route(m: Model, n, D, PV, tau=None):
    """Pooled solar-first routing recourse; exact copy of system.step_cost(..., overflow=True) when
    tau is None (cap(n) linear between integers as v1). Smooth mode: C1 cubic cap(n), solar and grid
    segment clamps smoothed; the overflow segment stays exact. n (..., K), D (...), PV (..., K)."""
    sys = m.sys
    if tau:
        cap = _catmull(m.cap_table, torch.minimum(n.clamp(min=0.0), m.nmax))
        clamp = lambda x, hi: hi - _relu(hi - _relu(x, tau), tau)
    else:
        cap = sys.cap(n)
        clamp = lambda x, hi: torch.minimum(torch.clamp(x, min=0.0), hi)
    idle = m.p_idle * n
    e = m.e_dyn
    pv_free = clamp((PV - idle) / e, cap)
    grid_seg = cap - pv_free
    rem = D
    sp, sg = [None] * sys.K, [None] * sys.K
    for k in m.order:
        s = clamp(rem, pv_free[..., k])
        rem = rem - s
        sp[k] = s
    for k in m.order:
        s = clamp(rem, grid_seg[..., k])
        rem = rem - s
        sg[k] = s
    # overflow segment kept unsmoothed in both modes (smoothing it biased the SLO term; Step 1 fix B)
    extra = torch.clamp(0.98 * n * m.speed - cap, min=0.0)
    ov = [None] * sys.K
    for k in m.order:
        s = torch.minimum(torch.clamp(rem, min=0.0), extra[..., k])
        rem = rem - s
        ov[k] = s
    load = torch.stack(sp, -1) + torch.stack(sg, -1) + torch.stack(ov, -1)
    unserved = _relu(rem, tau) if tau else torch.clamp(rem, min=0.0)
    return dict(load=load, unserved=unserved, P=idle + e * load)


def tail_table(m: Model, load, w_req, w_pre):
    """P(wait > budget) at j = 0..N replicas. load (..., K) work units/s; w_req, w_pre (...).
    Returns (..., K, N+1). Mirrors system.tail_violation / erlang_c exactly."""
    sp = m.speed
    a = load / sp                                                   # offered load in replicas
    B = torch.ones_like(a)
    Bs = [B]
    for jj in range(1, m.N + 1):
        B = a * B / (jj + a * B)
        Bs.append(B)
    B = torch.stack(Bs, -1)                                         # Erlang-B, (..., K, N+1)
    j = m.j
    aa = a.unsqueeze(-1)
    ok_q = aa < j                                                   # stable queue
    denom = torch.where(ok_q, j - aa * (1 - B), torch.ones_like(B))
    C = torch.where(ok_q, j * B / denom, torch.ones_like(B))
    budget = m.cfg.ttft_slo_s - w_pre.unsqueeze(-1) / sp - m.rtt   # (..., K)
    rate = (j * sp.unsqueeze(-1) - load.unsqueeze(-1)) / w_req[..., None, None]   # n mu - lambda
    expo = torch.exp(-(rate * budget.unsqueeze(-1)).clamp(min=0.0))
    v = torch.where(ok_q & (budget.unsqueeze(-1) > 0), C * expo, torch.ones_like(B))
    v = torch.where(load.unsqueeze(-1) > 0, v, torch.zeros_like(v))
    return v.clamp(0.0, 1.0)


def tail_at(m: Model, table, n, smooth: bool):
    """Evaluate the tail table at replica counts n (..., K)."""
    N = m.N
    if not smooth:
        idx = torch.round(n).clamp(0, N).long().unsqueeze(-1)
        return torch.gather(table, -1, idx).squeeze(-1)
    lv = torch.log(table.clamp(min=1e-30))
    lp = torch.cat([lv[..., :1], lv, lv[..., -1:], lv[..., -1:]], -1)   # pad: index i -> i+1
    x = n.clamp(0, N)
    i = torch.floor(x).clamp(max=N - 1)
    u = (x - i).unsqueeze(-1)
    ii = i.long().unsqueeze(-1)
    p0, p1, p2, p3 = (torch.gather(lp, -1, ii + o).squeeze(-1) for o in (0, 1, 2, 3))
    u = u.squeeze(-1)
    y = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2
               + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)
    return torch.exp(y.clamp(max=0.0))


def step(m: Model, n, n_next, D, w_req, w_pre, PV, backlog, tau=None):
    """One 15-min step. n, n_next (..., K); D, w_req, w_pre, backlog (...); PV (..., K) kW.
    Returns dict of per-step terms (cost units) and physical quantities, plus new backlog."""
    cfg = m.cfg
    smooth = bool(tau)
    relu = (lambda x: _relu(x, tau)) if smooth else (lambda x: torch.clamp(x, min=0.0))
    d_eff = D + backlog
    r = route(m, n, d_eff, PV, tau)
    load, unserved = r["load"], r["unserved"]
    starts = relu(n_next - n)
    P = r["P"] + m.p_idle * cfg.warm_frac * starts
    grid = relu(P - PV)
    dropped = torch.minimum(backlog, unserved)
    new_backlog = unserved - dropped
    served_backlog = backlog - dropped
    served = load.sum(-1)
    ff = 1.0 - torch.where(served > 0, served_backlog / served.clamp(min=1e-12), torch.zeros_like(served))
    v = tail_at(m, tail_table(m, load, w_req, w_pre), n, smooth)
    comp = (load * (1.0 - v)).sum(-1) * ff * cfg.dt_s              # compliant work (replica-s)
    req = D * cfg.dt_s
    viol = relu(req - torch.minimum(comp, req) - m.eps * req)       # beyond the p99 budget
    out = dict(energy=cfg.dt_h * cfg.c_energy * P.sum(-1), grid=cfg.dt_h * cfg.c_grid * grid.sum(-1),
               slo=cfg.c_unserved * viol, start=cfg.c_start * starts.sum(-1),
               P=P, grid_kw=grid, load=load, comp_work=comp, viol_work=viol, starts=starts,
               dropped_work=dropped * cfg.dt_s, unserved=unserved, tail=v)
    out["cost"] = out["energy"] + out["grid"] + out["slo"] + out["start"]
    return out, new_backlog


def rollout(m: Model, n, D, w_req, w_pre, PV, backlog0=None, n_after=None, tau=None, parallel=False):
    """Multi-step cost of a replica plan. n (..., H, K); D, w_req, w_pre (..., H); PV (..., H, K).
    n_after (..., K): ready replicas after the last step (default: hold, i.e. no further starts).
    parallel=True evaluates all steps at once without carrying the one-step backlog (planner /
    training surrogate; unserved work is then counted as non-compliant in its own step).
    Returns dict of per-term sums over the horizon (...,)."""
    H = n.shape[-2]
    if parallel:
        last = n[..., -1:, :] if n_after is None else n_after.unsqueeze(-2)
        nxt = torch.cat([n[..., 1:, :], last], -2)
        o, _ = step(m, n, nxt, D, w_req, w_pre, PV, torch.zeros_like(D), tau)
        return {k: o[k].sum(-1) for k in TERMS + ("cost",)}
    backlog = torch.zeros_like(D[..., 0]) if backlog0 is None else backlog0
    tot = {k: 0.0 for k in TERMS + ("cost",)}
    for h in range(H):
        nxt = n[..., h + 1, :] if h + 1 < H else (n[..., h, :] if n_after is None else n_after)
        o, backlog = step(m, n[..., h, :], nxt, D[..., h], w_req[..., h], w_pre[..., h], PV[..., h, :], backlog, tau)
        for k in tot:
            tot[k] = tot[k] + o[k]
    return tot
