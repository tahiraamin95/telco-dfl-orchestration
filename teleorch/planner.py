"""Exact scenario-based MILP planner (rolling horizon) and the deterministic Plan Guard.

Decision at time t: integer ready replicas n[t+h, k] for h = lead..H-1 (steps < lead are
already committed). Second stage per scenario: pooled routing loads, grid import and
SLO-violating (unserved) work. Objective: E[cost] + w * CVaR_alpha[cost] + start costs.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

from .system import System


class _LP:
    """Tiny sparse model builder for scipy.optimize.milp (HiGHS)."""

    def __init__(self):
        self.n = 0
        self.lb, self.ub, self.c, self.integ = [], [], [], []
        self.rows, self.cols, self.vals, self.rlo, self.rhi = [], [], [], [], []
        self.m = 0

    def var(self, shape, lb=0.0, ub=np.inf, c=0.0, integer=False):
        size = int(np.prod(shape))
        idx = np.arange(self.n, self.n + size).reshape(shape)
        self.n += size
        for lst, v in ((self.lb, lb), (self.ub, ub), (self.c, c)):
            lst.append(np.broadcast_to(np.asarray(v, float), shape).ravel().copy())
        self.integ.append(np.full(size, 1 if integer else 0))
        return idx

    def add(self, terms, lo, hi):
        """Rows sum_i coef_i * x[idx_i] in [lo, hi]; all idx/coef/lo/hi broadcast to the row shape."""
        shape = np.broadcast_shapes(*[np.shape(i) for i, _ in terms], np.shape(lo), np.shape(hi))
        rid = np.arange(self.m, self.m + int(np.prod(shape))).reshape(shape)
        for i, a in terms:
            self.rows.append(rid.ravel())
            self.cols.append(np.broadcast_to(i, shape).ravel())
            self.vals.append(np.broadcast_to(np.asarray(a, float), shape).ravel())
        self.rlo.append(np.broadcast_to(np.asarray(lo, float), shape).ravel())
        self.rhi.append(np.broadcast_to(np.asarray(hi, float), shape).ravel())
        self.m += rid.size

    def add_row(self, idx_list, coef_list, lo, hi):
        """One row from ragged pieces."""
        idx = np.concatenate([np.ravel(i) for i in idx_list])
        coef = np.concatenate([np.broadcast_to(np.asarray(a, float), np.shape(i)).ravel()
                               for i, a in zip(idx_list, coef_list)])
        self.rows.append(np.full(idx.size, self.m))
        self.cols.append(idx)
        self.vals.append(coef)
        self.rlo.append(np.array([lo], float))
        self.rhi.append(np.array([hi], float))
        self.m += 1

    def solve(self, time_limit=10.0, mip_gap=1e-2):
        A = sp.csr_matrix((np.concatenate(self.vals), (np.concatenate(self.rows), np.concatenate(self.cols))),
                          shape=(self.m, self.n))
        return milp(np.concatenate(self.c),
                    constraints=LinearConstraint(A, np.concatenate(self.rlo), np.concatenate(self.rhi)),
                    integrality=np.concatenate(self.integ),
                    bounds=Bounds(np.concatenate(self.lb), np.concatenate(self.ub)),
                    options=dict(time_limit=time_limit, mip_rel_gap=mip_gap, disp=False))


def plan_milp(sys: System, D_sc, PV_sc, n_committed, n_lb, reserve=None, cvar_weight=None, integer=True,
              no_churn=False, integer_steps=1):
    """Solve one rolling-horizon planning problem.

    D_sc: (S, H) demand scenarios (work units/s) for steps t..t+H-1
    PV_sc: (S, H, K) PV kW scenarios
    n_committed: (lead, K) already-committed ready replicas for steps t..t+lead-1
    n_lb: (H, K) lower bounds from the Plan Guard (min on-time, availability floor)
    reserve: (H,) extra SLO capacity above the scenario-median demand (adaptive reserve) or None
    no_churn: drop start costs and ramp limits (used only for the surrogate-fidelity check)
    integer_steps: number of leading decision steps kept integer (only the first is committed in MPC;
                   later look-ahead steps are LP-relaxed for speed). None = all integer.
    Returns (n_plan (H, K), info)
    """
    cfg = sys.cfg
    S, H = D_sc.shape
    K = sys.K
    L0 = n_committed.shape[0]
    hs = np.arange(L0, H)
    Hd = len(hs)
    w = cfg.cvar_weight if cvar_weight is None else cvar_weight
    nmax = sys.nmax.astype(float)
    lb = np.minimum(np.maximum(n_lb[hs], 0), nmax)

    cL = cfg.dt_h * cfg.c_energy * sys.e_dyn       # per unit load (per scenario)
    cN = cfg.dt_h * cfg.c_energy * sys.p_idle      # per ready replica
    cG = cfg.dt_h * cfg.c_grid                      # per kW grid
    cU = cfg.c_unserved * cfg.dt_s                  # per unit unserved work
    start_cost = cfg.c_start + sys.p_idle * cfg.warm_frac * cfg.dt_h * (cfg.c_energy + cfg.c_grid)
    if no_churn:
        start_cost = start_cost * 0.0

    lp = _LP()
    ni = Hd if integer_steps is None else min(integer_steps, Hd)
    n_i = lp.var((ni, K), lb=lb[:ni], ub=nmax, c=np.broadcast_to(cN, (ni, K)), integer=integer)
    n_c = lp.var((Hd - ni, K), lb=lb[ni:], ub=nmax, c=np.broadcast_to(cN, (Hd - ni, K)))
    n = np.vstack([n_i, n_c])
    up = lp.var((Hd, K), c=np.broadcast_to(start_cost, (Hd, K)))
    C = lp.var((Hd, K))
    L = lp.var((S, Hd, K), c=np.broadcast_to(cL / S, (S, Hd, K)))
    G = lp.var((S, Hd, K), c=cG / S)
    U = lp.var((S, Hd), c=cU / S)

    n_prev = n_committed[-1]
    ramp = np.maximum(2, np.round(cfg.max_ramp_frac * nmax)) if not no_churn else nmax
    lp.add([(up[0], 1.0), (n[0], -1.0)], -n_prev, np.inf)                        # up >= n - n_prev
    lp.add([(n[0], 1.0)], n_prev - ramp, n_prev + ramp)
    if Hd > 1:
        lp.add([(up[1:], 1.0), (n[1:], -1.0), (n[:-1], 1.0)], 0.0, np.inf)
        lp.add([(n[1:], 1.0), (n[:-1], -1.0)], -ramp, ramp)
    # SLO capacity cap(n) is convex at small n (Erlang economies of scale), so use the exact
    # incremental formulation: n = sum_j y_j, y_j >= y_{j+1} (binary), C = sum_j slope_j y_j.
    # Hybrid: binaries for the first J (convex) increments, concave-hull chords on the remainder r.
    J = 3
    for k in range(K):
        tab = sys.cap_table[k, : sys.nmax[k] + 1]
        nk = int(sys.nmax[k])
        Jk = min(J, nk)
        slope = np.diff(tab)
        y = np.vstack([lp.var((ni, Jk), lb=0.0, ub=1.0, integer=integer),
                       lp.var((Hd - ni, Jk), lb=0.0, ub=1.0)])
        r = lp.var((Hd,), lb=0.0, ub=float(nk - Jk))
        C2 = lp.var((Hd,))
        lp.add([(n[:, k], 1.0), (r, -1.0)] + [(y[:, j], -1.0) for j in range(Jk)], 0.0, 0.0)
        if Jk > 1:
            lp.add([(y[:, :-1], 1.0), (y[:, 1:], -1.0)], 0.0, np.inf)
        if nk > Jk:
            lp.add([(r, 1.0), (y[:, Jk - 1], -float(nk - Jk))], -np.inf, 0.0)    # r only after y_J = 1
            hx, hy = _concave_hull(np.arange(nk - Jk + 1), tab[Jk:] - tab[Jk])
            for a, b in zip(range(len(hx) - 1), range(1, len(hx))):
                s = (hy[b] - hy[a]) / (hx[b] - hx[a])
                lp.add([(C2, 1.0), (r, -s)], -np.inf, hy[a] - s * hx[a])
        else:
            lp.add([(C2, 1.0)], 0.0, 0.0)
        lp.add([(C[:, k], 1.0), (C2, -1.0)] + [(y[:, j], -slope[j]) for j in range(Jk)], -np.inf, 0.0)
    lp.add([(L, 1.0), (C[None], -1.0)], -np.inf, 0.0)                              # L <= C
    lp.add([(L[..., k], 1.0) for k in range(K)] + [(U, 1.0)], D_sc[:, hs], D_sc[:, hs])
    lp.add([(G, 1.0), (n[None], -sys.p_idle), (L, -sys.e_dyn)], -PV_sc[:, hs, :], np.inf)
    if reserve is not None:
        need = np.median(D_sc[:, hs], axis=0) + reserve[hs]
        need = np.minimum(need, sys.cap_table[np.arange(K), sys.nmax].sum())
        lp.add([(C[:, k], 1.0) for k in range(K)], need, np.inf)
    if w > 0:
        # Rockafellar-Uryasev: w * (zeta + 1/((1-a)S) sum z_s), z_s >= cost_s - zeta
        zeta = lp.var((1,), lb=-np.inf, c=w)
        z = lp.var((S,), c=w / ((1 - cfg.cvar_alpha) * S))
        for s in range(S):
            lp.add_row([z[s:s + 1], zeta, L[s], G[s], U[s], n],
                       [1.0, 1.0, -np.broadcast_to(cL, (Hd, K)), -cG, -cU, -np.broadcast_to(cN, (Hd, K))],
                       0.0, np.inf)
    res = lp.solve()
    if res.x is None:
        return None, dict(status=res.status, message=res.message)
    out = np.zeros((H, K))
    out[:L0] = n_committed
    out[L0:] = res.x[n]
    if integer:
        out[L0:L0 + ni] = np.round(out[L0:L0 + ni])
    return out, dict(status=res.status, obj=res.fun)


def _concave_hull(x, y):
    """Upper concave hull vertices of points (x, y) sorted by x (monotone chain)."""
    hull = []
    for p in zip(x, y):
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:   # non-right turn -> drop middle
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = zip(*hull)
    return np.array(hx, float), np.array(hy, float)


# --------------------------------------------------------------------------- Plan Guard
class PlanGuard:
    """Deterministic hard limits applied to every plan before it is committed.

    * replica bounds [n_floor, nmax] and per-step ramp limit
    * minimum on-time: replicas that became ready < min_on_steps ago cannot be stopped (FIFO counts)
    * non-finite / missing plans fall back to holding the previous commitment
    * optional adaptive reserve (N3): online quantile of recent lead-time demand errors
    """

    def __init__(self, sys: System, n_floor: int = 1, adaptive_reserve: bool = False,
                 reserve_window: int = 24, reserve_q: float = 0.9):
        self.sys = sys
        self.n_floor = n_floor
        self.adaptive = adaptive_reserve
        self.window = reserve_window
        self.q = reserve_q
        self.errors: list = []
        self.interventions = 0

    def lower_bounds(self, committed: np.ndarray, H: int, lead: int) -> np.ndarray:
        """committed: (T, K) ready counts for all committed steps up to t+lead-1 (last row = t+lead-1).
        Returns (H, K) bounds for steps t..t+H-1 (rows < lead unused)."""
        cfg, K = self.sys.cfg, self.sys.K
        lb = np.full((H, K), float(self.n_floor))
        m = cfg.min_on_steps
        if m > 1 and len(committed) > 1:
            starts = np.maximum(np.diff(committed, axis=0), 0)        # starts[i] = became ready at row i+1
            T = len(committed)
            for h in range(lead, H):
                tau = (T - 1) + (h - lead + 1)                         # row index of step t+h
                lo_row = tau - m + 1
                rows = np.arange(max(lo_row, 1), T)                    # committed rows whose starts are recent
                if len(rows):
                    lb[h] = np.maximum(lb[h], starts[rows - 1].sum(0))
        return np.minimum(lb, self.sys.nmax)

    def record_error(self, forecast_median: float, actual: float):
        self.errors.append(actual - forecast_median)
        self.errors = self.errors[-self.window:]

    def reserve(self, H: int):
        if not self.adaptive or len(self.errors) < 4:
            return None
        return np.full(H, max(0.0, float(np.quantile(self.errors, self.q))))

    def enforce(self, n_new, n_prev: np.ndarray, lb_row: np.ndarray) -> np.ndarray:
        sys = self.sys
        if n_new is None or not np.all(np.isfinite(n_new)):
            self.interventions += 1
            return np.maximum(n_prev.copy(), lb_row)
        ramp = np.maximum(2, np.round(sys.cfg.max_ramp_frac * sys.nmax))
        lo = np.maximum(lb_row, n_prev - ramp)
        hi = np.maximum(np.minimum(sys.nmax, n_prev + ramp), lo)
        n_ok = np.clip(np.round(n_new), lo, hi)
        if np.any(n_ok != np.round(n_new)):
            self.interventions += 1
        return n_ok
