"""v2 LP/MILP planner and per-step routing LP on ONE shared model (results_v2/step1_milp_plan.md).

The same builder (`build`) gives
  * the multi-step planning MILP (H steps, S scenarios, integer replicas for steps 1..H-1;
    step 0 fixed at the committed n0), and
  * the deployed per-step routing LP (H = 1, S = 1, replicas fixed, realised demand / PV / sizes),
so planner, decision-focused training (LP relaxation) and evaluation share one routing and
latency model. Exact costs are always scored with teleorch/v2/cost.py.

Model per (scenario s, step h):
  * replicas n[h,k] = sum_n n * z[h,k,n] (one-hot, binary in the MILP), Plan-Guard lower bounds,
    nmax, ramp limit max(2, round(0.5 nmax)); starts up[h,k] >= n[h+1,k] - n[h,k]
  * origins o with demand D[s,h,o]; loads Lo[s,h,o,k] only on allowed (origin, site) pairs
    (`allowed`, from a latency matrix in Step 4); unserved U[s,h,o]
  * site load disaggregated by replica count (perspective): Ld[s,h,k,n] <= 0.98 n speed_k z[h,k,n]
  * non-compliant work rate gd[s,h,k,n] >= tangent cuts of g_k(n, L) = L * P(wait > budget | n, L)
    (Erlang-C M/M/n, exactly as cost.tail_table; convex in L for every integer n, checked by
    scripts/v2/plan_pwl_error.py); cuts are added where the exact g exceeds the model at the
    solution (cut generation), so the SLO cost is exact to `tol` at the returned plan
  * SLO excess E[s,h] >= dt_s * (sum gd + sum U) - eps * dt_s * sum_o D (pooled 1 % budget)
  * grid G[s,h,k] >= p_idle n + e_dyn sum_n Ld + p_idle warm_frac up - PV
Objective: first-stage (idle energy, starts incl. warm-up energy) + mean over scenarios of
(dynamic energy + grid + SLO), optionally + w * CVaR_alpha (Rockafellar-Uryasev), as cost.rollout
(parallel mode: no backlog carried inside the plan).
The latency budget of site k uses the worst RTT over the origins allowed to use it
(v2 convention: max RTT into the site).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import highspy
import numpy as np
import scipy.sparse as sp

INF = highspy.kHighsInf
THR = tuple(np.geomspace(1e-4, 0.5, 14))       # initial tangent points: where P(wait > budget) crosses these


# --------------------------------------------------------------------------- exact queueing (numpy)
def tail(speed, budget, wq, n, L):
    """P(wait > budget) for M/M/n; mirrors cost.tail_table (all arrays broadcast)."""
    n, L, s, b, w = np.broadcast_arrays(*[np.asarray(x, float) for x in (n, L, speed, budget, wq)])
    a = L / s
    B = np.ones(n.shape)
    for j in range(1, int(n.max(initial=0)) + 1):
        B = np.where(j <= n, a * B / (j + a * B), B)
    ok = a < n
    C = np.where(ok, n * B / np.where(ok, n - a * (1 - B), 1.0), 1.0)
    rate = (n * s - L) / w
    v = np.where(ok & (b > 0), C * np.exp(-np.clip(rate * b, 0.0, None)), 1.0)
    return np.clip(np.where(L > 0, v, 0.0), 0.0, 1.0)


def g_and_slope(speed, budget, wq, n, L):
    """Non-compliant work rate g = L * tail and dg/dL (central difference, one-sided at the ends)."""
    L = np.asarray(L, float)
    hi = 0.98 * np.asarray(n, float) * speed
    h = 1e-6 * np.maximum(hi, 1.0)
    lo_, up_ = np.maximum(L - h, 0.0), np.minimum(L + h, hi)
    g = L * tail(speed, budget, wq, n, L)
    gl = lo_ * tail(speed, budget, wq, n, lo_)
    gu = up_ * tail(speed, budget, wq, n, up_)
    return g, (gu - gl) / np.maximum(up_ - lo_, 1e-15)


def init_points(speed, budget, wq, n, grid=200):
    """Tangent points for the initial cuts of g(n.): loads where the tail crosses THR, plus the cap."""
    cap = 0.98 * n * speed
    L = np.linspace(0.0, cap, grid)
    v = tail(speed, budget, wq, n, L)
    pts = [float(np.interp(t, v, L)) for t in THR if v[-1] > t]   # v increasing in L
    return np.unique(np.round(np.array(pts + [cap]), 12))


# --------------------------------------------------------------------------- sparse model builder
class _B:
    def __init__(self):
        self.n = 0
        self.lb, self.ub, self.c, self.it = [], [], [], []
        self.R, self.C, self.V, self.lo, self.hi = [], [], [], [], []
        self.m = 0

    def var(self, size, lb=0.0, ub=INF, c=0.0, integer=False):
        idx = np.arange(self.n, self.n + size)
        self.n += size
        for lst, v in ((self.lb, lb), (self.ub, ub), (self.c, c)):
            lst.append(np.broadcast_to(np.asarray(v, float), (size,)).copy())
        self.it.append(np.full(size, int(integer)))
        return idx

    def rows(self, lo, hi, *terms):
        """Rows r = 0..R-1: sum over terms of coef[r] * x[idx[r]] in [lo[r], hi[r]]; each term
        (idx, coef) broadcasts to (R,); idx may be (R, J) with coef (R, J) for ragged sums."""
        R = int(np.broadcast_shapes(np.shape(lo), np.shape(hi), *[np.shape(i)[:1] for i, _ in terms])[0])\
            if terms else 0
        rid = np.arange(self.m, self.m + R)
        for i, a in terms:
            i = np.asarray(i)
            a = np.broadcast_to(np.asarray(a, float), i.shape) if i.ndim > 1 else np.broadcast_to(np.asarray(a, float), (R,))
            if i.ndim == 1:
                i = np.broadcast_to(i, (R,))
            rr = np.broadcast_to(rid.reshape((R,) + (1,) * (i.ndim - 1)), i.shape)
            keep = i.ravel() >= 0
            self.R.append(rr.ravel()[keep])
            self.C.append(i.ravel()[keep])
            self.V.append(a.ravel()[keep])
        self.lo.append(np.broadcast_to(np.asarray(lo, float), (R,)).copy())
        self.hi.append(np.broadcast_to(np.asarray(hi, float), (R,)).copy())
        self.m += R
        return rid

    def to_highs(self, h: highspy.Highs, offset=0.0, relax=False):
        A = sp.csc_matrix((np.concatenate(self.V), (np.concatenate(self.R), np.concatenate(self.C))),
                          shape=(self.m, self.n))
        A.sum_duplicates()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = self.n, self.m
        lp.col_cost_ = np.concatenate(self.c)
        lp.col_lower_ = np.concatenate(self.lb)
        lp.col_upper_ = np.concatenate(self.ub)
        lp.row_lower_ = np.concatenate(self.lo)
        lp.row_upper_ = np.concatenate(self.hi)
        lp.offset_ = float(offset)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = A.indices.astype(np.int32)
        lp.a_matrix_.value_ = A.data
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = self.n, self.m
        it = np.concatenate(self.it)
        if it.any() and not relax:
            lp.integrality_ = [highspy.HighsVarType.kInteger if x else highspy.HighsVarType.kContinuous for x in it]
        h.passModel(lp)


# --------------------------------------------------------------------------- shared model
@dataclass
class Net:
    """Request origins and the origin -> site latency model (one pooled origin until Step 4).
    rtt_s (O, K) one-way-equivalent round-trip seconds; allowed (O, K) bool."""
    rtt_s: np.ndarray
    allowed: np.ndarray

    @staticmethod
    def pooled(sys):
        """v2 convention: one pooled origin, worst RTT into each site, every site allowed."""
        r = sys.rtt_ms.max(0)[None] / 1000.0
        return Net(r, np.ones_like(r, bool))

    @property
    def O(self):
        return self.rtt_s.shape[0]

    def site_rtt(self):
        """Worst RTT over the origins allowed to use each site (K,)."""
        r = np.where(self.allowed, self.rtt_s, -np.inf).max(0)
        return np.where(np.isfinite(r), r, 0.0)


@dataclass
class Result:
    x: np.ndarray                 # (H, K) replicas (row 0 = n0)
    load: np.ndarray              # (S, H, K) site loads
    load_od: np.ndarray           # (S, H, O, K) origin -> site loads
    unserved: np.ndarray          # (S, H, O)
    obj: float                    # model objective at the solution (exact SLO to tol)
    status: str
    gap: float
    time_s: float
    rounds: int
    cuts_added: int
    time_limit_hit: bool
    info: dict = field(default_factory=dict)


class Planner:
    """Builds and solves the shared model. cfg/sys from teleorch (System), net: Net."""

    def __init__(self, sys, net: Net | None = None, threads=1, mip_gap=1e-3, time_limit=20.0,
                 max_rounds=6, tol=1e-3, seed=0, lp_rounds=10, slo_T=None):
        self.sys, self.cfg = sys, sys.cfg
        # slo_T: fallback (training loss only). None = hard SLO hinge E >= max(y, 0) (default, exact);
        # T > 0 = softplus E >= T log(1 + exp(y / T)) on the SLO excess y, by tangent cuts (cut generation)
        self.slo_T = slo_T
        self.net = net or Net.pooled(sys)
        self.threads, self.mip_gap, self.time_limit = threads, mip_gap, time_limit
        self.max_rounds, self.tol, self.seed, self.lp_rounds = max_rounds, tol, seed, lp_rounds
        self.ramp = np.maximum(2.0, np.round(self.cfg.max_ramp_frac * sys.nmax))
        self._pts = {}

    # ---- tangent tables (memoised per site, n, request sizes)
    def _cuts0(self, k, n, budget, wq):
        key = (k, n, round(float(budget), 12), round(float(wq), 12))
        if key not in self._pts:
            sp_ = float(self.sys.speed[k])
            P = init_points(sp_, budget, wq, n)
            g, d = g_and_slope(sp_, budget, wq, n, P)
            self._pts[key] = (d, g - d * P)
        return self._pts[key]

    @staticmethod
    def _run(hs):
        """hs.run that fails loudly: HiGHS refuses to run (status 'Not Set') e.g. when a process mixes thread
        counts (its global scheduler is initialised once per process)."""
        rs = hs.run()
        if rs == highspy.HighsStatus.kError:
            raise RuntimeError("HiGHS run returned kError (mixed 'threads' settings in one process?)")
        return rs

    def _highs(self):
        h = highspy.Highs()
        for k, v in (("output_flag", False), ("threads", self.threads), ("mip_rel_gap", self.mip_gap),
                     ("time_limit", self.time_limit), ("random_seed", self.seed)):
            h.setOptionValue(k, v)
        return h

    def solve(self, n0, lb, D, PV, wq, wp, cvar_w=0.0, n_after=None, fixed=None, relax=False,
              integer_steps=None, warm=None, quad=None, x_fix=None, keep_model=False):
        """n0 (K,) committed replicas at step 0; lb (H-1, K) Plan-Guard lower bounds for steps 1..H-1;
        D (S, H, O) demand; PV (S, H, K) kW; wq, wp (S, H) or (H,) request sizes (taken per step from
        scenario 0, as the planner uses one size per step); n_after (K,) replicas after the last step
        (None = hold, no starts); fixed (H, K) replicas fixed for all steps (routing LP);
        integer_steps: decision steps 1..integer_steps integer, rest relaxed (None = all);
        warm (H, K) MIP start for the replica counts.
        Training layer (teleorch/v2/relaxed.py; defaults leave the model unchanged):
        quad: gamma >= 0, adds gamma/2 * sum_{h>=1,k} n_hk^2 to the objective (the relaxed QP);
        x_fix (H, K): fractional replica counts fixed for steps h >= 1 (realised-cost LP of a relaxed plan;
        the one-hot relaxation then represents n as a convex combination of whole counts);
        keep_model: info['model'] holds the HiGHS object and the rows where D and PV enter the bounds."""
        t0 = time.time()
        cfg, sys, net = self.cfg, self.sys, self.net
        D = np.asarray(D, float)
        PV = np.asarray(PV, float)
        S, H, O = D.shape
        K = sys.K
        wq = np.asarray(wq, float).reshape(-1, H)[0]
        wp = np.asarray(wp, float).reshape(-1, H)[0]
        dt_h, dt_s, eps = cfg.dt_h, cfg.dt_s, 1.0 - cfg.slo_quantile
        speed, pidle, edyn, nmax = sys.speed, sys.p_idle, sys.e_dyn, sys.nmax.astype(int)
        budget = cfg.ttft_slo_s - wp[:, None] / speed[None] - net.site_rtt()[None]      # (H, K)
        w = float(cvar_w)
        fs = 1.0 + w                                                                     # first-stage weight
        b = _B()
        # ---- replica counts: allowed integer range per (h, k)
        if fixed is not None:
            fixed = np.asarray(fixed, float).round().astype(int)
            rng = [[(fixed[h, k], fixed[h, k]) for k in range(K)] for h in range(H)]
        else:
            n0i = np.asarray(n0, float).round().astype(int)
            rng = [[(n0i[k], n0i[k]) for k in range(K)]]
            for h in range(1, H):
                rng.append([(int(max(np.ceil(lb[h - 1, k] - 1e-9), n0i[k] - h * self.ramp[k], 0)),
                             int(min(nmax[k], n0i[k] + h * self.ramp[k]))) for k in range(K)])
        nv = np.zeros((H, K), int)
        zi, zint = {}, {}
        for h in range(H):
            for k in range(K):
                lo_, hi_ = rng[h][k]
                if x_fix is not None and h >= 1 and fixed is None:
                    fv = float(np.clip(x_fix[h, k], lo_, hi_))
                    nv[h, k] = b.var(1, lb=fv, ub=fv, c=fs * dt_h * cfg.c_energy * pidle[k])[0]
                else:
                    nv[h, k] = b.var(1, lb=lo_, ub=hi_, c=fs * dt_h * cfg.c_energy * pidle[k])[0]
                if lo_ == hi_:
                    continue
                integer = not relax and (integer_steps is None or h <= integer_steps)
                ns = np.arange(lo_, hi_ + 1)
                z = b.var(len(ns), lb=0.0, ub=1.0, integer=integer)
                zi[h, k] = (ns, z)
                zint[h, k] = integer
                b.rows(np.zeros(1), np.zeros(1), (np.array([[nv[h, k]] + list(z)]), np.array([[1.0] + list(-ns.astype(float))])))
                b.rows(np.ones(1), np.ones(1), (z[None], np.ones((1, len(z)))))
        # ---- starts and ramp
        start_c = cfg.c_start + dt_h * cfg.c_energy * pidle * cfg.warm_frac
        up = np.full((H, K), -1, int)
        for h in range(H):
            nxt = None if h + 1 < H else n_after
            if h + 1 >= H and nxt is None:
                continue
            up[h] = b.var(K, c=fs * start_c)
            if h + 1 < H:
                b.rows(np.zeros(K), INF, (up[h], 1.0), (nv[h + 1], -1.0), (nv[h], 1.0))
                if fixed is None:
                    b.rows(-self.ramp, self.ramp, (nv[h + 1], 1.0), (nv[h], -1.0))
            else:
                b.rows(np.asarray(nxt, float), INF, (up[h], 1.0), (nv[h], 1.0))
        # ---- per scenario / step recourse
        cells = []                                   # (s, h, k, n, Ld idx, gd idx, z idx or -1)
        Lo = np.full((S, H, O, K), -1, int)
        U = np.zeros((S, H, O), int)
        E = np.zeros((S, H), int)
        G = np.zeros((S, H, K), int)
        rD = np.zeros((S, H, O), int)                # rows whose bounds are D (demand balance)
        rE = np.zeros((S, H), int)                   # SLO-excess rows: lower bound -eps * dt_s * sum_o D
        Y = np.full((S, H), -1, int)                 # softplus mode: SLO excess y (row rE becomes y =..., equality)
        rPV = np.full((S, H, K), -1, int)            # grid rows: lower bound -PV
        cE, cG, cL = cfg.c_unserved / S, dt_h * cfg.c_grid / S, dt_h * cfg.c_energy * edyn / S
        allowed = net.allowed
        scen_terms = [[] for _ in range(S)]          # for CVaR rows: (idx, coef)
        for s in range(S):
            for h in range(H):
                for o in range(O):
                    for k in range(K):
                        if allowed[o, k]:
                            Lo[s, h, o, k] = b.var(1)[0]
                U[s, h] = b.var(O)
                E[s, h] = b.var(1, c=cE)[0]
                if self.slo_T:
                    Y[s, h] = b.var(1, lb=-INF)[0]
                G[s, h] = b.var(K, c=cG)
                scen_terms[s] += [(E[s, h:h + 1], cfg.c_unserved), (G[s, h], dt_h * cfg.c_grid)]
                gsum = []
                for k in range(K):
                    lo_, hi_ = rng[h][k]
                    ns = np.arange(max(lo_, 1), hi_ + 1)
                    if len(ns) == 0:                 # no replicas: no load at this site
                        continue
                    Ld = b.var(len(ns), ub=0.98 * ns * speed[k], c=cL[k])
                    gd = b.var(len(ns))
                    scen_terms[s].append((Ld, dt_h * cfg.c_energy * edyn[k]))
                    gsum.append(gd)
                    if (h, k) in zi:
                        zn, z = zi[h, k]
                        zz = z[np.searchsorted(zn, ns)]
                        b.rows(-INF, np.zeros(len(ns)), (Ld, 1.0), (zz, -0.98 * ns * speed[k]))
                    else:
                        zz = np.full(len(ns), -1)
                    for j, n in enumerate(ns):
                        a_, c_ = self._cuts0(k, int(n), budget[h, k], wq[h])
                        if zz[j] >= 0:
                            b.rows(np.zeros(len(a_)), INF, (np.full(len(a_), gd[j]), 1.0), (np.full(len(a_), Ld[j]), -a_),
                                   (np.full(len(a_), zz[j]), -c_))
                        else:
                            b.rows(c_, INF, (np.full(len(a_), gd[j]), 1.0), (np.full(len(a_), Ld[j]), -a_))
                        cells.append((s, h, k, int(n), Ld[j], gd[j], zz[j]))
                    # site load = sum over n = sum over origins
                    lo_idx = Lo[s, h, :, k]
                    b.rows(np.zeros(1), np.zeros(1), (np.array([list(Ld) + list(lo_idx)]),
                                                     np.array([[1.0] * len(Ld) + [-1.0] * O])))
                    # grid
                    ui = up[h, k] if up[h, k] >= 0 else -1
                    rPV[s, h, k] = b.rows(np.array([-PV[s, h, k]]), INF,
                           (np.array([[G[s, h, k], nv[h, k], ui] + list(Ld)]),
                            np.array([[1.0, -pidle[k], -pidle[k] * cfg.warm_frac] + [-edyn[k]] * len(Ld)])))[0]
                # sites with zero replicas get no load
                for o in range(O):
                    for k in range(K):
                        if Lo[s, h, o, k] >= 0 and rng[h][k][1] == 0:
                            b.rows(np.zeros(1), np.zeros(1), (Lo[s, h, o, k:k + 1], 1.0))
                # demand balance per origin
                rD[s, h] = b.rows(D[s, h], D[s, h], (np.concatenate([Lo[s, h], U[s, h][:, None]], 1), 1.0))
                # SLO excess
                gs = np.concatenate(gsum) if gsum else np.zeros(0, int)
                coef = np.concatenate([[1.0], -dt_s * np.ones(len(gs)), -dt_s * np.ones(O)])
                if self.slo_T:
                    idx = np.concatenate([[Y[s, h]], gs, U[s, h]])
                    rhs = np.array([-eps * dt_s * D[s, h].sum()])
                    rE[s, h] = b.rows(rhs, rhs, (idx[None], coef[None]))[0]
                    T_ = float(self.slo_T)
                    y0 = T_ * np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
                    sl = 1.0 / (1.0 + np.exp(-y0 / T_))
                    b.rows(T_ * np.logaddexp(0.0, y0 / T_) - sl * y0, np.full(len(y0), INF),
                           (np.full(len(y0), E[s, h]), 1.0), (np.full(len(y0), Y[s, h]), -sl))
                else:
                    idx = np.concatenate([[E[s, h]], gs, U[s, h]])
                    rE[s, h] = b.rows(np.array([-eps * dt_s * D[s, h].sum()]), INF, (idx[None], coef[None]))[0]
        # ---- CVaR (Rockafellar-Uryasev) on the scenario part
        if w > 0:
            alpha = cfg.cvar_alpha
            zeta = b.var(1, lb=-INF, c=w)[0]
            u = b.var(S, c=w / ((1 - alpha) * S))
            for s in range(S):
                idx = np.concatenate([[u[s], zeta]] + [np.atleast_1d(i) for i, _ in scen_terms[s]])
                coef = np.concatenate([[1.0, 1.0]] + [np.broadcast_to(np.asarray(c, float), np.shape(np.atleast_1d(i)))
                                                      for i, c in scen_terms[s]])
                b.rows(np.zeros(1), INF, (idx[None], -coef[None] * np.r_[-1.0, -1.0, np.ones(len(idx) - 2)][None]))
        # ---- solve with cut generation
        t_build = time.time() - t0
        log = dict(build_s=t_build, warm_status=None, lp_phase_s=0.0, mip_runs=[])
        hs = self._highs()
        b.to_highs(hs, relax=relax)
        if quad:
            qc = np.sort(nv[1:].ravel())
            hh = highspy.HighsHessian()
            hh.dim_ = b.n
            hh.format_ = highspy.HessianFormat.kTriangular
            cnt = np.zeros(b.n + 1, np.int32)
            cnt[qc + 1] = 1
            hh.start_ = np.cumsum(cnt).astype(np.int32)
            hh.index_ = qc.astype(np.int32)
            hh.value_ = np.full(len(qc), float(quad))
            hs.passHessian(hh)
        wi, wv = [], []
        if warm is not None and fixed is None:
            for (h, k), (zn, z) in zi.items():
                val = int(np.clip(round(float(warm[h, k])), zn[0], zn[-1]))
                wi += [nv[h, k]] + list(z)
                wv += [float(val)] + [1.0 if n == val else 0.0 for n in zn]
            log["warm_status"] = str(hs.setSolution(len(wi), np.array(wi, np.int32), np.array(wv, float)))
        cells = np.array(cells, dtype=np.int64).reshape(-1, 7)
        ints = np.array([i for (h, k), (zn, z) in zi.items() if zint[h, k] for i in [nv[h, k], *z]], np.int64)             if (zi and not relax) else np.zeros(0, np.int64)
        rounds, added, tl, lp_rounds = 0, 0, False, 0

        def add_cuts(x, all_active):
            """Tangent cuts at the active cells where the exact g exceeds the model; with all_active
            False only in (s, h) whose SLO excess is underestimated by more than tol. Returns count."""
            zval = np.where(cells[:, 6] >= 0, x[np.maximum(cells[:, 6], 0)], 1.0)
            act = zval > 1e-6
            L = x[cells[:, 4]] / np.where(act, zval, 1.0)
            g, d = g_and_slope(speed[cells[:, 2]], budget[cells[:, 1], cells[:, 2]], wq[cells[:, 1]], cells[:, 3], L)
            gm = x[cells[:, 5]] / np.where(act, zval, 1.0)
            under = act & (g - gm > 1e-9 * np.maximum(g, 1e-6))
            Eex = np.zeros((S, H))
            np.add.at(Eex, (cells[:, 0], cells[:, 1]), np.where(act, zval * np.maximum(g, gm), 0.0))
            yex = dt_s * (Eex + x[U].sum(-1)) - eps * dt_s * D.sum(-1)
            Eex = sp_T(yex) if self.slo_T else np.maximum(yex, 0.0)
            short = (Eex - x[E]) * cfg.c_unserved > self.tol
            need = under & (True if all_active else short[cells[:, 0], cells[:, 1]])
            if all_active:
                need &= (g - gm) * dt_s * cfg.c_unserved > 0.1 * self.tol
            nsp = add_sp_cuts(x)
            if not need.any():
                return nsp
            c = cells[need]
            a_, c_ = d[need], (g - d * L)[need]
            nr = len(c)
            hasz = c[:, 6] >= 0
            cnt = 2 + hasz.astype(np.int32)
            starts = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32)
            ind = np.stack([c[:, 5], c[:, 4], np.where(hasz, c[:, 6], -1)], 1)
            val = np.stack([np.ones(nr), -a_, -c_], 1)
            keep = ind >= 0
            hs.addRows(nr, np.where(hasz, 0.0, c_), np.full(nr, INF), int(keep.sum()), starts,
                       ind[keep].astype(np.int32), val[keep])
            return nr + nsp

        def sp_T(y):
            T_ = float(self.slo_T)
            return T_ * np.logaddexp(0.0, y / T_)

        def add_sp_cuts(x):
            """Softplus mode: tangent cuts E >= phi(y0) + phi'(y0) (y - y0) where E underestimates phi(y)."""
            if not self.slo_T:
                return 0
            yv, ev = x[Y].ravel(), x[E].ravel()
            nd = (sp_T(yv) - ev) * cfg.c_unserved > 0.1 * self.tol
            if not nd.any():
                return 0
            y0 = yv[nd]
            sl = 1.0 / (1.0 + np.exp(-y0 / float(self.slo_T)))
            nr = int(nd.sum())
            ind = np.stack([E.ravel()[nd], Y.ravel()[nd]], 1).ravel().astype(np.int32)
            val = np.stack([np.ones(nr), -sl], 1).ravel()
            hs.addRows(nr, sp_T(y0) - sl * y0, np.full(nr, INF), 2 * nr, (2 * np.arange(nr)).astype(np.int32), ind, val)
            return nr

        is_mip = bool(ints.size)
        t_lp = time.time()
        if is_mip and self.lp_rounds:              # phase 1: cut rounds on the LP relaxation (cheap)
            hs.changeColsIntegrality(len(ints), ints.astype(np.int32),
                                     np.array([highspy.HighsVarType.kContinuous] * len(ints)))
            for _ in range(self.lp_rounds):
                self._run(hs)
                xr = np.asarray(hs.getSolution().col_value)
                nr = add_cuts(xr, all_active=True)
                lp_rounds += 1
                added += nr
                if nr == 0:
                    break
            hs.changeColsIntegrality(len(ints), ints.astype(np.int32),
                                     np.array([highspy.HighsVarType.kInteger] * len(ints)))
            if warm is not None and fixed is None:
                log["warm_status"] = str(hs.setSolution(len(wi), np.array(wi, np.int32), np.array(wv, float)))
        log["lp_phase_s"] = time.time() - t_lp
        while True:                                 # phase 2: MIP, with cut rounds where still needed
            t_r = time.time()
            self._run(hs)
            st = hs.getModelStatus()
            tl |= st == highspy.HighsModelStatus.kTimeLimit
            sol = hs.getSolution()
            inf_ = hs.getInfo()
            log["mip_runs"].append(dict(s=time.time() - t_r, status=hs.modelStatusToString(st), has_sol=bool(sol.value_valid),
                                        gap=float(inf_.mip_gap), primal=float(inf_.objective_function_value),
                                        dual_bound=float(inf_.mip_dual_bound), nodes=int(inf_.mip_node_count)))
            if not sol.value_valid:
                return Result(None, None, None, None, np.nan, hs.modelStatusToString(st), np.nan,
                              time.time() - t0, rounds, added, tl, dict(lp_rounds=lp_rounds, n_cols=b.n, n_rows=b.m, **log))
            x = np.asarray(sol.col_value)
            if rounds >= self.max_rounds:
                break
            nr = add_cuts(x, all_active=False)
            if nr == 0:
                break
            if ints.size:                    # previous integer plan as MIP start (HiGHS completes the rest)
                hs.setSolution(len(ints), ints.astype(np.int32), np.rint(x[ints]))
            rounds += 1
            added += nr
        info = hs.getInfo()
        gap = float(info.mip_gap) if (fixed is None and not relax and zi) else 0.0
        if keep_model:
            log["model"] = dict(hs=hs, nv=nv, rD=rD, rE=rE, rPV=rPV, eps_dt=eps * dt_s, n=b.n, x=x, quad=quad,
                                E=E, Y=Y, cE=cE, slo_T=self.slo_T)
        xs = np.rint(x[nv]) if not relax else x[nv]
        Lo_v = np.where(Lo >= 0, x[np.maximum(Lo, 0)], 0.0)
        return Result(xs, Lo_v.sum(2), Lo_v, x[U], float(hs.getObjectiveValue()), hs.modelStatusToString(st),
                      gap, time.time() - t0, rounds, added, tl,
                      dict(lp_rounds=lp_rounds, n_cols=b.n, n_rows=b.m, n_int=int(sum(len(z) for _, z in zi.values())), **log))

    # ---- deployed per-step routing LP (replicas fixed)
    def route(self, n, n_next, D_o, PV, wq, wp):
        """Realised step: n, n_next (K,), D_o (O,) demand incl. backlog, PV (K,) kW, scalar sizes.
        Returns site loads (K,), origin->site loads (O, K), unserved (O,)."""
        r = self.solve(n, None, np.asarray(D_o, float).reshape(1, 1, -1), np.asarray(PV, float).reshape(1, 1, -1),
                       np.array([[wq]]), np.array([[wp]]), n_after=n_next, fixed=np.asarray(n, float)[None])
        return r.load[0, 0], r.load_od[0, 0], r.unserved[0, 0], r


def exact_plan_cost(sys, net: Net, x, load, D, PV, wq, wp):
    """Exact (Erlang-C) cost of an integer plan x (H, K) with given site loads (S, H, K), parallel
    accounting as cost.rollout(parallel=True) (no backlog; unserved counted as non-compliant).
    D (S, H) total demand; PV (S, H, K); wq, wp (S, H). Returns per-scenario cost (S,) and terms."""
    cfg = sys.cfg
    S, H, K = load.shape
    nxt = np.concatenate([x[1:], x[-1:]], 0)
    st = np.maximum(nxt - x, 0.0)                                                   # (H, K)
    P = sys.p_idle * x[None] + sys.e_dyn * load + sys.p_idle * cfg.warm_frac * st[None]
    grid = np.maximum(P - PV, 0.0)
    bud = cfg.ttft_slo_s - wp[..., None] / sys.speed - net.site_rtt()
    v = tail(sys.speed, bud, wq[..., None], x[None], load)
    comp = (load * (1 - v)).sum(-1) * cfg.dt_s
    req = D * cfg.dt_s
    viol = np.maximum(req - np.minimum(comp, req) - (1 - cfg.slo_quantile) * req, 0.0)
    terms = dict(energy=cfg.dt_h * cfg.c_energy * P.sum((1, 2)), grid=cfg.dt_h * cfg.c_grid * grid.sum((1, 2)),
                 slo=cfg.c_unserved * viol.sum(1), start=np.full(S, cfg.c_start * st.sum()))
    return sum(terms.values()), terms
