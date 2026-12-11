"""LP-relaxation training layer (Step 1.2; ).

Forward: x_hat(q) = replica counts of the LP relaxation of the shared MILP (teleorch/v2/milp.py,
           one-hot relaxed to [0, 1], tangent cuts generated until the SLO term is exact to tol)
           for the forecast scenarios D_s (S, H), PV_s (S, H, K).
Realised: V(x) = the same relaxed model on the realised outcome (S = 1, realised request sizes)
           with the replica counts fixed at the (fractional) plan x for steps h >= 1. V is piecewise
           linear and the plan x_hat sits on its kinks generically (integer counts, equal consecutive
           counts = start-up kink), so dV/dx is a subgradient choice: the CENTRAL one, i.e. the reduced
           costs of the fixed columns at the analytic centre of the optimal dual face (HiGHS IPM, presolve
           and crossover off, on the final cut set). Coordinates at the limit of their allowed range
           (nmax, Plan-Guard bound, ramp), where the subdifferential is unbounded, get 0.
Regret: r(q) = V(x_hat(q)) - V(x_hat_oracle), x_hat_oracle from the relaxed model on the realised
           outcome.
Backward: the LP solution is piecewise linear in the right-hand side; within the optimal basis
           dx_B = M^-1 db_N with M = A[nonbasic rows, basic columns] (square, nonsingular for a valid
           basis). Vector-Jacobian product: w = M^-T g_B, one sparse LU solve. D enters the bounds of the
           demand-balance rows (= D) and the SLO-excess rows (lower bound -eps * dt * sum D); PV enters
           the grid rows (lower bound -PV). Basic rows have no sensitivity (inactive).
No GPU; one HiGHS thread per process (see milp.Planner._run).
"""
from __future__ import annotations

import time

import highspy
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .milp import Net, Planner

_NB = None


def _nonbasic(status):
    global _NB
    if _NB is None:
        _NB = {highspy.HighsBasisStatus.kLower, highspy.HighsBasisStatus.kUpper,
               highspy.HighsBasisStatus.kZero, highspy.HighsBasisStatus.kNonbasic}
    return np.array([s in _NB for s in status], bool)


class RelaxedLayer:
    def __init__(self, sysm, net: Net | None = None, max_rounds=30, tol=1e-3, threads=1, slo_T=None):
        """slo_T: None = hard SLO hinge (default); T > 0 = softplus SLO excess in the realised cost V only, i.e. the
        training loss. The planning layer stays hard."""
        self.sys, self.net = sysm, net or Net.pooled(sysm)
        self.pl = Planner(sysm, self.net, threads=threads, time_limit=600.0, max_rounds=max_rounds, tol=tol)
        self.plv = self.pl if not slo_T else Planner(sysm, self.net, threads=threads, time_limit=600.0,
                                                      max_rounds=max_rounds, tol=tol, slo_T=slo_T)

    def _solve(self, *a, pl=None, **k):
        """Planner.solve; an LP that hits the time limit (seen once under 22-worker CPU load, B2) is re-solved
        once with a 4x limit; counted in self.tl_retries."""
        pl = pl or self.pl
        r = pl.solve(*a, **k)
        if r.status == "Time limit reached":
            self.tl_retries = getattr(self, "tl_retries", 0) + 1
            tl = pl.time_limit
            pl.time_limit = 4 * tl
            try:
                r = pl.solve(*a, **k)
            finally:
                pl.time_limit = tl
        return r

    # ------------------------------------------------------------------ forward
    def plan(self, n0, lb, D_s, PV_s, wq, wp, cvar_w=0.0):
        """D_s (S, H), PV_s (S, H, K), wq / wp (H,) planning sizes -> fractional plan x (H, K) and model."""
        D_s = np.asarray(D_s, float)
        r = self._solve(n0, lb, D_s[..., None], PV_s, wq, wp, cvar_w=cvar_w, relax=True, keep_model=True)
        if r.status != "Optimal":
            raise RuntimeError(f"relaxed plan: {r.status}")
        md = r.info["model"]
        return md["x"][md["nv"]], dict(r=r, **md)

    def realised(self, n0, lb, x, D, PV, wq, wp, x_range=None, bound_tol=1e-6):
        """V(x) on the realised outcome: D (H,), PV (H, K), realised sizes (H,). Returns value and the central
        subgradient dV/dx (H, K) (None if x_range is None: value only). x_range = (lo, hi) (H, K) allowed range."""
        r = self._solve(n0, lb, np.asarray(D, float).reshape(1, -1, 1), np.asarray(PV, float)[None], wq, wp,
                        relax=True, x_fix=np.asarray(x, float), keep_model=True, pl=self.plv)
        if r.status != "Optimal":
            raise RuntimeError(f"realised LP: {r.status}")
        if x_range is None:
            return r.obj, None
        md = r.info["model"]
        hs = md["hs"]
        for k_, v_ in (("presolve", "off"), ("solver", "ipm"), ("run_crossover", "off")):
            hs.setOptionValue(k_, v_)
        hs.clearSolver()
        self.plv._run(hs)
        st = hs.modelStatusToString(hs.getModelStatus())
        sol = hs.getSolution()
        ok = st == "Optimal" or (sol.dual_valid and abs(hs.getInfo().objective_function_value - r.obj)
                                 <= 1e-6 * max(1.0, abs(r.obj)))
        self.ipm_fallbacks = getattr(self, "ipm_fallbacks", 0)
        if ok:
            g = np.asarray(sol.col_dual)[md["nv"]]
        else:                                    # IPM did not certify: simplex (vertex) duals, counted
            self.ipm_fallbacks += 1
            for k_, v_ in (("solver", "simplex"), ("run_crossover", "on")):
                hs.setOptionValue(k_, v_)
            self.plv._run(hs)
            g = np.asarray(hs.getSolution().col_dual)[md["nv"]]
        lo, hi = x_range
        inside = (x > lo + bound_tol) & (x < hi - bound_tol)
        g = np.where(inside, g, 0.0)
        g[0] = 0.0                                                            # n0 is not a decision
        return r.obj, g

    # ------------------------------------------------------------------ backward
    @staticmethod
    def vjp(md, g_x):
        """g_x (H, K) = dL/dx_hat -> dL/dD_s (S, H), dL/dPV_s (S, H, K), diagnostics."""
        hs = md["hs"]
        lp = hs.getLp()
        n, m = lp.num_col_, lp.num_row_
        A = sp.csc_matrix((np.asarray(lp.a_matrix_.value_), np.asarray(lp.a_matrix_.index_),
                           np.asarray(lp.a_matrix_.start_)), shape=(m, n)).tocsr()
        basis = hs.getBasis()
        if not basis.valid:
            raise RuntimeError("no valid basis")
        cb = ~_nonbasic(basis.col_status)                                     # basic columns
        rn = _nonbasic(basis.row_status)                                      # nonbasic (active) rows
        Bc, Nr = np.flatnonzero(cb), np.flatnonzero(rn)
        g = np.zeros(n)
        g[md["nv"].ravel()] = np.asarray(g_x, float).ravel()
        w = np.zeros(m)
        if md.get("slo_T"):
            # softplus SLO: the model is LP + cE * sum phi_T(Y). The tangent cuts on (E, Y) are only its
            # piecewise-linear representation, so they and E are dropped and the active-set KKT system of the smooth
            # problem is solved instead: [Q A^T; A 0] z = [g_B; 0], Q = diag(cE phi''(Y)) on Y, dL/db = z_rows.
            Ec, Yc = md["E"].ravel(), md["Y"].ravel()
            isE = np.zeros(n, bool)
            isE[Ec] = True
            Ar = A[Nr]
            ecnt = np.asarray(Ar[:, Ec].getnnz(axis=1)).ravel()
            cut = (ecnt > 0) & (np.asarray(Ar.getnnz(axis=1)).ravel() == 2)
            Nr = Nr[~cut]
            Bc = np.union1d(Bc[~isE[Bc]], Yc)
            if g[Bc].any():
                T_ = float(md["slo_T"])
                sg = 1.0 / (1.0 + np.exp(-md["x"][Yc] / T_))
                qd = np.zeros(n)
                qd[Yc] = md["cE"] * sg * (1.0 - sg) / T_
                AN = A[Nr][:, Bc]
                K_ = sp.bmat([[sp.diags(qd[Bc]), AN.T], [AN, None]], format="csc")
                z = spla.splu(K_).solve(np.concatenate([g[Bc], np.zeros(len(Nr))]))
                w[Nr] = z[len(Bc):]
        else:
            gB = g[Bc]
            if len(Bc) != len(Nr):
                raise RuntimeError(f"basis size mismatch {len(Bc)} vs {len(Nr)}")
            if np.any(gB != 0):
                M = A[Nr][:, Bc].tocsc()
                lu = spla.splu(M.T.tocsc())
                w[Nr] = lu.solve(gB)
        rD, rE, rPV = md["rD"], md["rE"], md["rPV"]
        gD = w[rD].sum(-1) - md["eps_dt"] * w[rE]                             # (S, H), one origin
        gP = np.where(rPV >= 0, -w[np.maximum(rPV, 0)], 0.0)                 # (S, H, K)
        diag = dict(n_basic_cols=int(len(Bc)), basic_equality_D_rows=int((~_nonbasic(basis.row_status)[rD]).sum()),
                    nonbasic_nv=int((~cb[md["nv"][1:]]).sum()))
        return gD, gP, diag


def regret_and_grad(layer: RelaxedLayer, d, x_or=None, V_or=None, cvar_w=0.0):
    """One instance (numpy dict: n0, lb, D_s, PV_s, wq_plan, wp_plan (H,), D, PV, wq, wp realised).
    Returns relaxed regret, its gradient w.r.t. D_s and PV_s, the plan and diagnostics."""
    t0 = time.time()
    if V_or is None:
        x_or, _ = layer.plan(d["n0"], d["lb"], d["D"][None], d["PV"][None], d["wq"], d["wp"])
        V_or, _ = layer.realised(d["n0"], d["lb"], x_or, d["D"], d["PV"], d["wq"], d["wp"])
    x, md = layer.plan(d["n0"], d["lb"], d["D_s"], d["PV_s"], d["wq_plan"], d["wp_plan"], cvar_w)
    lpm = md["hs"].getLp()
    rng_ = (np.asarray(lpm.col_lower_)[md["nv"]], np.asarray(lpm.col_upper_)[md["nv"]])
    V, gx = layer.realised(d["n0"], d["lb"], x, d["D"], d["PV"], d["wq"], d["wp"], x_range=rng_)
    gD, gP, diag = layer.vjp(md, gx)
    diag.update(plan_rounds=md["r"].rounds, plan_cuts=md["r"].cuts_added, s=time.time() - t0)
    return dict(regret=V - V_or, V=V, V_or=V_or, x=x, x_or=x_or, gD=gD, gP=gP, gx=gx, plan_obj=md["r"].obj, **diag)
