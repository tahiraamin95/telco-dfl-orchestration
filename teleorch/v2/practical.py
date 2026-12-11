"""Practical planner PP (results_v2/): the same planner for every method
except the oracle.

  1. continuous solve: SmoothPlanner (projected Adam + damped projected Newton, multi-start)
  2. whole-replica start: step-wise floor/ceil commitment (SmoothPlanner.integer_plan)
  3. local search over whole-replica plans scored by the EXACT cost: Erlang-C tail, routing by the shared
     routing problem solved on the GPU (teleorch/v2/router.py; agrees with the routing LP, check P0),
     scenario mean (+ w * CVaR), parallel accounting as cost.rollout. Moves: +-1 replica at one
     (step, site); one replica moved between two sites at one step; a start shifted by one step.
     Best improvement per window and iteration; stop when no move improves the objective by more than
     1e-6 relative, or after ls_iters (30) iterations. Plan-Guard lower bounds, nmax
     and the ramp limit are enforced on every candidate.
"""
from __future__ import annotations

import itertools
import time

import torch

from .cost import Model
from .planner import SmoothPlanner, cvar_top
from .router import GPURouter


def _moves(H, K, device):
    """Static move set as integer deltas (M, H, K) on the full plan (row 0 = n0, never changed)."""
    out = []
    for h in range(1, H):
        for k in range(K):
            for s in (1, -1):
                d = torch.zeros(H, K)
                d[h, k] = s
                out.append(d)
        for k, j in itertools.permutations(range(K), 2):
            d = torch.zeros(H, K)
            d[h, k], d[h, j] = -1, 1
            out.append(d)
        if h + 1 < H:
            for k in range(K):
                for s in (1, -1):
                    d = torch.zeros(H, K)
                    d[h, k], d[h + 1, k] = s, -s
                    out.append(d)
    return torch.stack(out).to(device)


class PracticalPlanner:
    def __init__(self, m: Model, tau=0.03, smooth_kw=None, router_kw=None, ls_iters=30, rel_tol=1e-6):
        self.m, self.cfg = m, m.cfg
        self.sp = SmoothPlanner(m, tau=tau, **(smooth_kw or {}))
        self.router = GPURouter(m, **(router_kw or {}))
        self.ls_iters, self.rel_tol = ls_iters, rel_tol
        H, K = self.cfg.horizon, len(m.speed)
        self.H, self.K = H, K
        self.moves = _moves(H, K, m.dev)                                             # (M, H, K)
        Dm = self.moves != 0
        ch = Dm.any(-1)                                                              # changed steps (M, H)
        self.aff = ch.clone()
        self.aff[:, :-1] |= ch[:, 1:]                                                # step c depends on n_{c+1}
        self.ramp = self.sp.ramp
        self.stats = {}

    # ------------------------------------------------------------------ exact cost of whole-replica plans
    def _tables(self, wq, wp):
        """Per (window, step) g' tables from the planning request sizes (scenario 0; one size per step)."""
        B, S, H = wq.shape
        return self.router.tables(wq[:, 0].reshape(-1), wp[:, 0].reshape(-1))     # index b * H + h

    def step_costs(self, N, D_s, PV_s, tbl, wi=None):
        """N (B, H, K) full integer plans (row 0 = n0); wi (B,) their window indices in tbl (default 0..B-1);
        returns per-scenario step costs (B, S, H) incl. starts."""
        B, H, K = N.shape
        S = D_s.shape[1]
        cfg, m = self.cfg, self.m
        nxt = torch.cat([N[:, 1:], N[:, -1:]], 1)
        st = (nxt - N).clamp(min=0.0)                                                # (B, H, K)
        warm = m.p_idle * cfg.warm_frac * st
        n_e = N[:, None].expand(B, S, H, K).reshape(-1, K)
        w_e = warm[:, None].expand(B, S, H, K).reshape(-1, K)
        wi = torch.arange(B, device=N.device) if wi is None else wi
        ti = (wi[:, None, None] * H + torch.arange(H, device=N.device)[None, None, :]).expand(B, S, H).reshape(-1)
        r = self.router.route(n_e, D_s.reshape(-1), PV_s.reshape(-1, K), w_e, tbl, ti)
        c = r["cost"].view(B, S, H) + (cfg.c_start * st.sum(-1))[:, None, :]
        return c

    def objective(self, tot, cvar_w):
        """tot (..., S) per-scenario plan cost -> mean + w * CVaR."""
        f = tot.mean(-1)
        if cvar_w:
            f = f + cvar_w * cvar_top(tot, self.sp.alpha)
        return f

    @torch.no_grad()
    def exact(self, x, n0, D_s, PV_s, wq, wp, cvar_w=0.0, tbl=None):
        """Exact objective (B,) and per-scenario totals (B, S) of whole-replica plans x (B, H-1, K)."""
        tbl = tbl or self._tables(wq, wp)
        N = torch.cat([n0[:, None], x], 1)
        c = self.step_costs(N, D_s, PV_s, tbl)
        tot = c.sum(-1)
        return self.objective(tot, cvar_w), tot

    # ------------------------------------------------------------------ local search
    @torch.no_grad()
    def local_search(self, x, n0, lb, D_s, PV_s, wq, wp, cvar_w=0.0, tbl=None):
        """Best-improvement local search (one move per window and iteration). Exact-preserving speed-ups:
        move deltas are cached and recomputed only when a step they read has changed, and identical
        (window, step, replicas, starts) routing problems are solved once."""
        tbl = tbl or self._tables(wq, wp)
        m, cfg = self.m, self.cfg
        B, Hd, K = x.shape
        H, S = self.H, D_s.shape[1]
        dev = x.device
        N = torch.cat([n0[:, None], x], 1).round()
        LB = torch.cat([n0[:, None], lb], 1)
        base = self.step_costs(N, D_s, PV_s, tbl)                                    # (B, S, H)
        f = self.objective(base.sum(-1), cvar_w)
        M = self.moves.shape[0]
        ch = (self.moves != 0).any(-1)                                               # (M, H) changed steps
        reads = self.aff.clone()
        reads[:, 1:] |= self.aff[:, :-1]                                             # aff steps and their next
        delta = torch.zeros(B, M, S, dtype=x.dtype, device=dev)
        stale = torch.ones(B, M, dtype=torch.bool, device=dev)
        active = torch.ones(B, dtype=torch.bool, device=dev)
        it_used, n_moves, evals, uniq = 0, 0, 0, 0
        for it in range(self.ls_iters):
            ix = active.nonzero().squeeze(1)
            if ix.numel() == 0:
                break
            it_used += 1
            C = N[ix][:, None] + self.moves[None]                                    # (b, M, H, K)
            ok = ((C >= LB[ix][:, None]) & (C <= m.nmax)).flatten(2).all(-1)
            ok &= ((C[:, :, 1:] - C[:, :, :-1]).abs() <= self.ramp).flatten(2).all(-1)
            need = ok & stale[ix]
            sel = need[:, :, None] & self.aff[None]                                  # (b, M, H)
            bi, mi, ci = sel.nonzero(as_tuple=True)
            if bi.numel():
                Cn = C[bi, mi, ci]
                Cx = torch.where((ci + 1 < H)[:, None], C[bi, mi, (ci + 1).clamp(max=H - 1)], Cn)
                st = (Cx - Cn).clamp(min=0.0)
                ge = ix[bi]
                key = ge * H + ci
                for k in range(K):                                                   # pack replicas and starts
                    key = key * 32 + Cn[:, k].long()
                    key = key * 16 + st[:, k].long().clamp(max=15)
                uk, inv = torch.unique(key, return_inverse=True)
                first = torch.full((uk.numel(),), inv.numel(), dtype=torch.long, device=dev)
                first.scatter_reduce_(0, inv, torch.arange(inv.numel(), device=dev), reduce="amin")
                U_ = uk.numel()
                uniq += U_
                Cu, su, gu, cu = Cn[first], st[first], ge[first], ci[first]
                warm = m.p_idle * cfg.warm_frac * su
                n_e = Cu[:, None].expand(U_, S, K).reshape(-1, K)
                w_e = warm[:, None].expand(U_, S, K).reshape(-1, K)
                D_e = D_s[gu, :, cu].reshape(-1)
                PV_e = PV_s[gu, :, cu].reshape(-1, K)
                ti = (gu * H + cu)[:, None].expand(U_, S).reshape(-1)
                r = self.router.route(n_e, D_e, PV_e, w_e, tbl, ti)
                evals += n_e.shape[0]
                newu = r["cost"].view(U_, S) + (cfg.c_start * su.sum(-1))[:, None]
                newc = newu[inv]
                d = torch.zeros(ix.numel(), M, S, dtype=x.dtype, device=dev)
                d.index_put_((bi, mi), newc - base[ge, :, ci], accumulate=True)
                upd = need.unsqueeze(-1)
                delta[ix] = torch.where(upd, d, delta[ix])
                stale[ix] = stale[ix] & ~need
            tot = base[ix].sum(-1)[:, None] + delta[ix]                              # (b, M, S)
            fc = self.objective(tot, cvar_w)
            fc = torch.where(ok, fc, torch.full_like(fc, float("inf")))
            impr = f[ix][:, None] - fc
            thr = self.rel_tol * f[ix].abs().clamp(min=1.0)
            best_i, best_j = impr.max(1)
            go = best_i > thr
            active[ix[~go]] = False
            if not bool(go.any()):
                break
            gi, bj = ix[go], best_j[go]
            N[gi] = N[gi] + self.moves[bj]
            n_moves += int(go.sum())
            stale[gi] |= (reads[None] & ch[bj][:, None]).any(-1)                     # moves reading changed steps
            nb = self.step_costs(N[gi], D_s[gi], PV_s[gi], tbl, wi=gi)
            base[gi] = nb
            f[gi] = self.objective(nb.sum(-1), cvar_w)
        self.stats.update(ls_iters=it_used, ls_moves=n_moves, ls_evals=evals, ls_unique_steps=uniq,
                          ls_unfinished=int(active.sum()))
        return N[:, 1:], f

    @staticmethod
    def _sub_tbl(tbl, ix, H):
        """Tables of the selected windows (indices b * H + h re-based to the subset)."""
        idx = (ix[:, None] * H + torch.arange(H, device=ix.device)[None]).reshape(-1)
        return {k: v[idx] for k, v in tbl.items()}

    # ------------------------------------------------------------------ full plan
    @torch.no_grad()
    def plan(self, n0, lb, D_s, PV_s, wq, wp, cvar_w=0.0, x0=None):
        t0 = time.time()
        xc = self.sp.solve(n0, lb, D_s, PV_s, wq, wp, cvar_w=cvar_w, x0=x0)
        if self.m.dev != "cpu":
            torch.cuda.synchronize()
        t1 = time.time()
        xi = self.sp.integer_plan(xc, n0, lb, D_s, PV_s, wq, wp, cvar_w)
        tbl = self._tables(wq, wp)
        x, f = self.local_search(xi, n0, lb, D_s, PV_s, wq, wp, cvar_w, tbl)
        if self.m.dev != "cpu":
            torch.cuda.synchronize()
        t2 = time.time()
        self.stats.update(continuous_s=t1 - t0, integer_ls_s=t2 - t1, total_s=t2 - t0)
        return x, f
