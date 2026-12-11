"""v2 planner: scenario-based multi-step replica planning on the shared cost model (cost.py).

Decision at time t (lead = 1): ready replicas x[h, k] for steps t+1.. t+H-1 at every site; the
replicas ready at t are already committed. Objective = mean over scenarios of the smoothed
multi-step cost (energy + grid + SLO penalty + starts, routing as recourse), optionally plus
w * CVaR_alpha. Constraints (projected): Plan-Guard lower bounds (floor, min-on), site maxima,
per-step ramp limit. The committed step t+1 is made integer by enumerating floor/ceil per site
(2^K combinations) under the *exact* cost. The same class gives implicit-function-theorem
gradients of the continuous solution for decision-focused training.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

from .cost import Model, rollout


def cvar_top(c, alpha):
    """CVaR_alpha of equally weighted scenario costs c (..., S): mean of the worst (1-alpha) mass."""
    S = c.shape[-1]
    m = (1.0 - alpha) * S
    k = int(np.floor(m))
    srt = torch.sort(c, -1, descending=True).values
    out = srt[..., :k].sum(-1) if k else torch.zeros_like(c[..., 0])
    if m - k > 1e-9:
        out = out + (m - k) * srt[..., k]
    return out / m


class SmoothPlanner:
    def __init__(self, m: Model, tau=0.1, iters=200, warm_iters=80, lr=0.4, decay=0.985, alpha=None,
                 newton_iters=60, newton_chunk=128, eig_floor=1e-4):
        self.m, self.tau = m, tau
        self.iters, self.warm_iters, self.lr, self.decay = iters, warm_iters, lr, decay
        self.newton_iters, self.newton_chunk, self.eig_floor = newton_iters, newton_chunk, eig_floor
        self.reset_stats()
        self.alpha = m.cfg.cvar_alpha if alpha is None else alpha
        cfg = m.cfg
        assert cfg.lead == 1, "v2 planner assumes a plan-to-ready delay of one step"
        self.ramp = torch.clamp(torch.round(cfg.max_ramp_frac * m.nmax), min=2.0)

    # ------------------------------------------------------------------ objective
    def scen_cost(self, x, n0, D_s, PV_s, wq, wp, tau="default"):
        """x (B, H-1, K); n0 (B, K); D_s (B, S, H); PV_s (B, S, H, K); wq, wp (B, S, H)
        -> per-scenario cost dict of (B, S)."""
        tau = self.tau if tau == "default" else tau
        n = torch.cat([n0.unsqueeze(1), x], 1).unsqueeze(1)
        n = n.expand(-1, D_s.shape[1], -1, -1)
        return rollout(self.m, n, D_s, wq, wp, PV_s, tau=tau, parallel=True)

    def objective(self, x, n0, D_s, PV_s, wq, wp, cvar_w=0.0, tau="default"):
        c = self.scen_cost(x, n0, D_s, PV_s, wq, wp, tau)["cost"]
        f = c.mean(-1)
        if cvar_w:
            f = f + cvar_w * cvar_top(c, self.alpha)
        return f

    # ------------------------------------------------------------------ constraints
    def project(self, x, n0, lb):
        """lb (B, H-1, K) lower bounds; ramp chain from n0."""
        nmax = self.m.nmax
        x = torch.minimum(torch.maximum(x, lb), nmax)
        out, prev = [], n0
        for h in range(x.shape[1]):
            xh = torch.minimum(torch.maximum(x[:, h], prev - self.ramp), prev + self.ramp)
            xh = torch.minimum(torch.maximum(xh, lb[:, h]), nmax)
            out.append(xh)
            prev = xh
        return torch.stack(out, 1)

    # ------------------------------------------------------------------ forward solve
    def init(self, n0, D_s):
        """Capacity-share start: replicas for the scenario-median demand at 90 % utilisation."""
        m = self.m
        share = m.nmax * m.speed / (m.nmax * m.speed).sum()
        dmed = D_s.median(1).values[:, 1:]                                   # (B, H-1)
        return torch.minimum(share * dmed.unsqueeze(-1) / (0.9 * m.speed) + 0.5, m.nmax)

    def high(self, n0, D_s):
        """Generous start: capacity share of 1.3 x the highest scenario demand at 80 % utilisation."""
        m = self.m
        share = m.nmax * m.speed / (m.nmax * m.speed).sum()
        dmax = D_s.max(1).values[:, 1:]
        return torch.minimum(share * 1.3 * dmax.unsqueeze(-1) / (0.8 * m.speed) + 1.0, m.nmax)

    @torch.no_grad()
    def _descend(self, x, n0, lb, D_s, PV_s, wq, wp, cvar_w, iters, lr0, lr1):
        """Projected Adam with an exponentially decaying step lr0 -> lr1."""
        mo = torch.zeros_like(x)
        v = torch.zeros_like(x)
        for i in range(iters):
            lr = lr0 * (lr1 / lr0) ** (i / max(iters - 1, 1))
            with torch.enable_grad():
                xx = x.detach().requires_grad_(True)
                g, = torch.autograd.grad(self.objective(xx, n0, D_s, PV_s, wq, wp, cvar_w).sum(), xx)
            mo = 0.8 * mo + 0.2 * g
            v = 0.95 * v + 0.05 * g * g
            step = lr * (mo / (1 - 0.8 ** (i + 1))) / torch.sqrt(v / (1 - 0.95 ** (i + 1)) + 1e-8)
            x = self.project(x - step, n0, lb)
        return x

    # ------------------------------------------------------------------ second order
    def reset_stats(self):
        self.stats = dict(newton_steps=0, regularised=0, newton_accepted=0, gradient_accepted=0,
                          no_progress=0, converged=0, hit_iter_cap=0, instances=0, hess_fallback=0)

    def hessian(self, x, n0, D_s, PV_s, wq, wp, cvar_w=0.0, keep_graph=False):
        """Objective f (B,), gradient g (B, V) and Hessian H (B, V, V) at x, all instances at once:
        the V Hessian-vector products are batched with is_grads_batched (loop fallback). With
        keep_graph, g keeps its graph (for implicit gradients w.r.t. the forecast)."""
        B, shp = x.shape[0], x.shape[1:]
        V = int(np.prod(shp))
        xx = x.detach().requires_grad_(True)
        f = self.objective(xx, n0, D_s, PV_s, wq, wp, cvar_w)
        g, = torch.autograd.grad(f.sum(), xx, create_graph=True)
        basis = torch.eye(V, dtype=x.dtype, device=x.device).reshape(V, 1, *shp).expand(V, B, *shp)
        try:
            Hb, = torch.autograd.grad(g, xx, grad_outputs=basis, is_grads_batched=True, retain_graph=keep_graph)
            H = Hb.reshape(V, B, V).transpose(0, 1)
        except RuntimeError:
            self.stats["hess_fallback"] += 1
            gf = g.reshape(B, V)
            rows = [torch.autograd.grad(gf[:, i].sum(), xx, retain_graph=True)[0].reshape(B, V) for i in range(V)]
            H = torch.stack(rows, 1)
        H = 0.5 * (H + H.transpose(1, 2)).detach()
        g = g.reshape(B, V)
        return f.detach(), (g if keep_graph else g.detach()), H

    def _bounds(self, x, n0, lb):
        """Effective per-coordinate lower / upper bounds from Plan-Guard, nmax and the ramp chain
        (neighbours held at their current values), each (B, H-1, K)."""
        prev = torch.cat([n0.unsqueeze(1), x[:, :-1]], 1)
        lo = torch.maximum(lb, prev - self.ramp)
        hi = torch.minimum(self.m.nmax.expand_as(x), prev + self.ramp)
        lo[:, :-1] = torch.maximum(lo[:, :-1], x[:, 1:] - self.ramp)
        hi[:, :-1] = torch.minimum(hi[:, :-1], x[:, 1:] + self.ramp)
        return lo, hi

    @torch.no_grad()
    def _newton(self, x, n0, lb, D_s, PV_s, wq, wp, cvar_w):
        """Damped projected Newton (Bertsekas-style active set). Coordinates at an effective bound with
        the gradient pushing outward are held fixed; on the free block the Hessian is eigendecomposed
        and eigenvalues are floored at eig_floor * max|eigenvalue| (absolute value taken, so indefinite
        Hessians give a descent direction); every such step is counted as regularised. A batched
        backtracking line search over Newton steps alpha = 2^-k (k = 0..9) and equally scaled
        projected-gradient steps keeps the best strict decrease; an instance stops when no candidate
        decreases f by more than 1e-7 |f| (float32 resolution) or after newton_iters steps."""
        alphas = 2.0 ** -torch.arange(10, dtype=x.dtype, device=x.device)
        nA = alphas.numel()
        out = []
        for s0 in range(0, x.shape[0], self.newton_chunk):
            sl = slice(s0, s0 + self.newton_chunk)
            X = x[sl].clone()
            a = [t[sl] for t in (n0, lb, D_s, PV_s, wq, wp)]
            B, shp = X.shape[0], X.shape[1:]
            V = int(np.prod(shp))
            act = torch.ones(B, dtype=torch.bool, device=X.device)
            self.stats["instances"] += B
            for it in range(self.newton_iters):
                ix = act.nonzero().squeeze(1)
                if ix.numel() == 0:
                    break
                b = ix.numel()
                n0a, lba, Da, Pa, qa, pa = [t[ix] for t in a]
                xa = X[ix]
                with torch.enable_grad():
                    f, g, H = self.hessian(xa, n0a, Da, Pa, qa, pa, cvar_w)
                lo, hi = self._bounds(xa, n0a, lba)
                gs = g.view(b, *shp)
                fixed = ((xa <= lo + 1e-4) & (gs > 0)) | ((xa >= hi - 1e-4) & (gs < 0))
                free = (~fixed).reshape(b, V).to(X.dtype)
                Fm = free[:, :, None] * free[:, None, :]
                dscale = ((H.diagonal(dim1=1, dim2=2).abs() * free).sum(1) / free.sum(1).clamp(min=1)).clamp(min=1e-6)
                eye = torch.eye(V, dtype=X.dtype, device=X.device)
                Hf = H * Fm + (1 - free)[:, :, None] * eye * dscale[:, None, None]
                ev, Q = torch.linalg.eigh(Hf)
                lmax = ev.abs().max(1, keepdim=True).values.clamp(min=1e-12)
                floor = self.eig_floor * lmax
                reg = (ev < floor).any(1)
                lam = torch.maximum(ev.abs(), floor)
                gF = g * free
                p = -(Q @ ((Q.transpose(1, 2) @ gF.unsqueeze(-1)) / lam.unsqueeze(-1))).squeeze(-1) * free
                gn = gF.norm(dim=1, keepdim=True).clamp(min=1e-12)
                d = -gF * (p.norm(dim=1, keepdim=True) / gn)                    # gradient step, same length
                cand = torch.cat([xa.reshape(b, 1, V) + alphas[None, :, None] * p[:, None],
                                  xa.reshape(b, 1, V) + alphas[None, :, None] * d[:, None]], 1)   # (b, 2nA, V)
                C = cand.shape[1]
                rep = lambda t: t.repeat_interleave(C, 0)
                cand = self.project(cand.reshape(b * C, *shp), rep(n0a), rep(lba))
                fc = self.objective(cand, rep(n0a), rep(Da), rep(Pa), rep(qa), rep(pa), cvar_w).view(b, C)
                fb, kb = fc.min(1)
                ok = fb < f - 1e-7 * f.abs().clamp(min=1.0)
                xn = cand.view(b, C, *shp)[torch.arange(b, device=X.device), kb]
                X[ix[ok]] = xn[ok]
                st = self.stats
                st["newton_steps"] += b
                st["regularised"] += int(reg.sum())
                st["newton_accepted"] += int((ok & (kb < nA)).sum())
                st["gradient_accepted"] += int((ok & (kb >= nA)).sum())
                st["no_progress"] += int((~ok).sum())
                st["converged"] += int((~ok).sum())
                act[ix[~ok]] = False
            st = self.stats
            st["hit_iter_cap"] += int(act.sum())
            out.append(X)
        return torch.cat(out)

    @torch.no_grad()
    def solve(self, n0, lb, D_s, PV_s, wq, wp, cvar_w=0.0, x0=None, iters=None, chunk=768, return_obj=False):
        """Multi-start solve: capacity-share start, generous start and (if given) the warm start(s) x0 (tensor or
        list of tensors, Step 2 restart policy R1),
        each run through two projected-Adam phases (0.4 -> 2e-3, then a restart 0.05 -> 2e-4) and a
        damped projected Newton phase (_newton); the start with the lowest objective is kept per
        instance."""
        iters = iters or self.iters
        out, objs = [], []
        for s in range(0, n0.shape[0], chunk):
            sl = slice(s, s + chunk)
            a = (n0[sl], lb[sl], D_s[sl], PV_s[sl], wq[sl], wp[sl])
            x0s = [] if x0 is None else (list(x0) if isinstance(x0, (list, tuple)) else [x0])   # extra starts
            starts = [self.init(a[0], a[2]), self.high(a[0], a[2])] + [z[sl] for z in x0s]
            ns = len(starts)
            rep = lambda t: t.repeat(ns, *[1] * (t.dim() - 1))
            ra = [rep(t) for t in a]
            X = self.project(torch.cat(starts), ra[0], ra[1])
            X = self._descend(X, *ra, cvar_w, iters, self.lr, 2e-3)
            X = self._descend(X, *ra, cvar_w, iters // 2, 0.05, 2e-4)
            if self.newton_iters:
                X = self._newton(X, *ra, cvar_w)
            f = self.objective(X, *ra[:1], *ra[2:], cvar_w).view(ns, -1)
            best = f.argmin(0)
            B = a[0].shape[0]
            out.append(X.view(ns, B, *X.shape[1:])[best, torch.arange(B, device=X.device)])
            objs.append(f.min(0).values)
        x = torch.cat(out)
        return (x, torch.cat(objs)) if return_obj else x

    # ------------------------------------------------------------------ integer commitment
    @torch.no_grad()
    def commit(self, x, n0, lb, D_s, PV_s, wq, wp, cvar_w=0.0, h=0, chunk=64):
        """Integer replicas for decision step h (h = 0 is step t+1, the MPC commitment), given that
        x[:h] is already integer: best floor/ceil combination per site under the exact cost
        (later steps rounded). Returns (B, K)."""
        K = x.shape[-1]
        combos = torch.tensor(list(itertools.product((0.0, 1.0), repeat=K)), dtype=x.dtype, device=x.device)
        C = combos.shape[0]
        best = []
        for s in range(0, x.shape[0], chunk):
            xs = x[s:s + chunk]
            B = xs.shape[0]
            cand = torch.floor(xs[:, h]).unsqueeze(1) + combos.unsqueeze(0)            # (B, C, K)
            cand = torch.minimum(torch.maximum(cand, lb[s:s + chunk, h].unsqueeze(1)), self.m.nmax)
            prev = (n0[s:s + chunk] if h == 0 else xs[:, h - 1]).unsqueeze(1)
            cand = torch.minimum(torch.maximum(cand, prev - self.ramp), prev + self.ramp)
            xc = torch.round(xs).unsqueeze(1).repeat(1, C, 1, 1)
            xc[:, :, :h] = xs[:, :h].unsqueeze(1)
            xc[:, :, h] = cand
            xc = xc.reshape(B * C, *xs.shape[1:])
            rep = lambda a: a[s:s + chunk].repeat_interleave(C, 0)
            f = self.objective(xc, rep(n0), rep(D_s), rep(PV_s), rep(wq), rep(wp), cvar_w, tau=None)
            best.append(cand[torch.arange(B), f.view(B, -1).argmin(1)])
        return torch.cat(best)

    @torch.no_grad()
    def integer_plan(self, x, n0, lb, D_s, PV_s, wq, wp, cvar_w=0.0):
        """Whole plan made integer step by step with the commitment rule (used for exact scoring)."""
        x = x.clone()
        for h in range(x.shape[1]):
            x[:, h] = self.commit(x, n0, lb, D_s, PV_s, wq, wp, cvar_w, h=h)
        return x

    # ------------------------------------------------------------------ implicit gradients
    def implicit(self, x_star, n0, lb, D_s, PV_s, wq, wp, cvar_w=0.0, damping=1e-2):
        """x(theta) equal to x_star in value, carrying IFT gradients dx/dtheta = -(H_FF + dI)^-1 dg/dtheta
        on free coordinates (coordinates at a bound held fixed). D_s / PV_s carry the theta graph."""
        B = x_star.shape[0]
        shp = x_star.shape[1:]
        V = int(np.prod(shp))
        _, g, Hs = self.hessian(x_star, n0, D_s, PV_s, wq, wp, cvar_w, keep_graph=True)
        xs = x_star.detach().reshape(B, V)
        lbf = lb.reshape(B, V)
        nm = self.m.nmax.expand(*shp).reshape(1, V)
        free = ((xs > lbf + 1e-3) & (xs < nm - 1e-3)).to(Hs.dtype)
        Fm = free[:, :, None] * free[:, None, :]
        scale = Hs.diagonal(dim1=1, dim2=2).abs().mean(1).clamp(min=1e-6)[:, None, None]
        eye = torch.eye(V, dtype=Hs.dtype, device=Hs.device)
        A = Hs * Fm + (1 - free)[:, :, None] * eye + damping * scale * eye
        dg = (g - g.detach()) * free
        dx = torch.linalg.solve(A, dg.unsqueeze(-1)).squeeze(-1) * free
        return (xs - dx).reshape(B, *shp)
