"""Batched GPU solver of the shared per-step routing problem (the same problem as the routing LP in
teleorch/v2/milp.py, `Planner.route`), used inside the practical planner (results_v2/).

For fixed integer replicas n (K sites), one pooled origin, demand D, PV and warm-up power:
    min_L,U sum_k [c_e dt_h e_k L_k + c_g dt_h (P_k - PV_k)^+] + c_u (dt_s (sum_k g_k(L_k) + U) - eps dt_s D)^+
    s.t. sum_k L_k + U = D, 0 <= L_k <= 0.98 n_k speed_k, U >= 0
with P_k = p_idle n_k + e_k L_k + warm_k and g_k(L) = L * P(wait > budget_k | n_k, L) (Erlang-C, convex in L).
Solved by Lagrangian duality: mu in [0, c_u] prices the pooled SLO hinge, lambda prices the demand
balance; for given (lambda, mu) each site's load solves min phi_k(L) - lambda L in closed form from a
node table of g'(L) (G intervals, g' linearly interpolated, i.e. g piecewise quadratic). mu is found by
bisection on the hinge, lambda by bisection on the balance. The returned cost is always the EXACT cost
(Erlang-C) at the recovered loads, so it is feasible; its suboptimality against the LP is check P0.
Multiple origins (Step 4) are handled by the LP router; this solver accepts one pooled origin.
"""
from __future__ import annotations

import torch

from .cost import Model


def tail_t(speed, budget, wq, n, L, N):
    """P(wait > budget) for M/M/n in torch (all broadcast); mirrors cost.tail_table."""
    a = L / speed
    B = torch.ones_like(a)
    for j in range(1, N + 1):
        B = torch.where(j <= n, a * B / (j + a * B), B)
    ok = a < n
    C = torch.where(ok, n * B / torch.where(ok, n - a * (1 - B), torch.ones_like(B)), torch.ones_like(B))
    rate = (n * speed - L) / wq
    v = torch.where(ok & (budget > 0), C * torch.exp(-(rate * budget).clamp(min=0.0)), torch.ones_like(B))
    return torch.where(L > 0, v, torch.zeros_like(v)).clamp(0.0, 1.0)


class GPURouter:
    def __init__(self, m: Model, G=96, mu_iters=24, lam_iters=10, theta_iters=16, max_bucket=1 << 15):
        self.m, self.G, self.mu_iters, self.lam_iters, self.theta_iters = m, G, mu_iters, lam_iters, theta_iters
        # largest routing batch per call (= largest CUDA-graph bucket). v2 cap 32768:
        # fits the 10 GB RTX 3080 without spill, avoids padding to 262144; plans are bit-identical across caps
        self.BUCKETS = tuple(b for b in (8192, 65536, 262144) if b < max_bucket) + (int(max_bucket),)
        cfg = m.cfg
        self.dt_h, self.dt_s, self.eps = cfg.dt_h, cfg.dt_s, 1.0 - cfg.slo_quantile
        self.ce, self.cg, self.cu = cfg.c_energy, cfg.c_grid, cfg.c_unserved
        self.a = self.ce * self.dt_h * m.e_dyn                 # marginal energy cost per load unit (K,)
        self.b = self.cg * self.dt_h * m.e_dyn                 # extra marginal grid cost above PV (K,)

    # ------------------------------------------------------------------ g' node tables
    def tables(self, wq, wp):
        """wq, wp (T,) request sizes -> dict of node loads Ln (T, K, N+1, G+1) and g' at nodes."""
        m = self.m
        T, K, N, G = wq.shape[0], len(m.speed), m.N, self.G
        n = torch.arange(N + 1, dtype=m.dt, device=m.dev).view(1, 1, N + 1, 1)
        v = torch.linspace(0, 1, G + 1, dtype=m.dt, device=m.dev)
        u = (1 - (1 - v) ** 3).view(1, 1, 1, G + 1)                           # nodes dense near capacity (steep g')
        sp = m.speed.view(1, K, 1, 1)
        cap = 0.98 * n * sp
        Ln = cap * u                                                           # (1, K, N+1, G+1)
        bud = (m.cfg.ttft_slo_s - wp.view(T, 1, 1, 1) / sp - m.rtt.view(1, K, 1, 1))
        w = wq.view(T, 1, 1, 1)
        h = 1e-4 * cap.clamp(min=1.0)
        lo, hi = (Ln - h).clamp(min=0.0), torch.minimum(Ln + h, cap)
        g = lambda L: L * tail_t(sp, bud, w, n, L, N)
        gp = (g(hi.expand(T, -1, -1, -1)) - g(lo.expand(T, -1, -1, -1))) / (hi - lo).clamp(min=1e-12)
        gp = torch.cummax(gp, -1).values                                       # enforce monotone (convexity)
        gn = g(Ln.expand(T, -1, -1, -1))                                       # g at the nodes
        return dict(Ln=Ln.expand(T, -1, -1, -1).contiguous(), gp=gp.contiguous(), gn=gn.contiguous(), bud=bud, wq=w)

    # ------------------------------------------------------------------ exact step cost at given loads
    def exact(self, n, L, U, D, PV, warm, bud, wq):
        """Exact parallel-accounting step cost (cost.step with no backlog). n, L, PV, warm (E, K); U, D (E,);
        bud (E, K), wq (E,). Returns dict of terms (E,)."""
        m = self.m
        P = m.p_idle * n + m.e_dyn * L + warm
        grid = (P - PV).clamp(min=0.0)
        g = L * tail_t(m.speed, bud, wq.unsqueeze(-1), n, L, m.N)
        viol = (self.dt_s * (g.sum(-1) + U) - self.eps * self.dt_s * D).clamp(min=0.0)
        # cost.step: viol = (req - min(comp, req) - eps req)^+ with comp = sum L (1 - v) = sum L - sum g, req = D dt
        return dict(energy=self.dt_h * self.ce * P.sum(-1), grid=self.dt_h * self.cg * grid.sum(-1), slo=self.cu * viol)

    # ------------------------------------------------------------------ solve
    def _loads(self, lam, mu, gp, Ln, cap, Lpv):
        """Per-site minimiser of phi_k(L) - lam L. lam, mu (E, 1); gp, Ln (E, K, G+1); cap, Lpv (E, K)."""
        md = (mu * self.dt_s).clamp(min=1e-12)

        def inv(y):                                         # L with g'(L) = y (linear in g' between nodes)
            i = torch.searchsorted(gp, y.unsqueeze(-1).contiguous()).squeeze(-1)
            i = i.clamp(1, gp.shape[-1] - 1)
            g0, g1 = gp.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1), gp.gather(-1, i.unsqueeze(-1)).squeeze(-1)
            L0, L1 = Ln.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1), Ln.gather(-1, i.unsqueeze(-1)).squeeze(-1)
            t = ((y - g0) / (g1 - g0).clamp(min=1e-12)).clamp(0.0, 1.0)
            L = L0 + t * (L1 - L0)
            L = torch.where(y >= gp[..., -1], cap, L)
            return torch.where(y <= gp[..., 0], torch.zeros_like(L), L)

        L1 = inv((lam - self.a) / md)                       # below the PV point
        L2 = inv((lam - self.a - self.b) / md)              # above the PV point
        L = torch.where(L1 <= Lpv, L1, torch.where(L2 >= Lpv, L2, Lpv))
        return torch.minimum(L, cap)

    @torch.no_grad()
    def route(self, n, D, PV, warm, tbl, ti, chunk=None):
        """n (E, K) integer replicas; D (E,); PV, warm (E, K) kW; tbl from tables; ti (E,) table index.
        Returns loads (E, K), unserved (E,) and the exact cost terms at those loads. On CUDA the solver
        runs as captured CUDA graphs (batch padded to power-of-two buckets; identical arithmetic)."""
        out = []
        chunk = chunk or self.BUCKETS[-1]
        for s in range(0, n.shape[0], chunk):
            sl = slice(s, s + chunk)
            if self.use_graphs and n.is_cuda:
                out.append(self._route_graph(n[sl], D[sl], PV[sl], warm[sl], tbl, ti[sl]))
            else:
                out.append(self._route(n[sl], D[sl], PV[sl], warm[sl], tbl, ti[sl]))
        return {k: torch.cat([o[k] for o in out]) for k in out[0]}

    use_graphs = True

    def warmup(self, tbl):
        """Capture the CUDA graphs of all buckets for this table size (call once before timing)."""
        K = len(self.m.speed)
        for b in self.BUCKETS:
            z = torch.zeros(b, K, device=self.m.dev, dtype=self.m.dt)
            self._route_graph(torch.ones_like(z), torch.zeros(b, device=self.m.dev, dtype=self.m.dt), z, z, tbl,
                              torch.zeros(b, device=self.m.dev, dtype=torch.long))

    def _route_graph(self, n, D, PV, warm, tbl, ti):
        E, K = n.shape
        Bk = next(b for b in self.BUCKETS if b >= E)                       # few fixed sizes: graphs reused
        T = tbl["gp"].shape[0]
        if not hasattr(self, "_graphs"):
            self._graphs, self._tbl_static = {}, {}
        if T not in self._tbl_static:
            self._tbl_static[T] = {k: v.clone() for k, v in tbl.items()}
        st = self._tbl_static[T]
        for k, v in tbl.items():
            if st[k].data_ptr() != v.data_ptr():
                st[k].copy_(v)
        key = (Bk, T)
        if key not in self._graphs:
            dev, dt = n.device, n.dtype
            ins = dict(n=torch.ones(Bk, K, device=dev, dtype=dt), D=torch.zeros(Bk, device=dev, dtype=dt),
                       PV=torch.zeros(Bk, K, device=dev, dtype=dt), warm=torch.zeros(Bk, K, device=dev, dtype=dt),
                       ti=torch.zeros(Bk, device=dev, dtype=torch.long))
            s_ = torch.cuda.Stream()
            s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                for _ in range(2):
                    self._route(ins["n"], ins["D"], ins["PV"], ins["warm"], st, ins["ti"])
            torch.cuda.current_stream().wait_stream(s_)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                outs = self._route(ins["n"], ins["D"], ins["PV"], ins["warm"], st, ins["ti"])
            self._graphs[key] = (g, ins, outs)
        g, ins, outs = self._graphs[key]
        ins["n"].fill_(1.0); ins["D"].zero_(); ins["PV"].zero_(); ins["warm"].zero_(); ins["ti"].zero_()
        ins["n"][:E].copy_(n); ins["D"][:E].copy_(D); ins["PV"][:E].copy_(PV); ins["warm"][:E].copy_(warm)
        ins["ti"][:E].copy_(ti)
        g.replay()
        return {k: v[:E].clone() for k, v in outs.items()}

    def _route(self, n, D, PV, warm, tbl, ti):
        m = self.m
        E, K = n.shape
        ni = n.round().long().clamp(0, m.N)
        kk = torch.arange(K, device=n.device).view(1, K)
        gp = tbl["gp"][ti.view(E, 1), kk, ni]                                  # (E, K, G+1)
        gn = tbl["gn"][ti.view(E, 1), kk, ni]
        Ln = tbl["Ln"][ti.view(E, 1), kk, ni]
        cap = 0.98 * n * m.speed
        Lpv = ((PV - m.p_idle * n - warm) / m.e_dyn).clamp(min=0.0)
        bud = tbl["bud"][ti, :, 0, 0]                                          # (E, K)
        wq = tbl["wq"][ti, 0, 0, 0]
        Dc = D.view(E, 1)

        def illinois(f, a, b, fa, fb, sa, sb, iters):
            """Vectorised Illinois (bracketed false position) for increasing-or-decreasing f with
            fa, fb of opposite sign; carries the solutions sa, sb (tuples) of both bracket ends."""
            for _ in range(iters):
                den = (fb - fa)
                x = torch.where(den.abs() > 1e-30, b - fb * (b - a) / torch.where(den.abs() > 1e-30, den, torch.ones_like(den)),
                                0.5 * (a + b))
                lo_, hi_ = torch.minimum(a, b), torch.maximum(a, b)
                x = torch.where((x <= lo_) | (x >= hi_), 0.5 * (a + b), x)
                fx, sx = f(x)
                flip = (fx * fb) < 0                                           # root between x and b
                a, fa = torch.where(flip, b, a), torch.where(flip, fb, fa * 0.5)
                sa = tuple(torch.where(flip.view(-1, *[1] * (u.dim() - 1)), w, u) for u, w in zip(sa, sb))
                b, fb, sb = x, fx, sx
            return a, b, fa, fb, sa, sb

        def lam_solve(mu):
            """Balance for given mu (E,1): returns loads and U; lambda in [0, mu dt_s] (U > 0 at the cap)."""
            md = mu * self.dt_s
            Lc = self._loads(md, mu, gp, Ln, cap, Lpv)
            short = Lc.sum(-1, keepdim=True) <= Dc
            lo, hi = torch.zeros_like(mu), md.clone()
            La, Lb = torch.zeros_like(Lc), Lc
            for _ in range(self.lam_iters):                                    # bisection keeps the bracket
                mid = 0.5 * (lo + hi)
                Lm = self._loads(mid, mu, gp, Ln, cap, Lpv)
                over = Lm.sum(-1, keepdim=True) > Dc
                hi, Lb = torch.where(over, mid, hi), torch.where(over, Lm, Lb)
                lo, La = torch.where(over, lo, mid), torch.where(over, La, Lm)
            sa_, sb_ = La.sum(-1, keepdim=True), Lb.sum(-1, keepdim=True)
            t = ((Dc - sa_) / (sb_ - sa_).where((sb_ - sa_).abs() > 1e-12, torch.ones_like(sa_))).clamp(0, 1)
            L = torch.where(short, Lc, La + t * (Lb - La))                     # exact balance (flats handled)
            U = (Dc - L.sum(-1, keepdim=True)).clamp(min=0.0).squeeze(-1)
            return L, U

        def g_tab(L):
            """g(L) from the node table (piecewise quadratic, consistent with the interpolated g')."""
            i = torch.searchsorted(Ln, L.unsqueeze(-1).contiguous()).squeeze(-1).clamp(1, Ln.shape[-1] - 1)
            L0 = Ln.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1)
            L1 = Ln.gather(-1, i.unsqueeze(-1)).squeeze(-1)
            g0 = gn.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1)
            p0 = gp.gather(-1, (i - 1).unsqueeze(-1)).squeeze(-1)
            p1 = gp.gather(-1, i.unsqueeze(-1)).squeeze(-1)
            dL = (L - L0).clamp(min=0.0)
            return g0 + p0 * dL + 0.5 * (p1 - p0) / (L1 - L0).clamp(min=1e-12) * dL * dL

        def hinge(L, U):
            g = L * tail_t(m.speed, bud, wq.unsqueeze(-1), n, L, m.N)
            return self.dt_s * (g.sum(-1) + U) - self.eps * self.dt_s * D

        def cost_tab(L, U):
            P = m.p_idle * n + m.e_dyn * L + warm
            viol = (self.dt_s * (g_tab(L).sum(-1) + U) - self.eps * self.dt_s * D).clamp(min=0.0)
            return self.dt_h * self.ce * P.sum(-1) + self.dt_h * self.cg * (P - PV).clamp(min=0.0).sum(-1) + self.cu * viol

        def cost(L, U):
            c = self.exact(n, L, U, D, PV, warm, bud, wq)
            return c["energy"] + c["grid"] + c["slo"], c

        def fmu(lm):
            L, U = lam_solve(lm.exp())
            return hinge(L, U).unsqueeze(-1), (L, U.unsqueeze(-1))

        lmin = torch.full((E, 1), float(torch.log(torch.tensor(1e-7))), dtype=n.dtype, device=n.device)
        lmax = torch.full_like(lmin, float(torch.log(torch.tensor(self.cu))))
        f0, s0 = fmu(lmin)
        f1, s1 = fmu(lmax)
        # hinge decreases in mu; if it is still positive at c_u the violation is unavoidable (keep mu = c_u)
        a, b, fa, fb, sa, sb = illinois(fmu, lmin, lmax, f0, f1.where(f1 <= 0, torch.full_like(f1, -1e-9)),
                                        s0, s1, self.mu_iters)
        pos_a = (fa > 0)
        (La, Ua), (Lb, Ub) = sa, sb
        Ll = torch.where(pos_a, La, Lb)
        Lh = torch.where(pos_a, Lb, La)
        Ul = torch.where(pos_a, Ua, Ub).squeeze(-1)
        Uh = torch.where(pos_a, Ub, Ua).squeeze(-1)
        # degenerate prices (flat segments, e.g. dropping vs grid power at equal marginal cost): the optimum
        # lies on the segment between the two bracket solutions (both balance demand); the exact cost is
        # convex along it -> ternary search on theta
        lo_t = torch.zeros(E, 1, dtype=n.dtype, device=n.device)
        hi_t = torch.ones_like(lo_t)
        mix = lambda t: (Ll + t * (Lh - Ll), Ul + t.squeeze(-1) * (Uh - Ul))
        for _ in range(self.theta_iters):
            t1 = lo_t + (hi_t - lo_t) / 3
            t2 = hi_t - (hi_t - lo_t) / 3
            f1_, _ = cost(*mix(t1))
            f2_, _ = cost(*mix(t2))
            left = (f1_ <= f2_).unsqueeze(-1)
            hi_t = torch.where(left, t2, hi_t)
            lo_t = torch.where(left, lo_t, t1)
        cands = [(Ll, Ul), (Lh, Uh), mix(0.5 * (lo_t + hi_t)), (s1[0], s1[1].squeeze(-1))]
        best, bL, bU, bc = None, None, None, None
        for L, U in cands:
            tot, c = cost(L, U)
            if best is None:
                best, bL, bU, bc = tot, L, U, c
            else:
                bt = tot < best
                best = torch.where(bt, tot, best)
                bL = torch.where(bt.unsqueeze(-1), L, bL)
                bU = torch.where(bt, U, bU)
                bc = {k: torch.where(bt, c[k], bc[k]) for k in c}
        return dict(load=bL, unserved=bU, cost=best, **bc)
