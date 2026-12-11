"""Decision-focused learning (N1): serving-aware regret loss through a differentiable planner surrogate.

Forecast model: frozen Chronos-2 quantiles -> small *quantile-adjustment head* (shift + lower/upper
spread multipliers, identity at initialisation) for demand and for PV.

Surrogate planner: for the committed lead step, n_hat = argmin_n mean_s cost_tau(n, D_s, PV_s)
over continuous replicas n in [0, nmax], scenarios from the adjusted quantiles via a Gaussian copula,
cost_tau = smoothed version of the exact pooled-routing recourse (teleorch.system.step_cost).
argmin is computed by unrolled projected Adam, so gradients flow to the forecasts.

Loss L = (1-lam) * L_pinball + lam * L_regret + beta * L_calibration,
L_regret = cost(n_hat, actual) - cost(n_star, actual) (n_star: argmin with perfect information),
each term normalised by its value under the unadjusted base forecaster.
Relaxations vs the exact MILP: continuous n, single step (no churn / min-on-time), smooth hinges.
Their effect is quantified by the surrogate-fidelity check (scripts/05_train_dfl.py).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .forecast import QL
from .scenarios import interp_quantiles_torch
from .system import System, step_cost

MED = int(np.argmin(abs(QL - 0.5)))
I10, I90 = int(np.argmin(abs(QL - 0.1))), int(np.argmin(abs(QL - 0.9)))


# --------------------------------------------------------------------------- heads
class QuantileHead(nn.Module):
    """q' = q50 + shift + s_lo (q - q50) below the median, s_up (q - q50) above."""

    def __init__(self, n_feat: int, hidden: int = 32, shift_scale: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.shift_scale = shift_scale

    def forward(self, q, feats, scale):
        """q (..., Q), feats (..., F), scale (...) -> adjusted q (..., Q)."""
        o = self.net(feats)
        shift = self.shift_scale * torch.tanh(o[..., 0]) * scale
        s_lo = torch.exp(torch.clamp(o[..., 1], -2.0, 2.0))
        s_up = torch.exp(torch.clamp(o[..., 2], -2.0, 2.0))
        q50 = q[..., MED:MED + 1]
        dev = q - q50
        ql = torch.as_tensor(QL, dtype=q.dtype, device=q.device)
        s = torch.where(ql < 0.5, s_lo.unsqueeze(-1), s_up.unsqueeze(-1))
        out = q50 + shift.unsqueeze(-1) + s * dev
        return torch.cummax(out, -1).values                       # monotone


def demand_features(qD, D_last, tod_target, H):
    """qD (N, H, Q) torch; D_last (N,); tod_target (N, H) -> (N, H, F)."""
    q50 = qD[..., MED].clamp(min=1e-3)
    spread = (qD[..., I90] - qD[..., I10]) / q50
    lead = torch.arange(H, device=qD.device, dtype=qD.dtype).expand_as(q50) / H
    ang = 2 * np.pi * tod_target / 96.0
    return torch.stack([lead, torch.sin(ang), torch.cos(ang), spread, (q50 - D_last[:, None]) / q50,
                        D_last[:, None].expand_as(q50) / 20.0], -1)


def pv_features(qP, tod_target, doy):
    """qP (N, K, H, Q); tod_target (N, H); doy (N,) -> (N, K, H, F)."""
    N, K, H, _ = qP.shape
    q50 = qP[..., MED]
    spread = qP[..., I90] - qP[..., I10]
    lead = torch.arange(H, device=qP.device, dtype=qP.dtype).view(1, 1, H).expand(N, K, H) / H
    ang = (2 * np.pi * tod_target / 96.0)[:, None, :].expand(N, K, H)
    yr = (2 * np.pi * doy / 365.25)[:, None, None].expand(N, K, H)
    site = torch.eye(K, device=qP.device, dtype=qP.dtype).view(1, K, 1, K).expand(N, K, H, K)
    base = torch.stack([lead, torch.sin(ang), torch.cos(ang), torch.sin(yr), torch.cos(yr), q50, spread], -1)
    return torch.cat([base, site], -1)


# --------------------------------------------------------------------------- surrogate planner
class SurrogatePlanner:
    def __init__(self, sys: System, tau=0.05, iters=40, lr=1.0, device="cuda", dtype=torch.float32):
        self.sys, self.tau, self.iters, self.lr = sys, tau, iters, lr
        self.dev, self.dt = device, dtype
        self.nmax = torch.as_tensor(sys.nmax, dtype=dtype, device=device)
        self.share = torch.as_tensor(sys.nmax * sys.speed / np.sum(sys.nmax * sys.speed), dtype=dtype, device=device)
        self.speed = torch.as_tensor(sys.speed, dtype=dtype, device=device)

    def expected_cost(self, n, D_s, PV_s, tau):
        """n (B, K); D_s (B, S); PV_s (B, S, K) -> (B,)."""
        r = step_cost(self.sys, n[:, None, :].expand(-1, D_s.shape[1], -1), D_s, PV_s, tau=tau)
        return r["cost"].mean(1)

    def init(self, D_s):
        dmed = D_s.median(1).values
        return torch.minimum(self.share * dmed[:, None] / (0.9 * self.speed) + 0.5, self.nmax)

    def argmin(self, D_s, PV_s, differentiable=True, iters=None):
        """Unrolled projected Adam on n."""
        iters = iters or self.iters
        n = self.init(D_s).detach()
        if not differentiable:
            n = n.clone().requires_grad_(True)
        else:
            n = n + 0 * D_s[:, :1]                                  # attach to graph
        m = torch.zeros_like(n)
        v = torch.zeros_like(n)
        b1, b2, eps = 0.8, 0.95, 1e-6
        for i in range(iters):
            if not differentiable:
                n = n.detach().requires_grad_(True)
            f = self.expected_cost(n, D_s, PV_s, self.tau).sum()
            g, = torch.autograd.grad(f, n, create_graph=differentiable)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh = m / (1 - b1 ** (i + 1))
            vh = v / (1 - b2 ** (i + 1))
            lr = self.lr * (0.92 ** i)
            n = torch.minimum(torch.clamp(n - lr * mh / (torch.sqrt(vh + eps)), min=0.0), self.nmax)
        return n if differentiable else n.detach()

    def cost(self, n, D, PV, tau=None):
        """Cost under a single realisation: n (B,K), D (B,), PV (B,K)."""
        return step_cost(self.sys, n, D, PV, tau=tau)["cost"]

    @torch.no_grad()
    def solve(self, D_s, PV_s, n0=None, iters=600, lr=0.3, decay=0.995):
        """Forward solve (no graph): projected Adam to convergence, optional warm start."""
        n = (self.init(D_s) if n0 is None else n0).clone()
        m = torch.zeros_like(n)
        v = torch.zeros_like(n)
        for i in range(iters):
            with torch.enable_grad():
                x = n.detach().requires_grad_(True)
                g, = torch.autograd.grad(self.expected_cost(x, D_s, PV_s, self.tau).sum(), x)
            m = 0.8 * m + 0.2 * g
            v = 0.95 * v + 0.05 * g * g
            step = lr * decay ** i * (m / (1 - 0.8 ** (i + 1))) / torch.sqrt(v / (1 - 0.95 ** (i + 1)) + 1e-6)
            n = torch.minimum(torch.clamp(n - step, min=0.0), self.nmax)
        return n

    def implicit(self, n_star, D_s, PV_s, damping=1e-2):
        """Return n(theta) that equals n_star in value and carries implicit-function-theorem gradients:
        dn/dtheta = -(H_FF + d I)^-1 d(grad_n f)/dtheta on free coordinates (bounds held fixed).
        D_s / PV_s must depend on theta through the autograd graph."""
        K = n_star.shape[1]
        x = n_star.detach().requires_grad_(True)
        f = self.expected_cost(x, D_s, PV_s, self.tau).sum()
        g, = torch.autograd.grad(f, x, create_graph=True)                       # (B, K), depends on theta
        rows = []
        for k in range(K):
            hk, = torch.autograd.grad(g[:, k].sum(), x, retain_graph=True)
            rows.append(hk)
        Hs = torch.stack(rows, 1).detach()                                       # (B, K, K)
        free = ((n_star > 1e-3) & (n_star < self.nmax - 1e-3)).to(Hs.dtype)
        Fm = free[:, :, None] * free[:, None, :]
        scale = Hs.diagonal(dim1=1, dim2=2).abs().mean(1).clamp(min=1e-3)[:, None, None]
        eye = torch.eye(K, dtype=Hs.dtype, device=Hs.device)
        A = Hs * Fm + (1 - free)[:, :, None] * eye + damping * scale * eye
        Ainv = torch.linalg.inv(A)
        # n(theta) = n* - Ainv @ (g(theta) - g(theta).detach) restricted to free coordinates
        dg = (g - g.detach()) * free
        return n_star.detach() - torch.einsum("bij,bj->bi", Ainv, dg) * free


# --------------------------------------------------------------------------- losses
def pinball_t(q, y):
    ql = torch.as_tensor(QL, dtype=q.dtype, device=q.device)
    d = y.unsqueeze(-1) - q
    return torch.maximum(ql * d, (ql - 1) * d).mean()


def calibration_t(q, y, kappa):
    """Soft PIT calibration: (mean sigmoid((q_j - y)/kappa) - tau_j)^2 averaged over levels."""
    ql = torch.as_tensor(QL, dtype=q.dtype, device=q.device)
    below = torch.sigmoid((q - y.unsqueeze(-1)) / kappa).reshape(-1, len(QL)).mean(0)
    return ((below - ql) ** 2).mean()


def scenarios_torch(qD_h, qP_h, U, kwp):
    """qD_h (B, Q), qP_h (B, K, Q), U (B, S, 1+K) -> D_s (B, S), PV_s (B, S, K) kW."""
    B, S = U.shape[:2]
    K = qP_h.shape[1]
    D_s = interp_quantiles_torch(qD_h[:, None, :].expand(B, S, -1), U[..., 0])
    PV_s = interp_quantiles_torch(qP_h[:, None, :, :].expand(B, S, K, -1), U[..., 1:])
    return D_s.clamp(min=0.0), PV_s.clamp(min=0.0) * kwp
