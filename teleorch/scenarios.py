"""Joint demand/PV scenario generation from marginal quantile forecasts (Gaussian copula).

Each scenario draws one latent uniform per series (demand + K PV sites) that is shared
across the horizon (error persistence), with cross-series dependence from a correlation
matrix estimated on training PIT values. `corr=None` gives independent marginals (ablation).
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.stats import norm, qmc

from .forecast import QL


def latent_uniforms(S: int, corr: np.ndarray | None, dim: int, seed: int = 0) -> np.ndarray:
    """(S, dim) uniforms: scrambled-Sobol normal scores, correlated via Cholesky."""
    m = int(np.ceil(np.log2(max(S, 2))))
    z = norm.ppf(qmc.Sobol(dim, scramble=True, seed=seed).random_base2(m)[:S].clip(1e-6, 1 - 1e-6))
    if corr is not None:
        z = z @ np.linalg.cholesky(corr + 1e-9 * np.eye(dim)).T
    return norm.cdf(z)


def interp_quantiles(q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Piecewise-linear inverse CDF. q (..., Q) quantiles at QL; u broadcastable (...)."""
    u = np.clip(u, QL[0], QL[-1])
    j = np.clip(np.searchsorted(QL, u, side="right") - 1, 0, len(QL) - 2)
    w = (u - QL[j]) / (QL[j + 1] - QL[j])
    lo = np.take_along_axis(q, j[..., None], -1)[..., 0]
    hi = np.take_along_axis(q, (j + 1)[..., None], -1)[..., 0]
    return lo + w * (hi - lo)


def build_scenarios(qD: np.ndarray, qPV: np.ndarray, U: np.ndarray):
    """qD (H, Q), qPV (K, H, Q), U (S, 1+K) -> D_sc (S, H), PV_sc (S, H, K)."""
    S = U.shape[0]
    K, H, _ = qPV.shape
    uD = np.broadcast_to(U[:, :1], (S, H))
    D_sc = interp_quantiles(np.broadcast_to(qD, (S, H, qD.shape[-1])), uD)
    uP = np.broadcast_to(U[:, None, 1:], (S, H, K))
    qP = np.broadcast_to(np.moveaxis(qPV, 0, 1)[None], (S, H, K, qPV.shape[-1]))
    PV_sc = interp_quantiles(qP, uP)
    return np.maximum(D_sc, 0.0), np.maximum(PV_sc, 0.0)


def interp_quantiles_torch(q: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Differentiable in q. q (..., Q), u (...) same leading shape."""
    ql = torch.as_tensor(QL, dtype=q.dtype, device=q.device)
    u = u.clamp(float(QL[0]), float(QL[-1]))
    j = (torch.searchsorted(ql, u.contiguous(), right=True) - 1).clamp(0, len(QL) - 2)
    w = (u - ql[j]) / (ql[j + 1] - ql[j])
    lo = torch.gather(q, -1, j.unsqueeze(-1)).squeeze(-1)
    hi = torch.gather(q, -1, (j + 1).unsqueeze(-1)).squeeze(-1)
    return lo + w * (hi - lo)


def pit(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Probability integral transform of y under the piecewise-linear quantile CDF."""
    out = np.empty(y.shape)
    flat_q = q.reshape(-1, q.shape[-1])
    flat_y = y.reshape(-1)
    o = out.reshape(-1)
    for i in range(len(flat_y)):
        qi = np.maximum.accumulate(flat_q[i])
        if qi[-1] - qi[0] < 1e-9:
            o[i] = 0.5
        else:
            o[i] = np.interp(flat_y[i], qi, QL, left=QL[0] / 2, right=(1 + QL[-1]) / 2)
    return out


def estimate_copula(pit_D: np.ndarray, pit_PV: np.ndarray, daylight: np.ndarray) -> np.ndarray:
    """Correlation of normal scores. pit_D (N,), pit_PV (N, K); daylight mask (N,) for PV rows.
    Demand-PV correlation is set to 0 (traces are paired synthetically, independence is the honest prior)."""
    K = pit_PV.shape[1]
    zP = norm.ppf(np.clip(pit_PV[daylight], 1e-3, 1 - 1e-3))
    c = np.eye(1 + K)
    c[1:, 1:] = np.corrcoef(zP.T)
    # nearest PSD
    w, v = np.linalg.eigh(c)
    c = (v * np.clip(w, 1e-4, None)) @ v.T
    d = np.sqrt(np.diag(c))
    return c / d[:, None] / d[None, :]
