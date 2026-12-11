"""Planning instances (demand origin t x PV origin p) with realised outcomes, as tensors.

Origin convention as in v1: data up to t-1 known, the plan covers steps t.. t+H-1, the replicas
ready at t are already committed (n0), decisions are for t+1.. t+H-1.
"""
from __future__ import annotations

import numpy as np
import torch

from ..forecast import QL
from ..scenarios import interp_quantiles_torch, latent_uniforms
from ..simulator import initial_allocation


class Instances:
    def __init__(self, sys, D, R, Wpre, pv, t, p, device="cuda", dtype=torch.float32):
        """D, R, Wpre (T,) workload arrays; pv (Tp, K) kW per kWp; t, p (N,) origins."""
        H, K = sys.cfg.horizon, sys.K
        self.sys, self.t_idx, self.p_idx = sys, np.asarray(t), np.asarray(p)
        hs = np.arange(H)
        tt = self.t_idx[:, None] + hs
        pp = self.p_idx[:, None] + hs
        f = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dtype, device=device)
        Rs = np.maximum(R[tt], 1e-9)
        self.D = f(D[tt])                                   # (N, H) realised demand
        self.wq = f(D[tt] / Rs)                             # realised mean work per request
        self.wp = f(Wpre[tt] / Rs)                          # realised mean prefill work per request
        self.PV = f(pv[pp] * sys.pv_kwp)                    # (N, H, K) realised PV kW
        self.n0 = f(np.stack([initial_allocation(sys, D[i - 1]) for i in self.t_idx]))
        self.lb = torch.ones(len(t), H - 1, K, dtype=dtype, device=device)
        self.wq_plan = float(sys.w_req)
        self.wp_plan = float(sys.w_prefill)
        self.dev, self.dt = device, dtype

    def __len__(self):
        return len(self.t_idx)

    def subset(self, idx):
        new = object.__new__(Instances)
        new.__dict__.update(self.__dict__)
        for k in ("D", "wq", "wp", "PV", "n0", "lb"):
            setattr(new, k, getattr(self, k)[idx])
        new.t_idx, new.p_idx = self.t_idx[np.asarray(idx.cpu() if torch.is_tensor(idx) else idx)],\
            self.p_idx[np.asarray(idx.cpu() if torch.is_tensor(idx) else idx)]
        return new

    def plan_w(self, S):
        """Planning-time request size (training-period p90, as the planner knows it): (N, S, H)."""
        N, H = self.D.shape
        return (torch.full((N, S, H), self.wq_plan, dtype=self.dt, device=self.dev),
                torch.full((N, S, H), self.wp_plan, dtype=self.dt, device=self.dev))

    def oracle_inputs(self):
        """Single realised scenario with realised request sizes."""
        return self.D[:, None], self.PV[:, None], self.wq[:, None], self.wp[:, None]


def deployed_uniforms(corr, S, K, device, dtype, seed=0):
    return torch.as_tensor(latent_uniforms(S, corr, 1 + K, seed=seed), dtype=dtype, device=device)


def scenarios(qD, qP, U, kwp):
    """qD (N, H, Q) torch; qP (N, K, H, Q) torch kW/kWp; U (S, 1+K) -> D_s (N, S, H), PV_s (N, S, H, K) kW.
    Latent uniform shared over the horizon per series (as teleorch.scenarios.build_scenarios)."""
    N, H, Q = qD.shape
    K = qP.shape[1]
    S = U.shape[0]
    uD = U[:, 0].view(1, S, 1).expand(N, S, H)
    D_s = interp_quantiles_torch(qD[:, None].expand(N, S, H, Q), uD)
    uP = U[:, 1:].view(1, S, 1, K).expand(N, S, H, K)
    qPh = qP.permute(0, 2, 1, 3)[:, None].expand(N, S, H, K, Q)
    PV_s = interp_quantiles_torch(qPh, uP)
    return D_s.clamp(min=0.0), PV_s.clamp(min=0.0) * kwp


assert len(QL) == 21
