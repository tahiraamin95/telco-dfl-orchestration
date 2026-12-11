"""v2 decision-focused regret on the shared cost model.

regret(theta) = J(x*(theta); realised) - J(x_oracle; realised)
  x*(theta): multi-step plan of the v2 smooth planner from scenarios of the (adjusted) forecasts,
              planning-time request sizes (training-period p90), Plan-Guard floor and ramp limits
  x_oracle: same planner with the realised demand, PV and request sizes
  J: surrogate of the evaluation cost over steps t.. t+H-1 (energy + grid + SLO + starts),
              smoothing tau and SLO-term scale calibrated on validation (scripts/v2/s1_calibrate.py)
Gradients of x*(theta) by the implicit function theorem (planner.SmoothPlanner.implicit).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .cost import Model, rollout
from .planner import SmoothPlanner

CALIB = Path(__file__).resolve().parents[2] / "results_v2" / "step1_calibration_choice.json"


def load_calibration():
    return json.loads(CALIB.read_text())


class Regret:
    def __init__(self, m: Model, tau: float, slo_scale: float = 1.0, iters=250, warm_iters=80):
        self.m, self.tau, self.slo_scale = m, tau, slo_scale
        self.pl = SmoothPlanner(m, tau=tau, iters=iters, warm_iters=warm_iters)

    def J(self, x, inst):
        n = torch.cat([inst.n0.unsqueeze(1), x], 1)
        o = rollout(self.m, n, inst.D, inst.wq, inst.wp, inst.PV, tau=self.tau, parallel=True)
        return o["energy"] + o["grid"] + self.slo_scale * o["slo"] + o["start"]

    @torch.no_grad()
    def oracle(self, inst, iters=None):
        Do, PVo, wqo, wpo = inst.oracle_inputs()
        x = self.pl.solve(inst.n0, inst.lb, Do, PVo, wqo, wpo, iters=iters)
        return x, self.J(x, inst)

    def plan(self, D_s, PV_s, inst, x_warm=None, iters=None, grad=True, cvar_w=0.0):
        S = D_s.shape[1]
        wq, wp = inst.plan_w(S)
        x_star = self.pl.solve(inst.n0, inst.lb, D_s.detach(), PV_s.detach(), wq, wp, cvar_w, x0=x_warm, iters=iters)
        if not grad:
            return x_star, x_star
        return self.pl.implicit(x_star, inst.n0, inst.lb, D_s, PV_s, wq, wp, cvar_w), x_star

    def __call__(self, D_s, PV_s, inst, c_oracle, x_warm=None, iters=None, grad=True):
        x, x_star = self.plan(D_s, PV_s, inst, x_warm, iters, grad)
        return self.J(x, inst) - c_oracle, x_star.detach()
