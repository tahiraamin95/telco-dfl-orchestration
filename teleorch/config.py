"""Pre-registered experimental assumptions (single source of truth).

Every number that shapes results lives here so it can be dumped to
results/assumptions.yaml and quoted in the paper's assumptions table.
"""
from __future__ import annotations

import dataclasses as dc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"


@dc.dataclass(frozen=True)
class GPUType:
    name: str
    speed: float        # work capacity of one replica, in reference (4xH100) replica-seconds per second
    p_idle_kw: float    # IT power of one ready-but-idle replica (GPUs + host share), kW
    p_max_kw: float     # IT power at 100 % utilisation, kW


# One replica = one model instance on 4 GPUs (tensor parallel 4), 70B-class LLM.
# Power: H100 SXM 700 W TDP, ~90 W idle; A100 80GB 400 W TDP, ~60 W idle; host share 0.8/0.6 kW.
# Speed: A100 ~ half the prefill/decode throughput of H100 (Splitwise, ISCA'24; DynamoLLM, HPCA'25).
H100x4 = GPUType("4xH100", speed=1.0, p_idle_kw=4 * 0.09 + 0.8, p_max_kw=4 * 0.70 + 0.8)
A100x4 = GPUType("4xA100", speed=0.5, p_idle_kw=4 * 0.06 + 0.6, p_max_kw=4 * 0.40 + 0.6)


@dc.dataclass(frozen=True)
class Site:
    code: str
    lat: float
    lon: float
    gpu: GPUType
    cap_share: float    # share of fleet reference capacity hosted here
    pv_weight: float    # relative PV land/roof availability (kWp allocation weight)


SITES = (
    Site("MAD", 40.4168, -3.7038, H100x4, 0.35, 1.0),
    Site("BCN", 41.3874, 2.1686, H100x4, 0.28, 0.8),
    Site("VLC", 39.4699, -0.3763, A100x4, 0.14, 1.2),
    Site("SVQ", 37.3891, -5.9845, A100x4, 0.14, 1.5),
    Site("BIO", 43.2630, -2.9350, A100x4, 0.09, 0.8),
)


@dc.dataclass
class Config:
    # --- time ---
    step_min: int = 15                 # planning / simulation step
    horizon: int = 8                   # MPC look-ahead steps (2 h)
    lead: int = 1                      # plan-to-ready delay in steps (decide at t, ready at t+lead)
    warm_frac: float = 2 / 3           # fraction of the preceding step a starting replica draws idle power (10 min load)
    min_on_steps: int = 2              # minimum on-time once ready (30 min)
    max_ramp_frac: float = 0.5         # Plan Guard: max change per step as fraction of site max replicas (>=2)

    # --- workload ---
    # Prefill/decode throughput of the reference replica (tokens/s) -> work units
    ref_prefill_tps: float = 10_000.0
    ref_decode_tps: float = 2_000.0
    demand_scale: float = 1.0
    fleet_headroom: float = 1.4        # fleet reference capacity = headroom * peak training-period demand
    train_days: tuple = (0, 1, 2, 3)
    val_days: tuple = (4,)
    test_days: tuple = (5, 6)

    # --- latency / SLO ---
    ttft_slo_s: float = 1.5            # time-to-first-token SLO incl. network RTT
    slo_quantile: float = 0.99         # p99 target -> per-site tail-violation budget eps = 1 - q
    rtt_ms_per_km: float = 0.015       # fibre RTT incl. route factor
    rtt_base_ms: float = 2.0

    # --- energy / facility ---
    pue: float = 1.3
    pv_ratio: float = 2.0              # total PV kWp = pv_ratio * mean facility power (kW) at mean demand
    solar_years: tuple = (2022, 2023)  # 2022 -> training/validation pairing, 2023 -> test

    # --- planner objective weights (cost units) ---
    c_grid: float = 1.0                # per grid kWh (primary renewable objective)
    c_energy: float = 0.15             # per total facility kWh
    c_unserved: float = 0.08           # per reference replica-second of SLO-violating work (~50x its energy)
    c_start: float = 0.05              # per replica start (churn), on top of its warm-up energy
    cvar_alpha: float = 0.9
    cvar_weight: float = 0.0           # 0 = risk-neutral; >0 = mean + w * CVaR_alpha
    n_scenarios: int = 16

    seed: int = 0

    @property
    def dt_h(self) -> float:
        return self.step_min / 60.0

    @property
    def dt_s(self) -> float:
        return self.step_min * 60.0

    def to_dict(self):
        d = dc.asdict(self)
        d["sites"] = [dc.asdict(s) for s in SITES]
        return d
