"""(post hoc, review 11 Dec): perfect-forecast inputs for the SHARED practical planner.
Writes results_v2/forecasts/ft/f<fold>/{demand,pv}_pf.npy with all 21 quantiles equal to the realised demand and
PV per kWp (lead h of origin o = step o + h; steps past the end of the trace repeat its last value).
The method PF then runs through s2_run.py like the other forecast-driven methods (planner, router, Plan Guard shared),
so PF vs Base separates the value of perfect forecasts from the oracle's MILP planner."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402

FC, FT = ROOT / "results" / "forecasts", ROOT / "results_v2" / "forecasts" / "ft"
cfg = Config()
D = load_workload(cfg).D.to_numpy()
pv = load_solar(cfg)["pv"].to_numpy()                       # (T, K) kW per kWp
do, po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
H, Q = cfg.horizon, 21
di = np.minimum(do[:, None] + np.arange(H)[None], len(D) - 1)        # (O, H)
pi = np.minimum(po[:, None] + np.arange(H)[None], len(pv) - 1)       # (P, H)
qD = np.repeat(D[di][..., None], Q, -1).astype(np.float32)           # (O, H, Q)
qP = np.repeat(np.transpose(pv[pi], (0, 2, 1))[..., None], Q, -1).astype(np.float32)   # (P, K, H, Q)
ref_d, ref_p = np.load(FT / "f4" / "demand_m4.npy", mmap_mode="r"), np.load(FT / "pv_m4.npy", mmap_mode="r")
assert qD.shape == ref_d.shape and qP.shape == ref_p.shape, (qD.shape, ref_d.shape, qP.shape, ref_p.shape)
for f in (6, 4, 2):
    np.save(FT / f"f{f}" / "demand_pf.npy", qD)
    np.save(FT / f"f{f}" / "pv_pf.npy", qP)
print("written", qD.shape, qP.shape)
