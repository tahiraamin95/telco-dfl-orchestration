"""Worked example for the paper (descriptive, post hoc): Base (M4) vs DFL-head (M6) on test day 4,
12:00-14:00 and 17:00, at margin 0 (the tuned margin of both methods).
Reads the closed-loop step logs and the saved forecasts; writes results_v2/paper/checks/worked_example.json.
CPU only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_workload  # noqa: E402

SPD, DAY, HOURS = 96, 4, (12, 13, 17)
steps = pd.read_parquet(ROOT / "results_v2/ft/f4/closed_loop_test_steps.parquet")
steps = steps[steps.method.isin(["M4", "M6"]) & (steps.margin == 0.0)].copy()
steps["hour"] = steps.step // 4
steps["late"] = steps.requests - steps.compliant
lane = steps.groupby(["method", "seed", "window", "hour"])[
    ["requests", "late", "c_slo", "energy_kwh", "starts", "cost"]].sum()
hourly = lane.groupby(["method", "hour"]).mean()
day = lane.groupby(["method", "seed", "window"]).sum().groupby("method").mean()

D = load_workload(Config()).D.to_numpy()
orig = np.load(ROOT / "results/forecasts/demand_origins.npy")
pos = {int(o): i for i, o in enumerate(orig)}
fc = {"M4": [np.load(ROOT / "results_v2/forecasts/ft/f4/demand_m4.npy")],
      "M6": [np.load(ROOT / f"results_v2/forecasts/ft/f4/demand_m6_s{s}.npy") for s in (0, 1)]}
Q50, Q90 = 10, 18                                      # indices of 0.5 and 0.9 in teleorch.forecast.QL

out = {"note": "descriptive, post hoc; margin 0; per-window means; forecasts are lead-1 (15 min ahead)"}
for h in HOURS:
    ts = [DAY * SPD + h * 4 + k for k in range(4)]
    act = float(np.mean(D[ts]))
    r = {"demand_actual": act}
    for m in ("M4", "M6"):
        hv = hourly.loc[(m, h)]
        q50 = float(np.mean([f[pos[t - 1], 0, Q50] for f in fc[m] for t in ts]))
        q90 = float(np.mean([f[pos[t - 1], 0, Q90] for f in fc[m] for t in ts]))
        r[m] = {k: float(hv[k]) for k in hv.index} | {
            "q50_err_pct": 100 * (q50 - act) / act, "q90_err_pct": 100 * (q90 - act) / act,
            "late_pct": 100 * float(hv["late"] / hv["requests"])}
    out[f"h{h}"] = r
out["day"] = {m: {k: float(day.loc[m, k]) for k in ("requests", "late", "c_slo", "energy_kwh", "starts", "cost")}
              for m in ("M4", "M6")}
dst = ROOT / "results_v2/paper/checks/worked_example.json"
dst.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
