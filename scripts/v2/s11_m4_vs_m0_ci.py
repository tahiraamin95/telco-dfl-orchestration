"""Bootstrap interval for M4 vs M0 at their validation-tuned margins (descriptive; existing runs only).

Endpoint: kWh per 1,000 SLO-compliant requests = sum(energy) / sum(compliant) * 1000 over windows.
Per day: window-block bootstrap (windows paired by PV date). Pooled: resample days, then windows; mean of day ratios.
Writes results_v2/paper/m4_vs_m0_ci.json.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "results_v2" / "ft"
B = 10_000
rng = np.random.default_rng(0)
data = {}
for f in (6, 4, 2):
    c = pd.read_csv(FT / f"f{f}" / "closed_loop_test.csv")
    a = c[(c.method == "M4") & (c.margin == 0.0) & (c.seed == 0)].set_index("pv_date").sort_index()
    b = c[(c.method == "M0") & (c.margin == 0.1)].set_index("pv_date").sort_index()
    assert list(a.index) == list(b.index) and len(a) == 13, (f, len(a), len(b))
    data[f] = (a[["energy_kwh", "compliant", "grid_kwh"]].to_numpy(float), b[["energy_kwh", "compliant", "grid_kwh"]].to_numpy(float))


def rel(a, b, col):
    ea = a[:, col].sum() / a[:, 1].sum()
    eb = b[:, col].sum() / b[:, 1].sum()
    return 100 * (ea / eb - 1)


out = {}
for col, name in [(0, "energy"), (2, "grid")]:
    per = {}
    for f, (a, b) in data.items():
        idx = rng.integers(0, 13, size=(B, 13))
        bs = np.array([rel(a[i], b[i], col) for i in idx])
        per[f] = dict(point=rel(a, b, col), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    days = list(data)
    pooled_bs = []
    for _ in range(B):
        ds = rng.choice(days, size=3)
        vals = []
        for f in ds:
            a, b = data[f]
            i = rng.integers(0, 13, size=13)
            vals.append(rel(a[i], b[i], col))
        pooled_bs.append(np.mean(vals))
    point = float(np.mean([per[f]["point"] for f in days]))
    out[name] = dict(per_day=per, pooled=dict(point=point, lo=float(np.percentile(pooled_bs, 2.5)),
                                               hi=float(np.percentile(pooled_bs, 97.5))))
json.dump(out, open(ROOT / "results_v2" / "paper" / "m4_vs_m0_ci.json", "w"), indent=1)
print(json.dumps(out, indent=1))
