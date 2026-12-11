"""Post hoc check (reviewer item 2): fleet and PV sizing with and without test day 2 in the sizing days.
Writes results_v2/paper/checks/sizing_check.json. CPU only, seconds."""
import dataclasses as dc, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from teleorch.config import Config
from teleorch.data import load_workload
from teleorch.system import system_from_workload
cfg = Config(); wl = load_workload(cfg); out = {}
for name, td in [("with_day2", (0, 1, 2, 3)), ("without_day2", (0, 1, 3))]:
    s = system_from_workload(dc.replace(cfg, train_days=td), wl)
    out[name] = dict(days=list(td), nmax=s.nmax.tolist(), w_req=s.w_req, w_pre=s.w_prefill,
                     pv_kwp=s.pv_kwp.tolist(), pv_kwp_total=float(s.pv_kwp.sum()), peak_demand=float(wl[wl.day.isin(td)].D.max()))
a, b = out["with_day2"], out["without_day2"]
out["change_pct"] = dict(w_req=100 * (b["w_req"] / a["w_req"] - 1), w_pre=100 * (b["w_pre"] / a["w_pre"] - 1),
                         pv_kwp_total=100 * (b["pv_kwp_total"] / a["pv_kwp_total"] - 1), nmax_equal=a["nmax"] == b["nmax"])
out["peak_day"] = int(wl[wl.day.isin((0, 1, 2, 3))].groupby("day").D.max().idxmax())
p = ROOT / "results_v2/paper/checks/sizing_check.json"; p.write_text(json.dumps(out, indent=1)); print(json.dumps(out["change_pct"]), out["peak_day"])
