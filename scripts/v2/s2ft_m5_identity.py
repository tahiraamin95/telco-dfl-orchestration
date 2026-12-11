"""M5 = M4 identity check. The exported M5 heads of the pilot fold are the unchanged head (every trial selects
step 0), so M5 forecasts are bit-identical to M4 on the test day. Closed-loop lanes of M5 seed 0 therefore repeat M4
(seed 0) exactly: same forecasts, margin, planner seed, windows and restart policy. This script verifies that, row by row,
on results_v2/ft/f<fold>/closed_loop_test.csv and writes results_v2/ft/f<fold>/m5_identity.json.
M5 seed 1 uses planner seed 1 (not run for M4): it is a genuine second-seed replicate and is not compared here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_eval import FOLD, FT, OUTF, Env, windows_ft  # noqa: E402

FC = FT / f"f{FOLD}"


def forecasts_identical(env):
    W = windows_ft(env, "test", FOLD)
    di = [env.dpos[t] for t in range(W[0]["t0"], W[0]["t1"])]
    pi = sorted({env.ppos[w["p0"] + k] for w in W for k in range(W[0]["t1"] - W[0]["t0"]) if w["p0"] + k in env.ppos})
    out = {}
    for s in (0, 1):
        pv5 = FC / f"pv_m5_s{s}.npy"
        out[f"s{s}"] = dict(
            demand=bool(np.array_equal(np.load(FC / "demand_m4.npy")[di], np.load(FC / f"demand_m5_s{s}.npy")[di])),
            pv=bool(np.array_equal(np.load(FT / "pv_m4.npy")[pi], np.load(pv5)[pi])), n_demand_origins=len(di), n_pv_origins=len(pi))
    return out


def main():
    env = Env()
    fc = forecasts_identical(env)
    d = pd.read_csv(OUTF / "closed_loop_test.csv")
    k = ["margin", "window"]
    m4 = d[(d.method == "M4") & (d.seed == 0)].set_index(k).sort_index()
    m5 = d[(d.method == "M5") & (d.seed == 0)].set_index(k).sort_index()
    cols = [c for c in m4.columns if c not in ("method", "fc", "seed", "policy", "plan_time_s", "pv_date", "cvar", "reserve")
            and pd.api.types.is_numeric_dtype(m4[c])]
    same_index = m4.index.equals(m5.index)
    diff = (m4.loc[m5.index, cols] - m5[cols]).abs().max() if same_index else None
    res = dict(fold=FOLD, forecasts_bit_identical=fc, lanes_m4_s0=len(m4), lanes_m5_s0=len(m5), same_lanes=bool(same_index),
               max_abs_diff_per_metric={c: float(v) for c, v in diff.items()} if diff is not None else None,
               closed_loop_identical=bool(same_index and float(diff.max()) == 0.0),
               note="M5 seed 0 repeats M4 seed 0 exactly (unchanged head). M5 seed 1 = planner seed 1 replicate. "
                    "Report M5 as 'M5 (= M4: accuracy head selected step 0)'.")
    (OUTF / "m5_identity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k_: res[k_] for k_ in ("forecasts_bit_identical", "lanes_m4_s0", "lanes_m5_s0", "closed_loop_identical")}))


if __name__ == "__main__":
    main()
