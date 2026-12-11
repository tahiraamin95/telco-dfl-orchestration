"""Step 2 planner-noise test: M4 at margin 0 on the 26 validation
windows, planner seeds 0, 1 and 0 again (policy R1). Writes results_v2/step2_noise.csv / _summary.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_eval import OUT, lane, log, make_env, run_batched, windows  # noqa: E402


def main(n_win=None):
    env = make_env()
    W = windows(env, "val")[:n_win]
    out = OUT / ("step2_noise.csv" if n_win is None else "step2_noise_smoke.csv")
    res = {}
    for rep_, seed in (("a", 0), ("b", 1), ("c", 0)):
        df = run_batched(env, [lane("M4", "m4", 0.0, w, seed=seed) for w in W], out.with_name(out.stem + f"_{rep_}.csv"),
                         tag=f"noise {rep_} seed {seed}")
        res[rep_] = df.sort_values("window").reset_index(drop=True)
    ep = lambda d: 1000 * d.energy_kwh.sum() / d.compliant.sum()
    a, b, c = (res[k] for k in "abc")
    pooled = {k: ep(res[k]) for k in "abc"}
    per = (b.kwh_per_1k_slo_req - a.kwh_per_1k_slo_req) / a.kwh_per_1k_slo_req
    summ = dict(n_windows=len(a), endpoint_pooled=pooled,
                rel_diff_seed1_vs_seed0=abs(pooled["b"] - pooled["a"]) / pooled["a"],
                rel_diff_repeat_seed0=abs(pooled["c"] - pooled["a"]) / pooled["a"],
                bitwise_repeat=bool(np.allclose(a.drop(columns=["plan_time_s"]).select_dtypes("number"),
                                                c.drop(columns=["plan_time_s"]).select_dtypes("number"), rtol=0, atol=0)),
                per_window_rel_diff_median=float(per.abs().median()), per_window_rel_diff_max=float(per.abs().max()),
                slo_seed0=float(a.compliant.sum() / a.requests.sum()), slo_seed1=float(b.compliant.sum() / b.requests.sum()),
                cost_rel_diff=float(abs(b.cost.sum() - a.cost.sum()) / a.cost.sum()),
                plan_time_s_per_lane_step=float(a.plan_time_s.mean() / 95))
    summ["rule_R3"] = bool(summ["rel_diff_seed1_vs_seed0"] > 0.003)
    (OUT / ("step2_noise_summary.json" if n_win is None else "step2_noise_smoke_summary.json")).write_text(json.dumps(summ, indent=1))
    log(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
