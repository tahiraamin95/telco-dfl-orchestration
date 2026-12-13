"""(post hoc, review comment 9): within-slot activation (S2_ACT_DELAY=0.1, S2_WARM_FRAC=0.1).

A replica started for step t+1 loads for 1.5 min from the start of step t and serves from 0.1 of step t onward (the
planners are unchanged). closed_loop_test_act01.csv holds M4, M6, M4u, M6u (seed 0) at margins -0.1.. 0.1 per day.
Reports at the matched level sigma* of each day, per day and pooled (window bootstrap, days resampled):
  the start-up-aware vs -unaware gap (energy, starts) under within-slot activation, next to the same gap with the
  boundary model (seed 0, dense ablation grid), and DFL-head vs Base under within-slot activation.
  python scripts/v2/s25_activation.py -> results_v2/paper/checks/activation.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at  # noqa: E402
from s2ft_analyze import FTR, ci, combine, pval  # noqa: E402
from s23_ablation_dense import lanes  # noqa: E402

B = 10_000
MG = (-0.1, -0.05, 0.0, 0.05, 0.1)
MG_BOUND = (-0.1, -0.05, -0.025, 0.0, 0.05, 0.1)
OUTP = FTR.parent / "paper" / "checks" / "activation.json"


def seed0(df, m, mgs, wins):
    fr = []
    for mg in mgs:
        x = [y for y in lanes(df[df.seed == 0], m, mg, wins)]
        if not x:
            return None
        fr.append(x[0])
    return fr


def main():
    levels = json.loads((FTR / "analysis_f6_4_2" / "results.json").read_text())["matched_levels"]
    rng = np.random.default_rng(9)
    per, used, grid = {}, [], {}
    for f in (6, 4, 2):
        p = FTR / f"f{f}"
        if not (p / "closed_loop_test_act01.csv").exists():
            continue
        act = pd.read_csv(p / "closed_loop_test_act01.csv")
        bnd = [p / n for n in ("closed_loop_test.csv", "closed_loop_test_dense.csv",
                               "closed_loop_test_startup_ablation.csv", "closed_loop_test_abl_dense.csv")]
        bound = pd.concat([pd.read_csv(x) for x in bnd if x.exists()], ignore_index=True)
        wins = sorted(act.window.unique())
        lv = float(levels[str(f)])
        W = np.vstack([np.ones(len(wins)), rng.multinomial(len(wins), np.ones(len(wins)) / len(wins), size=B)]).astype(float)
        est = {}
        for tag, df, mgs in (("act", act, MG), ("bound", bound, MG_BOUND)):
            for m in ("M4", "M6", "M4u", "M6u"):
                fr = seed0(df, m, mgs, wins)
                if fr is None:
                    continue
                est[(tag, m, "energy")] = frontier_at(W, fr, lv, "energy_kwh", "compliant", 1000)
                est[(tag, m, "starts")] = frontier_at(W, fr, lv, "starts", None, 1)
                est[(tag, m, "grid")] = frontier_at(W, fr, lv, "grid_kwh", "compliant", 1000)
                est[(tag, m, "cost")] = frontier_at(W, fr, lv, "cost", None, 1)
                grid[f"day{f}_{tag}_{m}"] = {f"{mg:+.3f}": float(100 * x.compliant.sum() / x.requests.sum()) for mg, x in zip(mgs, fr)}
        if not any(k[0] == "act" for k in est):
            continue
        per[f] = est
        used.append(f)
    if not used:
        print("no act01 results yet")
        return
    scopes = {f"day{f}": [f] for f in used}
    if len(used) > 1:
        scopes["pooled"] = used
    res = {}
    for sc, fl in scopes.items():
        F = len(fl)
        M = np.vstack([np.ones(F), rng.multinomial(F, np.ones(F) / F, size=B)]).astype(float) if F > 1 else np.ones((B + 1, 1))
        est = combine(per, fl, M)
        r = {}
        for tag in ("act", "bound"):
            for a, b in (("M4u", "M4"), ("M6u", "M6"), ("M6", "M4")):
                for k in ("energy", "starts", "grid", "cost"):
                    if (tag, a, k) in est and (tag, b, k) in est:
                        rel = 100 * (est[(tag, a, k)] / est[(tag, b, k)] - 1)
                        lo, hi, share = ci(rel)
                        r[f"{tag}_{a}-{b}_{k}"] = dict(rel=float(rel[0]), ci=[lo, hi], p=pval(rel), bracketed=share)
        for m in ("M4", "M6", "M4u", "M6u"):                    # energy change of within-slot vs boundary, same method
            if ("act", m, "energy") in est and ("bound", m, "energy") in est:
                rel = 100 * (est[("act", m, "energy")] / est[("bound", m, "energy")] - 1)
                lo, hi, share = ci(rel)
                r[f"act_vs_bound_{m}_energy"] = dict(rel=float(rel[0]), ci=[lo, hi], bracketed=share)
        res[sc] = r
        print(sc, {k: (round(v["rel"], 3), [round(x, 3) for x in v["ci"]] if np.isfinite(v["ci"][0]) else None)
                   for k, v in r.items()})
    OUTP.write_text(json.dumps(dict(days=used, compare=res, slo_by_margin=grid,
                                    note="post hoc (review comment 9); seed 0; act = within-slot activation"), indent=1))
    print("written", OUTP)


if __name__ == "__main__":
    main()
