"""Step 2/3 closed-loop driver, FAST TRACK. Windows: 13 solar weeks (s2_eval.windows_ft). Margins {0, 0.1, 0.2}.

  s2_run.py val M0,M1...: validation closed loop.
                               pilot: every margin (margin tuning, matched SLO level = tuned M4);
                               folds 4, 2: M4 only, at the pilot's tuned M4 margin (matched SLO level of the fold)
  s2_run.py test M0,M1...: test closed loop; M0-M3 at the pilot's tuned margin, M4-M7 at every margin (frontier)
Forecasts: M1/M2/M4 = the fold's out-of-sample base (results_v2/forecasts/ft/f<fold>), M3 = Chronos-2 zero-shot (v1),
M5-M7 = the fold's exported heads (seeds 0, 1). M7 = M6-family head + CVaR (0.5) + adaptive reserve.
Restart policy from results_v2/step2_noise_summary.json (R1; ).
Results: results_v2/ft/f<fold>/closed_loop_{val,test}.csv (one row per lane; resumable).
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_variant as MV  # noqa: E402
from s2_eval import FOLD, MARGINS_FT, MARGINS_TEST, MARGINS_TEST_M4M6, OUT, OUTF, PILOT, lane, log, make_env, run_batched, windows_ft  # noqa: E402

SEEDS = (0, 1)
FINE_M7 = (-0.05,)                 # (step3_m7_margin_refinement.json): M7 at -0.05 only, with --fine-m7
MARGINS_ABL = (-0.1, 0.0, 0.1)     # start-up-unaware ablation (step5_startup_ablation.json)
MARGINS_M5M = (-0.1, -0.05, 0.0, 0.1)   # matched accuracy head (step6_matched_acc_head.json)
MARGINS_PF = (-0.1, -0.05, 0.0)       # perfect forecasts through the shared planner: own CSVs (_pf)
MARGINS_DENSE = (-0.025, 0.05)          # post hoc interpolation check (review, 11 Dec): own CSVs (_dense)


def fixed(method):
    return {"M1": f"f{FOLD}/m1", "M2": f"f{FOLD}/m2", "M3": "chronos_zs", "M4": f"f{FOLD}/m4", "PF": f"f{FOLD}/pf"}[method]


def policy():
    f = OUT / "step2_noise_summary.json"
    return "R3" if f.exists() and json.loads(f.read_text())["rule_R3"] else "R1"


def specs(method):
    """(fc, cvar, reserve, seed) per training seed."""
    if method == "M0":
        return [(None, 0.0, False, 0)]
    if method in ("M1", "M2", "M3", "M4", "PF"):
        return [(fixed(method), 0.0, False, 0)]
    cv, res = (0.5, True) if method == "M7" else (0.0, False)
    return [(f"f{FOLD}/{method.lower()}_s{s}", cv, res, s) for s in SEEDS]


def tuned_margins():
    """Pilot validation: per (method, seed) the margin with minimum mean closed-loop cost J (ties -> smaller margin)."""
    v = MV.read_csv(PILOT / "closed_loop_val.csv")
    g = v.groupby(["method", "seed", "margin"]).cost.mean().reset_index()
    return {(m, int(s)): float(d.sort_values(["cost", "margin"]).iloc[0].margin) for (m, s), d in g.groupby(["method", "seed"])}


def reuse_m5(env, W, out_csv):
    """if this fold's M5 seed-0 test-day forecasts are bit-identical to M4 (accuracy head selected step 0), the
    M5 seed-0 lanes repeat M4 seed-0 exactly (same forecasts, margins, planner seed, windows, policy): copy those rows,
    labelled reused_from, instead of recomputing. M5 seed 1 (planner seed 1) is always computed."""
    import numpy as np
    from s2_eval import FT
    fc = FT / f"f{FOLD}"
    di = [env.dpos[t] for t in range(W[0]["t0"], W[0]["t1"])]
    pi = sorted({env.ppos[w["p0"] + k] for w in W for k in range(W[0]["t1"] - W[0]["t0"]) if w["p0"] + k in env.ppos})
    same = np.array_equal(np.load(fc / "demand_m4.npy")[di], np.load(fc / "demand_m5_s0.npy")[di]) and         np.array_equal(np.load(FT / "pv_m4.npy")[pi], np.load(fc / "pv_m5_s0.npy")[pi])
    if not same or not out_csv.exists():
        log(f"M5 reuse: not applied (forecasts identical: {same})")
        return
    d = pd.read_csv(out_csv)
    m4 = d[(d.method == "M4") & (d.seed == 0)].copy()
    if len(m4) != len(MARGINS_TEST_M4M6) * len(W):            # M4 must be complete on the test grid
        log(f"M5 reuse: not applied (M4 seed-0 rows {len(m4)} != {len(MARGINS_TEST_M4M6) * len(W)})")
        return
    k = lambda x: list(zip(x.margin.round(4), x.window))
    have = set(k(d[(d.method == "M5") & (d.seed == 0)]))
    m4 = m4[[x not in have for x in k(m4)]]                    # only the M5 seed-0 lanes still missing
    if not len(m4):
        log("M5 reuse: M5 seed-0 rows already present")
        return
    m4["method"], m4["fc"], m4["reused_from"] = "M5", f"f{FOLD}/m5_s0", "M4 seed 0 (bit-identical forecasts,)"
    pd.concat([d, m4], ignore_index=True).to_csv(out_csv, index=False)
    log(f"M5 reuse: {len(m4)} M5 seed-0 lanes copied from M4 seed 0 (bit-identical test-day forecasts)")


def main():
    kind, methods = sys.argv[1], sys.argv[2].split(",")
    if "--warm" in sys.argv[3:]:                                   # warm-up fraction override (planner + closed loop)
        os.environ["S2_WARM_FRAC"] = sys.argv[sys.argv.index("--warm") + 1]
    if "--pv" in sys.argv[3:]:                                     # PV-ratio override (system sizing; planner + closed loop)
        os.environ["S2_PV_RATIO"] = sys.argv[sys.argv.index("--pv") + 1]
    OUTF.mkdir(parents=True, exist_ok=True)
    env = make_env()
    W = windows_ft(env, kind, FOLD)
    pol = policy()
    tm = tuned_margins() if (kind == "test" or FOLD != 6) else {}
    lanes = []
    fine_m7 = "--fine-m7" in sys.argv[3:]
    assert not fine_m7 or (kind == "test" and methods == ["M7"]), "--fine-m7: test M7 only"
    warm = os.environ.get("S2_WARM_FRAC")                         # warm-up sensitivity (set by --warm before make_env)
    abl = all(m_.endswith("u") for m_ in methods)                 # M4u, M6u (start-up-unaware planner)
    assert abl or not any(m_.endswith("u") for m_ in methods), "do not mix ablation and regular methods"
    assert not warm or "--grid" in sys.argv[3:] or (kind == "test" and FOLD == 6 and set(methods) <= {"M4", "M6", "M4u", "M6u"}), "--warm: pilot test, M4/M6(u) only"
    pvr = os.environ.get("S2_PV_RATIO")                           # (step5_pv_ratio_sensitivity.json)
    if pvr:
        assert FOLD == 4 and not abl and not warm and set(methods) <= {"M4", "M5", "M6"}, "--pv: fold 4, M4-M6 only"
        for mth in methods:
            fc, cv, res, seed = specs(mth)[0]                      # seed 0 only
            ms = [tm[("M4", 0)]] if kind == "val" else MARGINS_TEST_M4M6
            assert kind == "test" or mth == "M4"
            for mg in ms:
                for w in W:
                    lanes.append(lane(f"{mth}p{pvr}", fc, mg, w, cvar=cv, reserve=res, seed=seed))
        methods = []
    dense = "--dense" in sys.argv[3:]                            # only MARGINS_DENSE, separate output files
    assert not dense or (kind == "test" and set(methods) <= {"M4", "M5", "M6", "M5m", "PF"}), "--dense: test M4-M6, M5m, PF"
    sites, nw = "--sites" in sys.argv[3:], "--nw" in sys.argv[3:]    # logged rerun / PV without weather
    if sites or nw:
        assert kind == "test" and not (sites and nw)
        if sites:
            os.environ["S2_LOG_SITES"] = "1"
            assert __import__("s2_eval").LOG_SITES, "set S2_LOG_SITES=1 before the import (done by the chain)"
        grid = {"M0": (0.1,), "M4": (-0.05, 0.0), "M5": (-0.05, 0.0, 0.1), "M6": (-0.05, 0.0), "M5m": (-0.05, 0.0)}
        for mth in methods:
            fc = None if mth == "M0" else (f"f{FOLD}/m4" if mth == "M4" else f"f{FOLD}/{mth.lower()}_s0")
            if nw:
                assert mth != "M0"
                fc += "nw"
            for mg in grid[mth]:
                for w in W:
                    lanes.append(lane(mth, fc, mg, w, seed=0))
        methods = []
    if "--grid" in sys.argv[3:]:                                   # targeted runs: --grid "M1:-0.05,0.05;M3:-0.05,0.05" (seed 0)
        assert kind == "test"
        for part in sys.argv[sys.argv.index("--grid") + 1].split(";"):
            mth, ms = part.split(":")
            mth, seeds = (mth.split("@")[0], [int(x) for x in mth.split("@")[1].split(",")]) if "@" in mth else (mth, [0])
            ua = mth.endswith("u") and mth != "M5m"                  # start-up-unaware variant (M4u, M6u)
            b = mth[:-1] if ua else mth
            cv, res = (0.5, True) if b == "M7" else (0.0, False)
            for sd in seeds:
                fc = None if b == "M0" else (fixed(b) if b in ("M1", "M2", "M3", "M4", "PF") else f"f{FOLD}/{b.lower()}_s{sd}")
                for mg in (float(x) for x in ms.split(",")):
                    for w in W:
                        lanes.append(lane(mth, fc, mg, w, cvar=cv, reserve=res, seed=sd, unaware=ua))
        methods = []
    pf = "PF" in methods
    assert not pf or kind == "test" and (dense or methods == ["PF"]), "PF: test only, alone or with --dense"
    m5m = methods == ["M5m"]          # combined --dense runs take M5m through the general loop below # M5m alone, own CSVs (_m5m)
    assert m5m or dense or "M5m" not in methods, "run M5m on its own (or in a combined --dense run)"
    if m5m:
        extra = [float(x) for x in sys.argv[sys.argv.index("--add") + 1].split(",")] if "--add" in sys.argv[3:] else []
        assert kind == "test" or (FOLD == 6 and not extra), "M5m validation: pilot only, margins {0, 0.1, 0.2}"
        for fc, cv, res, seed in specs("M5m"):
            ms = MARGINS_FT if kind == "val" else (tuple(extra) if extra else (MARGINS_DENSE if dense else MARGINS_M5M))   # --add: only the added margins
            for mg in ms:
                for w in W:
                    lanes.append(lane("M5m", fc, mg, w, cvar=cv, reserve=res, seed=seed))
        methods = []
    for mth in methods:
        if abl or warm:
            # (fold 6) / (folds 4, 2: same design); warm-up sensitivity: label suffix 'w'
            assert kind == "test" and mth in ("M4u", "M6u", "M4", "M6")
            for fc, cv, res, seed in specs(mth.rstrip("u")):
                for mg in MARGINS_ABL:
                    for w in W:
                        lanes.append(lane(mth + ("w" if warm else ""), fc, mg, w, cvar=cv, reserve=res, seed=seed, unaware=mth.endswith("u")))
            continue
        for fc, cv, res, seed in specs(mth):
            if kind == "val" and FOLD == 6:
                ms = MARGINS_FT
            elif kind == "val":
                assert mth == "M4", "non-pilot folds: validation runs M4 at the pilot margin only (matched level)"
                ms = [tm[("M4", 0)]]
            elif dense and mth in ("M4", "M5", "M6", "M5m"):
                ms = MARGINS_DENSE
            elif mth in ("M4", "M5", "M6"):
                ms = MARGINS_TEST_M4M6                             # extended test grid + -0.05
            elif mth == "PF":
                ms = MARGINS_PF
            elif mth == "M7":
                ms = FINE_M7 if fine_m7 else MARGINS_TEST          # extended test grid; -0.05 via --fine-m7
            else:
                ms = [tm[(mth, 0)]]
            for mg in ms:
                for w in W:
                    lanes.append(lane(mth, fc, mg, w, cvar=cv, reserve=res, seed=seed))
    lanes.sort(key=lambda l_: (l_["cvar"], l_["method"], l_["seed"], l_["margin"]))
    log(f"fold {FOLD} {kind}: {len(lanes)} lanes, policy {pol}")
    if kind == "test" and "M5" in methods and not dense:
        reuse_m5(env, W, OUTF / "closed_loop_test.csv")
    bf = OUT / "ft" / "state" / "batch.txt"                      # set by the memory probe (s2ft_batch_probe.py, )
    batch = int(bf.read_text().strip()) if bf.exists() else 48
    pj = OUT / "ft" / "batch_probe.json"                         # unattended run: single-job mode only
    if pj.exists():
        batch = int(json.loads(pj.read_text()).get("best_single", batch))
    if os.environ.get("S2_BATCH"):                               # smaller batches for larger scenario sets
        batch = int(os.environ["S2_BATCH"])
    log(f"batch size {batch}")
    sfx = ("_" + os.environ["S2_TAG"]) if os.environ.get("S2_TAG") else "_sites" if sites else "_nw" if nw else ("_m5m_dense" if m5m else "_dense") if dense else "_pf" if pf else ( "_m5m" if m5m else f"_pv{pvr}" if pvr else (f"_warm{warm}" if warm else ("_startup_ablation" if abl else "")))
    run_batched(env, lanes, OUTF / f"closed_loop_{kind}{sfx}.csv", policy=pol, batch=batch, tag=f"f{FOLD} {kind} {sys.argv[2]}{' -0.05' if fine_m7 else ''}")


if __name__ == "__main__":
    main()
