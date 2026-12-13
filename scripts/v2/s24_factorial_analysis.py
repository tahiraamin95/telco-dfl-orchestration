"""(post hoc, review comment 6): 2x2 of Acc-head training budget x checkpoint rule, against DFL-head.

Cells (Acc-head, seed 0): long + loss = M5 | short + regret = M5m | short + loss = M5x | long + regret = M5y.
A cell that s22_factorial.py found identical to an existing method (factorial.json 'equals') reuses that method's
closed-loop rows; otherwise its rows come from closed_loop_test_fact.csv. Every cell is compared with DFL-head seed 0
at the matched level sigma* of each day (frontier interpolation, window bootstrap; pooled = days resampled, then
windows). Also: the main effects (budget, rule) as differences of the cell energies, averaged over the other factor.
  python scripts/v2/s24_factorial_analysis.py -> results_v2/paper/checks/factorial.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at  # noqa: E402
from s2ft_analyze_perfold import FTR, frames, load, matched_level, tuned_margins  # noqa: E402
from s21_extra import B, boot, rel_ci  # noqa: E402

FOLDS = (6, 4, 2)
CELLS = {"M5": ("long", "loss"), "M5m": ("short", "regret"), "M5x": ("short", "loss"), "M5y": ("long", "regret")}
OUTP = FTR.parent / "paper" / "checks" / "factorial.json"


def main():
    rng = np.random.default_rng(0)
    tm = tuned_margins()
    W = {f: boot(rng) for f in FOLDS}
    M = np.vstack([np.ones(3), rng.multinomial(3, np.ones(3) / 3, size=B)]).astype(float)
    MET = {"energy": ("energy_kwh", "compliant"), "c_slo": ("c_slo", "requests"), "cost": ("cost", "requests")}
    E, info = {k: {} for k in MET}, {}
    for f in FOLDS:
        p = FTR / f"f{f}"
        fj = p / "factorial.json"
        if not fj.exists():
            print("missing", fj)
            return
        fac = json.loads(fj.read_text())
        parts = [pd.read_csv(p / "closed_loop_test.csv"), pd.read_csv(p / "closed_loop_test_m5m.csv")]
        if (p / "closed_loop_test_fact.csv").exists():
            parts.append(pd.read_csv(p / "closed_loop_test_fact.csv"))
        d = pd.concat(parts, ignore_index=True)
        wins = sorted(parts[0].window.unique())
        lv = matched_level(load(f), tm)
        src = {"M5": "M5", "M5m": "M5m", "M6": "M6"}
        for c in ("M5x", "M5y"):
            src[c] = fac[c]["equals"] or c
        info[f"day{f}"] = dict(level=100 * lv, source=src, steps={c: fac[c]["step"] for c in ("M5x", "M5y")})
        for m, s_ in src.items():
            fr = frames(d, wins, s_, 0)
            if fr is None or not fr:
                print(f"day {f}: no complete rows for {m} ({s_})")
                return
            for k, (num, den) in MET.items():
                E[k].setdefault(m, []).append(frontier_at(W[f], fr, lv, num, den, 1000))
    out = dict(info=info, cells={c: dict(budget=b, rule=r) for c, (b, r) in CELLS.items()},
               note="post hoc (review comment 6); seed 0 for every cell and for DFL-head")
    for k in MET:
        res, eff, pooled = metric(E[k], M, k)
        if k == "energy":
            out.update(compare=res, main_effects=eff, energy_pooled={m: float(v[0]) for m, v in pooled.items()})
        else:
            out[f"compare_{k}"], out[f"main_effects_{k}"] = res, eff
    OUTP.write_text(json.dumps(out, indent=1))
    print("written", OUTP)


def metric(e, M, k):
    e = {m: np.stack(v, 1) for m, v in e.items()}                                       # (B+1, 3)
    pooled = {m: (M * np.nan_to_num(v)).sum(1) / M.sum(1) for m, v in e.items()}
    for m, v in e.items():                                                               # NaN where a resampled day is not bracketed
        pooled[m][((~np.isfinite(v)) & (M > 0)).any(1)] = np.nan
    res = {}
    for c in CELLS:
        r = {f"day{f}": rel_ci(e["M6"][:, i], e[c][:, i]) for i, f in enumerate(FOLDS)}
        r["pooled"] = rel_ci(pooled["M6"], pooled[c])
        res[f"M6-{c}"] = r
        print(k, "M6 vs", c, CELLS[c], {k: (round(v["rel"], 3), v["ci"] and [round(x, 3) for x in v["ci"]]) for k, v in r.items()})
    # main effects on Acc-head energy (relative %, pooled): budget long vs short, rule regret vs loss
    eff = {}
    for name, (a1, a2), (b1, b2) in (("budget_long_vs_short", ("M5", "M5y"), ("M5x", "M5m")),
                                     ("rule_regret_vs_loss", ("M5m", "M5y"), ("M5x", "M5"))):
        ea = (pooled[a1] + pooled[a2]) / 2
        eb = (pooled[b1] + pooled[b2]) / 2
        eff[name] = rel_ci(ea, eb)
        print(k, name, round(eff[name]["rel"], 3), eff[name]["ci"])
    return res, eff, pooled


if __name__ == "__main__":
    main()
