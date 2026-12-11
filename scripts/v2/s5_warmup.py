"""warm-up sensitivity, pilot fold 6.
warm_frac 0.1 (1.5 min) vs default 2/3 (10 min). Labels: M4w / M6w (aware, short warm-up), M4uw / M6uw (unaware, short).
Paired by window, seeds averaged, window-block bootstrap (B = 10,000), matched level = pilot level.
  python scripts/v2/s5_warmup.py -> results_v2/ft/warmup/{equal_margin,matched}.csv, meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at, pooled  # noqa: E402
from s2ft_analyze import FTR, ci, pval  # noqa: E402
from s2_run import MARGINS_ABL  # noqa: E402
from s5_startup_ablation_all import MEAN, RATIO, lanes  # noqa: E402

AN = FTR / "warmup"
B = 10_000
PAIRS = [("M4w", "M4", "short - default warm-up (aware)"), ("M6w", "M6", "short - default warm-up (aware)"),
         ("M6w", "M4w", "DFL vs base at short warm-up"), ("M6", "M4", "DFL vs base at default warm-up"),
         ("M4uw", "M4w", "unaware - aware at short warm-up"), ("M6uw", "M6w", "unaware - aware at short warm-up"),
         ("M4u", "M4", "unaware - aware at default warm-up"), ("M6u", "M6", "unaware - aware at default warm-up")]


def main():
    AN.mkdir(parents=True, exist_ok=True)
    f6 = FTR / "f6"
    pw = f6 / "closed_loop_test_warm0.1.csv"
    if not pw.exists():
        print("no warm-up runs yet")
        return
    test = pd.read_csv(f6 / "closed_loop_test.csv")
    parts = [test[test.method.isin(["M4", "M6"])], pd.read_csv(pw)]
    if (f6 / "closed_loop_test_startup_ablation.csv").exists():
        parts.append(pd.read_csv(f6 / "closed_loop_test_startup_ablation.csv"))
    df = pd.concat(parts, ignore_index=True)
    wins = sorted(test.window.unique())
    level = float(json.loads((FTR / "analysis_f6_4_2" / "results.json").read_text())["matched_levels"]["6"])
    W = np.vstack([np.ones(len(wins)), np.random.default_rng(0).multinomial(len(wins), np.ones(len(wins)) / len(wins), size=B)]).astype(float)
    need = {m: (1 if m.startswith("M4") else 2) for m in ("M4", "M6", "M4u", "M6u", "M4w", "M6w", "M4uw", "M6uw")}
    have = [m for m in need if all(len(lanes(df, m, mg, wins)) == need[m] for mg in MARGINS_ABL)]
    est = {}
    for m in have:
        for mg in MARGINS_ABL:
            xs = lanes(df, m, mg, wins)
            for k, (num, den, sc) in RATIO.items():
                est[(m, mg, k)] = np.mean([pooled(W, x, num, den, sc) for x in xs], 0)
            for k in MEAN + (("warm_kwh",) if all("warm_kwh" in x and x.warm_kwh.notna().all() for x in xs) else ()):
                est[(m, mg, k)] = np.mean([pooled(W, x, k, None, 1) for x in xs], 0)
        per_mg = [lanes(df, m, mg, wins) for mg in MARGINS_ABL]
        fr = [[per_mg[j][i] for j in range(len(MARGINS_ABL))] for i in range(len(per_mg[0]))]
        for k, (num, den, sc) in {"endpoint": RATIO["endpoint"], "starts": ("starts", None, 1)}.items():
            est[(m, "matched", k)] = np.nanmean(np.stack([frontier_at(W, x, level, num, den, sc) for x in fr]), 0)
    rows, mrows = [], []
    for a, b, what in PAIRS:
        if a not in have or b not in have:
            continue
        for mg in MARGINS_ABL:
            for k in tuple(RATIO) + MEAN:
                d = est[(a, mg, k)] - est[(b, mg, k)]
                lo, hi, share = ci(d)
                base = est[(b, mg, k)][0]
                rows.append(dict(comparison=f"{a}-{b}", what=what, margin=mg, metric=k, value_a=float(est[(a, mg, k)][0]),
                                 value_b=float(base), diff=float(d[0]), rel=float(d[0] / base) if base else np.nan,
                                 ci_lo=lo, ci_hi=hi, p=pval(d), share_boot_valid=share))
        for k in ("endpoint", "starts"):
            d = est[(a, "matched", k)] - est[(b, "matched", k)]
            lo, hi, share = ci(d)
            base = est[(b, "matched", k)][0]
            mrows.append(dict(comparison=f"{a}-{b}", what=what, level=level, metric=k, value_a=float(est[(a, "matched", k)][0]),
                              value_b=float(base), diff=float(d[0]), rel=float(d[0] / base), rel_ci_lo=lo / base, rel_ci_hi=hi / base,
                              p=pval(d), share_boot_valid=share, estimable=bool(np.isfinite(d[0]))))
    pd.DataFrame(rows).to_csv(AN / "equal_margin.csv", index=False)
    pd.DataFrame(mrows).to_csv(AN / "matched.csv", index=False)
    wk = {m: float(est[(m, 0.0, "warm_kwh")][0]) for m in have if (m, 0.0, "warm_kwh") in est}
    (AN / "meta.json").write_text(json.dumps(dict(criteria="", decision="",
                                                  methods_complete=have, matched_level=level, warm_kwh_margin0=wk, B=B), indent=1))
    pd.set_option("display.width", 250)
    print("complete:", have)
    print(pd.DataFrame(mrows)[["comparison", "what", "metric", "rel", "rel_ci_lo", "rel_ci_hi", "p"]].round(4).to_string())


if __name__ == "__main__":
    main()
