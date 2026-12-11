"""start-up-unaware ablation per fold and pooled over folds 6, 4, 2
(fold 6 =). Same estimators as
s5_startup_ablation.py; pooled = hierarchical bootstrap (folds, then windows; mean of per-fold estimates, s2ft_analyze.combine).
Folds whose ablation lanes are incomplete are skipped and listed.
  python scripts/v2/s5_startup_ablation_all.py -> results_v2/ft/ablation_startup_all/{equal_margin,matched}.csv, meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_analyze import frontier_at, pooled  # noqa: E402
from s2ft_analyze import FTR, ci, combine, pval  # noqa: E402
from s2_run import MARGINS_ABL  # noqa: E402

AN = FTR / "ablation_startup_all"
B = 10_000
PAIRS = (("M4u", "M4"), ("M6u", "M6"))
RATIO = {"endpoint": ("energy_kwh", "compliant", 1000), "grid_kwh_per_1k": ("grid_kwh", "compliant", 1000),
         "slo": ("compliant", "requests", 1)}
MEAN = ("starts", "c_start", "cost", "c_energy", "c_grid", "c_slo")


def lanes(df, method, margin, wins):
    out = []
    for s in sorted(df[df.method == method].seed.unique()):
        x = df[(df.method == method) & (df.seed == s) & (df.margin.round(4) == round(margin, 4))].set_index("window").reindex(wins)
        if not x.requests.isna().any():
            out.append(x.reset_index())
    return out


def main():
    AN.mkdir(parents=True, exist_ok=True)
    levels = json.loads((FTR / "analysis_f6_4_2" / "results.json").read_text())["matched_levels"]
    rng = np.random.default_rng(0)
    per_fold, used, skipped = {}, [], []
    for f in (6, 4, 2):
        pa = FTR / f"f{f}" / "closed_loop_test_startup_ablation.csv"
        if not pa.exists():
            skipped.append(f)
            continue
        abl = pd.read_csv(pa)
        test = pd.read_csv(FTR / f"f{f}" / "closed_loop_test.csv")
        df = pd.concat([test[test.method.isin(["M4", "M6"])], abl], ignore_index=True)
        wins = sorted(test.window.unique())
        ok = all(len(lanes(df, m, mg, wins)) == (1 if m.startswith("M4") else 2) for m in ("M4", "M6", "M4u", "M6u") for mg in MARGINS_ABL)
        if not ok:
            skipped.append(f)
            continue
        W = np.vstack([np.ones(len(wins)), rng.multinomial(len(wins), np.ones(len(wins)) / len(wins), size=B)]).astype(float)
        est = {}
        for m in ("M4", "M6", "M4u", "M6u"):
            for mg in MARGINS_ABL:
                xs = lanes(df, m, mg, wins)
                for k, (num, den, sc) in RATIO.items():
                    est[(m, mg, k)] = np.mean([pooled(W, x, num, den, sc) for x in xs], 0)
                for k in MEAN:
                    est[(m, mg, k)] = np.mean([pooled(W, x, k, None, 1) for x in xs], 0)
            per_mg = [lanes(df, m, mg, wins) for mg in MARGINS_ABL]
            fr = [[per_mg[j][i] for j in range(len(MARGINS_ABL))] for i in range(len(per_mg[0]))]
            for k, (num, den, sc) in {"endpoint": RATIO["endpoint"], "starts": ("starts", None, 1)}.items():
                est[(m, "matched", k)] = np.nanmean(np.stack([frontier_at(W, x, float(levels[str(f)]), num, den, sc) for x in fr]), 0)
        per_fold[f] = est
        used.append(f)
    scopes = {f"fold_{f}": [f] for f in used}
    if len(used) > 1:
        scopes["pooled_" + "_".join(map(str, used))] = used
    rows, mrows = [], []
    for sc, fl in scopes.items():
        F = len(fl)
        M = np.vstack([np.ones(F), rng.multinomial(F, np.ones(F) / F, size=B)]).astype(float) if F > 1 else np.ones((B + 1, 1))
        est = combine(per_fold, fl, M)
        for a, b in PAIRS:
            for mg in MARGINS_ABL:
                for k in tuple(RATIO) + MEAN:
                    d = est[(a, mg, k)] - est[(b, mg, k)]
                    lo, hi, share = ci(d)
                    rows.append(dict(scope=sc, comparison=f"{a}-{b}", margin=mg, metric=k, unaware=float(est[(a, mg, k)][0]),
                                     aware=float(est[(b, mg, k)][0]), diff=float(d[0]),
                                     rel=float(d[0] / est[(b, mg, k)][0]) if est[(b, mg, k)][0] else np.nan,
                                     ci_lo=lo, ci_hi=hi, p=pval(d), share_boot_valid=share))
            for k in ("endpoint", "starts"):
                d = est[(a, "matched", k)] - est[(b, "matched", k)]
                lo, hi, share = ci(d)
                mrows.append(dict(scope=sc, comparison=f"{a}-{b}", metric=k, unaware=float(est[(a, "matched", k)][0]),
                                  aware=float(est[(b, "matched", k)][0]), diff=float(d[0]),
                                  rel=float(d[0] / est[(b, "matched", k)][0]), rel_ci_lo=lo / est[(b, "matched", k)][0],
                                  rel_ci_hi=hi / est[(b, "matched", k)][0], ci_lo=lo, ci_hi=hi, p=pval(d), share_boot_valid=share,
                                  estimable=bool(np.isfinite(d[0]))))
    pd.DataFrame(rows).to_csv(AN / "equal_margin.csv", index=False)
    pd.DataFrame(mrows).to_csv(AN / "matched.csv", index=False)
    (AN / "meta.json").write_text(json.dumps(dict(criteria=["",
                                                            ""],
                                                  decision="", folds_used=used, folds_skipped=skipped, B=B,
                                                  label="exploratory; pooled includes the pilot (seen)"), indent=1))
    pd.set_option("display.width", 250)
    print("used", used, "skipped", skipped)
    print(pd.DataFrame(mrows)[["scope", "comparison", "metric", "rel", "rel_ci_lo", "rel_ci_hi", "p"]].round(4).to_string())


if __name__ == "__main__":
    main()
