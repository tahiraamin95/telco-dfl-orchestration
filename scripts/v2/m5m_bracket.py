"""bracket rule (step6_matched_acc_head.json): per (day, seed), does the M5m frontier bracket the day's
matched level sigma*? Also reports the pilot-tuned M5m margins. Light CPU; reads finished CSVs only.
Usage: m5m_bracket.py [folds, default 6,4,2]"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT  # noqa: E402

FTR = OUT / "ft"
est = pd.read_csv(FTR / "analysis_perfold_f6_4_2" / "estimability.csv").set_index("fold")
folds = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [6, 4, 2]
for f in folds:
    p = FTR / f"f{f}" / "closed_loop_test_m5m.csv"
    if not p.exists():
        print(f"day {f}: no M5m test results")
        continue
    t = pd.read_csv(p)
    s_star = est.loc[f, "matched_level"]
    for sd, g in t.groupby("seed"):
        c = g.groupby("margin").apply(lambda x: x.compliant.sum() / x.requests.sum()).sort_index()
        ok = c.min() <= s_star <= c.max()
        need = None if ok else (max(c.index) + 0.1 if c.max() < s_star else min(c.index) - 0.1)
        print(f"day {f} seed {sd}: sigma* {s_star:.5f}; " + ", ".join(f"{m:+.2f}: {v:.5f}" for m, v in c.items())
              + f" -> {'bracketed' if ok else f'MISSED, add margin {need:+.1f}'} ({g.window.nunique()} windows)")
v = FTR / "f6" / "closed_loop_val_m5m.csv"
if v.exists():
    v = pd.read_csv(v)
    g = v.groupby(["seed", "margin"]).cost.mean().reset_index()
    for sd, d in g.groupby("seed"):
        print(f"pilot-tuned M5m margin, seed {sd}: {d.sort_values(['cost', 'margin']).iloc[0].margin:+.2f} "
              f"(mean validation cost by margin: {dict(zip(d.margin, d.cost.round(3)))})")
