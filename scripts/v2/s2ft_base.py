"""Fast track F1: out-of-sample base forecasters.

  pv: shared PV base (2022 28-day cycles: 21 base days / 7 holdout days; Chronos-2 PV fine-tuned on the base
                  segments, recalibration cross-fitted even/odd cycles) + PV persistence / LightGBM on base + head PV days
  demand <fold>: per fold, Chronos-2 demand fine-tuned on the 3 base days (recalibration cross-fitted, 3 fits) +
                  demand persistence / LightGBM on the fold's 5 training days
Outputs: results_v2/forecasts/ft/pv_{m1,m2,m4}.npy, results_v2/forecasts/ft/f{d}/demand_{m1,m2,m4}.npy, split files,
results_v2/step2ft_base_*.json. Forecast arrays use the v1 origin axes (results/forecasts/*_origins.npy).
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC, OUT  # noqa: E402
from teleorch import forecast as F  # noqa: E402
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch.forecast import QL, SPD  # noqa: E402
from teleorch.scenarios import pit  # noqa: E402

FT = OUT / "forecasts" / "ft"
CKC = OUT / "ckpt" / "chronos"
FOLDS = {6: dict(val=5, base=[0, 1, 2], heads=[3, 4]), 4: dict(val=3, base=[0, 1, 2], heads=[5, 6]),
         2: dict(val=1, base=[0, 3, 4], heads=[5, 6])}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def recal(q, pits):
    lv = np.clip(np.quantile(np.sort(pits), QL), QL[0], QL[-1])
    j = np.clip(np.searchsorted(QL, lv, side="right") - 1, 0, len(QL) - 2)
    w = (lv - QL[j]) / (QL[j + 1] - QL[j])
    return np.maximum.accumulate(q[..., j] * (1 - w) + q[..., j + 1] * w, -1), lv


def segments(days):
    """Contiguous runs of day indices -> list of (start_day, end_day_exclusive)."""
    days = sorted(days)
    out, s = [], days[0]
    for a, b in zip(days, days[1:] + [None]):
        if b != a + 1:
            out.append((s, a + 1))
            if b is not None:
                s = b
    return out


def pv_split(pvidx, po):
    """2022 PV day split (day index from the start of the PV record): base / heads / val day arrays."""
    d = po // SPD
    y = pvidx.year.to_numpy()[po]
    d22 = np.unique(d[y == 2022])
    day0 = int(np.searchsorted(pvidx, pd.Timestamp("2022-01-01", tz="UTC"))) // SPD
    rel = d22 - day0
    c, w = rel // 28, rel % 28
    return dict(base=d22[w < 21], heads=d22[(w >= 21) & (c % 2 == 0)], val=d22[(w >= 21) & (c % 2 == 1)], day0=day0)


def _fit(series, steps, out, **kw):
    pipe = F.load_chronos()
    return pipe.fit(series, prediction_length=Config().horizon, learning_rate=1e-5, num_steps=steps, output_dir=str(out),
                    remove_printer_callback=True, report_to="none", logging_steps=1000, **kw)


# ---------------------------------------------------------------------- PV
def run_pv():
    from chronos.chronos2.preprocess import from_list_of_dicts
    cfg = Config()
    H = cfg.horizon
    sol = load_solar(cfg)
    pvdf, ghi, cc = sol["pv"], sol["ghi"].to_numpy(), sol["cloud"].to_numpy()
    pv = pvdf.to_numpy()
    po = np.load(FC / "pv_origins.npy")
    sp = pv_split(pvdf.index, po)
    FT.mkdir(parents=True, exist_ok=True)
    np.save(FT / "pv_days_base.npy", sp["base"]), np.save(FT / "pv_days_heads.npy", sp["heads"]), np.save(FT / "pv_days_val.npy", sp["val"])
    day0 = sp["day0"]
    K = pv.shape[1]

    def items(cycles):
        out = []
        for c in cycles:
            s, e = (day0 + 28 * c) * SPD, (day0 + 28 * c + 21) * SPD
            for k in range(K):
                out.append({"target": pv[s:e, k].astype(np.float32),
                            "past_covariates": {"ghi": ghi[s:e, k].astype(np.float32) / 1000, "cc": cc[s:e, k].astype(np.float32) / 100}})
        return from_list_of_dicts(out, prediction_length=H, known_covariates_names=["ghi", "cc"])

    def fit(cycles, tag):
        return _fit(items(cycles), 600, CKC / f"pv_{tag}", batch_size=128, context_length=672)

    ev, od = [c for c in range(13) if c % 2 == 0], [c for c in range(13) if c % 2 == 1]
    pits = []
    for train_c, test_c, tag in ((ev, od, "even"), (od, ev, "odd")):
        p = fit(train_c, tag)
        dd = po // SPD
        rel = dd - day0
        sel = np.isin(rel // 28, test_c) & (rel % 28 < 21) & (rel >= 0) & (rel < 364)
        o = po[sel][::3]
        q = F.chronos_pv(p, pv, ghi, cc, o, H)
        y = np.stack([F._windows(pv[:, k], o, H) for k in range(K)], 1)
        day = q[..., -1] > 1e-6
        pits.append(pit(q, y)[day])
        log(f"pv cross-fit {tag}: {day.sum()} PIT values")
        del p
    pP = np.concatenate(pits)
    p = fit(list(range(13)), "final")
    q = F.chronos_pv(p, pv, ghi, cc, po, H, log=log)
    q2, lv = recal(q, pP)
    q2[q[..., -1] <= 1e-6] = 0
    np.save(FT / "pv_m4.npy", np.clip(q2, 0, None).astype(np.float32))
    # PV persistence / LightGBM on base + head PV days (validation PV days excluded)
    ptr = po[np.isin(po // SPD, np.concatenate([sp["base"], sp["heads"]]))]
    np.save(FT / "pv_m1.npy", np.stack([F.pv_persistence(pv[:, k], po, ptr, H) for k in range(K)], 1).astype(np.float32))
    doy = pvdf.index.day_of_year.to_numpy()
    np.save(FT / "pv_m2.npy", F.pv_lgbm(pv, ghi, cc, doy, po, ptr, H).astype(np.float32))
    (OUT / "step2ft_base_pv.json").write_text(json.dumps(dict(n_base_days=len(sp["base"]), n_head_days=len(sp["heads"]),
                                                              n_val_days=len(sp["val"]), pit_n=int(pP.size),
                                                              recal_levels=lv.tolist()), indent=1))
    log("pv done")


# ---------------------------------------------------------------------- demand
def run_demand(fold):
    cfg = Config()
    H = cfg.horizon
    wl = load_workload(cfg)
    D = wl.D.to_numpy()
    do = np.load(FC / "demand_origins.npy")
    f = FOLDS[fold]
    out = FT / f"f{fold}"
    out.mkdir(parents=True, exist_ok=True)

    def series(days):
        return [wl[c].to_numpy()[s * SPD:e * SPD].astype(np.float32) for s, e in segments(days) for c in ("D", "D_code", "D_conv")]

    def fit(days, tag):
        return _fit(series(days), 300, CKC / f"dem_f{fold}_{tag}", batch_size=64, context_length=512)

    def in_days(o, days):
        return np.isin(o // SPD, days) & np.isin((o + H - 1) // SPD, days)

    pits = []
    for hold in f["base"]:
        tr = [x for x in f["base"] if x != hold]
        p = fit(tr, f"x{hold}")
        o = do[in_days(do, [hold])]
        if len(o):
            q = F.chronos_demand(p, D, o, H)
            pits.append(pit(q, F._windows(D, o, H)).ravel())
        log(f"fold {fold}: cross-fit hold day {hold}: {len(o)} origins")
        del p
    pD = np.concatenate(pits)
    p = fit(f["base"], "final")
    q = F.chronos_demand(p, D, do, H)
    q2, lv = recal(q, pD)
    np.save(out / "demand_m4.npy", q2.astype(np.float32))
    train_days = sorted(f["base"] + f["heads"])
    dtr = do[in_days(do, train_days)]
    np.save(out / "demand_m1.npy", F.demand_persistence(D, do, dtr, H).astype(np.float32))
    np.save(out / "demand_m2.npy", F.demand_lgbm(D, do, dtr, H).astype(np.float32))
    (OUT / f"step2ft_base_f{fold}.json").write_text(json.dumps(dict(fold=fold, **f, pit_n=int(pD.size), recal_levels=lv.tolist(),
                                                                    n_train_origins_m1m2=int(len(dtr))), indent=1))
    log(f"fold {fold} demand done")


if __name__ == "__main__":
    if sys.argv[1] == "pv":
        run_pv()
    else:
        run_demand(int(sys.argv[2]))
