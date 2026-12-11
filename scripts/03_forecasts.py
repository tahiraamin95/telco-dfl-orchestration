"""Stage 3a: precompute rolling-origin probabilistic forecasts for all base forecasters.

Demand: origins over the 7-day workload; train = days 0-3, val = day 4, test = days 5-6.
PV: 2022 (every other day, training/validation) and all of 2023 (test); night origins
        whose whole horizon is dark are skipped (forecast = 0 exactly, truth = 0).
Outputs results/forecasts/{demand,pv}_<method>.npy (+ origins) and accuracy tables.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from teleorch.config import RESULTS, Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch import forecast as F  # noqa: E402

OUT = RESULTS / "forecasts"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def demand_origins(cfg, H):
    spd = F.SPD
    allo = np.arange(spd + 4, 7 * spd)
    tr = allo[(allo + H) <= (max(cfg.train_days) + 1) * spd]
    return allo, tr


def pv_origins(pvdf, H):
    idx = pvdf.index
    pv = pvdf.to_numpy()
    n = len(idx)
    day = (np.arange(n) // F.SPD)
    year = idx.year.to_numpy()
    cand = np.arange(15 * F.SPD, n - H)
    # potential daylight: any site has PV > 0 at the target times on any of +-3 days
    dark = np.ones(len(cand), bool)
    for dd in range(-3, 4):
        for h in range(H):
            j = np.clip(cand + h + dd * F.SPD, 0, n - 1)
            dark &= pv[j].max(1) <= 0
    cand = cand[~dark]
    y22 = (year[cand] == 2022) & (day[cand] % 2 == 0)
    y23 = year[cand] == 2023
    return cand[y22 | y23], cand[y22], cand[y23]


def main():
    cfg = Config()
    H = cfg.horizon
    wl = load_workload(cfg)
    D = wl.D.to_numpy()
    solar = load_solar(cfg)
    pvdf, ghi, cc = solar["pv"], solar["ghi"].to_numpy(), solar["cloud"].to_numpy()
    pv = pvdf.to_numpy()
    doy = pvdf.index.day_of_year.to_numpy()

    do, dtr = demand_origins(cfg, H)
    po, ptr, p23 = pv_origins(pvdf, H)
    np.save(OUT / "demand_origins.npy", do)
    np.save(OUT / "pv_origins.npy", po)
    log(f"demand origins {len(do)} (train {len(dtr)}), pv origins {len(po)} (2022 train {len(ptr)}, 2023 {len(p23)})")

    # ---------------- demand (each method cached on disk; re-runs resume)
    tr_end = (max(cfg.train_days) + 1) * F.SPD
    _pipe = {}

    def pipe():
        if "p" not in _pipe:
            _pipe["p"] = F.load_chronos()
        return _pipe["p"]

    def cached(name, fn):
        f = OUT / f"{name}.npy"
        if f.exists():
            return np.load(f)
        q = fn().astype(np.float32)
        np.save(f, q)
        log(name, "done", q.shape)
        return q

    def demand_ft():
        # accuracy fine-tune on training days only (three series: total + both services)
        ft_inputs = [wl[c].to_numpy()[:tr_end].astype(np.float32) for c in ("D", "D_code", "D_conv")]
        p = pipe().fit(ft_inputs, prediction_length=H, learning_rate=1e-5, num_steps=300, batch_size=64,
                       context_length=512, output_dir=str(RESULTS / "chronos_ft_demand"),
                       remove_printer_callback=True, report_to="none", logging_steps=100)
        return F.chronos_demand(p, D, do, H)

    dem = {
        "persist": cached("demand_persist", lambda: F.demand_persistence(D, do, dtr, H)),
        "lgbm": cached("demand_lgbm", lambda: F.demand_lgbm(D, do, dtr, H)),
        "chronos_zs": cached("demand_chronos_zs", lambda: F.chronos_demand(pipe(), D, do, H)),
        "chronos_ft": cached("demand_chronos_ft", demand_ft),
    }

    # ---------------- PV
    def pv_ft():
        from chronos.chronos2.preprocess import from_list_of_dicts
        end22 = int(np.searchsorted(pvdf.index, pd.Timestamp("2023-01-01", tz="UTC")))
        items = [{"target": pv[:end22, k].astype(np.float32),
                  "past_covariates": {"ghi": ghi[:end22, k].astype(np.float32) / 1000,
                                      "cc": cc[:end22, k].astype(np.float32) / 100}}
                 for k in range(pv.shape[1])]
        items = from_list_of_dicts(items, prediction_length=H, known_covariates_names=["ghi", "cc"])
        p = pipe().fit(items, prediction_length=H, learning_rate=1e-5, num_steps=600, batch_size=128,
                       context_length=672, output_dir=str(RESULTS / "chronos_ft_pv"),
                       remove_printer_callback=True, report_to="none", logging_steps=100)
        return F.chronos_pv(p, pv, ghi, cc, po, H, log=log)

    pvf = {
        "persist": cached("pv_persist", lambda: np.stack([F.pv_persistence(pv[:, k], po, ptr, H)
                                                         for k in range(pv.shape[1])], 1)),
        "lgbm": cached("pv_lgbm", lambda: F.pv_lgbm(pv, ghi, cc, doy, po, ptr, H)),
        "chronos_zs": cached("pv_chronos_zs", lambda: F.chronos_pv(pipe(), pv, ghi, cc, po, H, log=log)),
        "chronos_ft": cached("pv_chronos_ft", pv_ft),
    }

    # ---------------- accuracy tables
    rows = []
    Ytr = F._windows(D, do, H)
    split = np.where(do < tr_end, "train", np.where(do < 5 * F.SPD, "val", "test"))
    for m, q in dem.items():
        for sp in ("val", "test"):
            sel = (split == sp) & np.all(np.isfinite(Ytr), 1)
            y, qq = Ytr[sel], q[sel]
            rows.append(dict(target="demand", method=m, split=sp, pinball=F.pinball(qq, y),
                             mae=float(np.mean(abs(qq[..., 10] - y))), mape=float(np.mean(abs(qq[..., 10] - y) / y)),
                             cov80=F.coverage(qq, y), cov98=F.coverage(qq, y, 0.01, 0.99)))
    Ypv = np.stack([F._windows(pv[:, k], po, H) for k in range(pv.shape[1])], 1)
    is23 = np.isin(po, p23)
    for m, q in pvf.items():
        y, qq = Ypv[is23], q[is23]
        rows.append(dict(target="pv", method=m, split="test2023", pinball=F.pinball(qq, y),
                         mae=float(np.mean(abs(qq[..., 10] - y))), mape=np.nan,
                         cov80=F.coverage(qq, y), cov98=F.coverage(qq, y, 0.01, 0.99)))
    acc = pd.DataFrame(rows)
    acc.to_csv(RESULTS / "forecast_accuracy.csv", index=False)
    print(acc.round(4).to_string())
    log("done")


if __name__ == "__main__":
    main()
