"""(post hoc, review 11 Dec): PV forecaster without weather inputs (demonstrably causal), heads not retrained.

  fit: Chronos-2 PV fine-tuned exactly as the Base PV model (s2ft_base.run_pv: 600 steps, rate 1e-5, even/odd
            cross-fitted recalibration, final fit on all 13 cycles) but with NO weather covariates (past PV only)
            -> results_v2/forecasts/ft/pv_m4nw.npy
  heads: the PV heads of the exported M5, M6 and M5m checkpoints (seed 0, per fold; heads NOT retrained) applied to
            pv_m4nw -> results_v2/forecasts/ft/f<fold>/pv_<name>nw.npy; demand forecasts are copied unchanged
            (demand never used weather) -> demand_<name>nw.npy, also demand_m4nw.npy.
Closed loop: s2_run.py test M4,M5,M6,M5m --nw (seed 0; margins bracketing the matched level; own CSVs _nw).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC, OUT  # noqa: E402

FT = OUT / "forecasts" / "ft"
CKC = OUT / "ckpt" / "chronos"


def fit():
    from chronos.chronos2.preprocess import from_list_of_dicts
    from teleorch import forecast as F
    from teleorch.config import Config
    from teleorch.data import load_solar
    from teleorch.forecast import QL, SPD
    from teleorch.scenarios import pit
    from s2ft_base import _fit, log, pv_split, recal
    cfg = Config()
    H = cfg.horizon
    pvdf = load_solar(cfg)["pv"]
    pv = pvdf.to_numpy()
    po = np.load(FC / "pv_origins.npy")
    day0 = pv_split(pvdf.index, po)["day0"]
    K = pv.shape[1]

    def items(cycles):
        out = []
        for c in cycles:
            s, e = (day0 + 28 * c) * SPD, (day0 + 28 * c + 21) * SPD
            out += [{"target": pv[s:e, k].astype(np.float32)} for k in range(K)]
        return from_list_of_dicts(out, prediction_length=H)

    def predict(pipe, origins):
        q = np.zeros((len(origins), K, H, len(QL)), np.float32)
        for k in range(K):
            for s in range(0, len(origins), 8192):
                o = origins[s:s + 8192]
                it = [{"target": pv[max(0, x - 672):x, k].astype(np.float32)} for x in o]
                r, _ = pipe.predict_quantiles(it, prediction_length=H, quantile_levels=list(QL), batch_size=256)
                q[s:s + len(o), k] = np.stack([x[0].cpu().numpy() for x in r])
        return np.clip(np.sort(q, -1), 0, None)

    ev, od = [c for c in range(13) if c % 2 == 0], [c for c in range(13) if c % 2 == 1]
    pits = []
    for train_c, test_c, tag in ((ev, od, "even"), (od, ev, "odd")):
        p = _fit(items(train_c), 600, CKC / f"pvnw_{tag}", batch_size=128, context_length=672)
        rel = po // SPD - day0
        o = po[np.isin(rel // 28, test_c) & (rel % 28 < 21) & (rel >= 0) & (rel < 364)][::3]
        q = predict(p, o)
        y = np.stack([F._windows(pv[:, k], o, H) for k in range(K)], 1)
        day = q[..., -1] > 1e-6
        pits.append(pit(q, y)[day])
        log(f"pv-nw cross-fit {tag}: {day.sum()} PIT values")
        del p
    p = _fit(items(list(range(13))), 600, CKC / "pvnw_final", batch_size=128, context_length=672)
    q = predict(p, po)
    q2, lv = recal(q, np.concatenate(pits))
    q2[q[..., -1] <= 1e-6] = 0
    np.save(FT / "pv_m4nw.npy", np.clip(q2, 0, None).astype(np.float32))
    log("pv-nw done")


def heads():
    import torch
    from s2_select import _heads
    from teleorch.config import Config
    from teleorch.data import load_solar
    from teleorch.dfl import pv_features
    from teleorch.forecast import SPD
    H = Config().horizon
    pvidx = load_solar(Config())["pv"].index
    po = np.load(FC / "pv_origins.npy")
    base = np.load(FT / "pv_m4nw.npy", mmap_mode="r")
    K = base.shape[1]
    rows = {}
    for f in (6, 4, 2):
        d = FT / f"f{f}"
        shutil.copyfile(d / "demand_m4.npy", d / "demand_m4nw.npy")
        exp = {**json.loads((OUT / "ft" / f"f{f}" / "head_exports.json").read_text()),
               **json.loads((OUT / "ft" / f"f{f}" / "head_exports_m5m.json").read_text())}
        for name in ("m5_s0", "m6_s0", "m5m_s0"):
            ck = exp[name]["ckpt"]
            hD, hP = _heads(Path(ck), K)
            out = np.zeros(base.shape, np.float32)
            with torch.no_grad():
                for s in range(0, len(po), 8192):
                    p = po[s:s + 8192]
                    qP = torch.as_tensor(np.asarray(base[s:s + 8192]), dtype=torch.float64)
                    tod = torch.as_tensor((p[:, None] + np.arange(H)) % SPD, dtype=torch.float64)
                    doy = torch.as_tensor(pvidx.day_of_year.to_numpy()[p].astype(float), dtype=torch.float64)
                    dark = (qP[..., -1] <= 1e-6).unsqueeze(-1)
                    q2 = torch.clamp(hP(qP, pv_features(qP, tod, doy), torch.ones_like(qP[..., 0])), min=0.0)
                    out[s:s + 8192] = torch.where(dark, torch.zeros_like(q2), q2).numpy()
            np.save(d / f"pv_{name}nw.npy", np.maximum.accumulate(out, -1))
            shutil.copyfile(d / f"demand_{name}.npy", d / f"demand_{name}nw.npy")
            rows[f"f{f}/{name}nw"] = ck
    (OUT / "ft" / "pv_noweather_heads.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1), flush=True)


if __name__ == "__main__":
    {"fit": fit, "heads": heads}[sys.argv[1]]()
