"""Probabilistic forecasters for demand (work units/s) and PV (kW per kWp).

Convention: an origin t means observations up to step t-1 are known; the forecast covers
steps t..t+H-1 (array axis h = 0..H-1). All methods return quantiles at QL levels,
shape (..., H, Q), sorted (no crossing).
"""
from __future__ import annotations

import numpy as np

QL = np.array([0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
               0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99])
SPD = 96  # steps per day at 15 min


def pinball(q, y, levels=QL):
    """Mean pinball loss. q (..., Q), y (...)."""
    d = y[..., None] - q
    return np.mean(np.maximum(levels * d, (levels - 1) * d))


def coverage(q, y, lo=0.1, hi=0.9, levels=QL):
    i, j = int(np.argmin(abs(levels - lo))), int(np.argmin(abs(levels - hi)))
    return float(np.mean((y >= q[..., i]) & (y <= q[..., j])))


def pit_hist(q, y, levels=QL):
    """Fraction of observations below each quantile (calibration curve)."""
    return np.array([np.mean(y <= q[..., j]) for j in range(len(levels))])


def _windows(x, origins, H):
    """y[o, h] = x[o + h] (NaN beyond end)."""
    xp = np.concatenate([x, np.full(H, np.nan)])
    return np.stack([xp[origins + h] for h in range(H)], -1)


# --------------------------------------------------------------------------- demand
def demand_persistence(D, origins, train_origins, H):
    base = D[origins - 1]
    ratio = _windows(D, train_origins, H) / D[train_origins - 1][:, None]
    rq = np.nanquantile(ratio, QL, axis=0).T                     # (H, Q)
    return base[:, None, None] * rq[None]


def _demand_feats(D, origins, H, tod0):
    rows = []
    for h in range(H):
        tgt = origins + h
        tod = (tod0 + tgt) % SPD
        f = np.stack([D[origins - 1], D[origins - 2], D[origins - 4], D[np.maximum(tgt - SPD, 0)],
                      D[np.maximum(origins - 1 - SPD, 0)],
                      np.sin(2 * np.pi * tod / SPD), np.cos(2 * np.pi * tod / SPD), np.full(len(origins), h)], 1)
        rows.append(f)
    return np.stack(rows, 1)                                      # (N, H, F)


def demand_lgbm(D, origins, train_origins, H, seed=0):
    import lightgbm as lgb
    Xtr = _demand_feats(D, train_origins, H, 0).reshape(-1, 8)
    ytr = _windows(D, train_origins, H).reshape(-1)
    ok = np.isfinite(ytr)
    # predict ratio to last observation (scale-free)
    base_tr = np.repeat(D[train_origins - 1], H)
    X = _demand_feats(D, origins, H, 0).reshape(-1, 8)
    out = np.zeros((len(X), len(QL)))
    for j, a in enumerate(QL):
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(a), n_estimators=150, learning_rate=0.05,
                              num_leaves=8, min_child_samples=20, random_state=seed, verbose=-1)
        m.fit(Xtr[ok], (ytr / base_tr)[ok])
        out[:, j] = m.predict(X)
    out = np.sort(out, -1).reshape(len(origins), H, -1)
    return out * D[origins - 1][:, None, None]


# --------------------------------------------------------------------------- PV
def pv_persistence(pv, origins, train_origins, H):
    """Smart persistence: same time yesterday + empirical residual quantiles by hour of day."""
    yest = _windows(pv, origins - SPD, H)
    ytr = _windows(pv, train_origins, H) - _windows(pv, train_origins - SPD, H)
    hod_tr = ((train_origins[:, None] + np.arange(H)) % SPD) // 4
    rq = np.zeros((24, len(QL)))
    for hh in range(24):
        v = ytr[hod_tr == hh]
        v = v[np.isfinite(v)]
        rq[hh] = np.quantile(v, QL) if len(v) else 0
    hod = ((origins[:, None] + np.arange(H)) % SPD) // 4
    return np.clip(yest[..., None] + rq[hod], 0, None)


def _pv_feats(pv, ghi, cc, origins, H, site_id, doy):
    feats = []
    for h in range(H):
        tgt = origins + h
        tod = tgt % SPD
        # clear-sky proxy: max PV at the same time of day over the past 14 days
        cs = np.max(np.stack([pv[np.maximum(tgt - d * SPD, 0)] for d in range(1, 15)], 0), 0)
        f = np.stack([ghi[tgt], cc[tgt], ghi[origins - 1], pv[origins - 1], pv[tgt - SPD], cs,
                      np.sin(2 * np.pi * tod / SPD), np.cos(2 * np.pi * tod / SPD),
                      np.sin(2 * np.pi * doy[tgt] / 365.25), np.cos(2 * np.pi * doy[tgt] / 365.25),
                      np.full(len(origins), h), np.full(len(origins), site_id)], 1)
        feats.append(f)
    return np.stack(feats, 1)


def pv_lgbm(pv_all, ghi_all, cc_all, doy, origins, train_origins, H, seed=0, max_rows=400_000):
    """One quantile LightGBM per level, shared across sites (site id as a feature)."""
    import lightgbm as lgb
    K = pv_all.shape[1]
    Xtr, ytr = [], []
    for k in range(K):
        Xtr.append(_pv_feats(pv_all[:, k], ghi_all[:, k], cc_all[:, k], train_origins, H, k, doy).reshape(-1, 12))
        ytr.append(_windows(pv_all[:, k], train_origins, H).reshape(-1))
    Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
    ok = np.isfinite(ytr)
    Xtr, ytr = Xtr[ok], ytr[ok]
    rng = np.random.default_rng(seed)
    if len(ytr) > max_rows:
        sel = rng.choice(len(ytr), max_rows, replace=False)
        Xtr, ytr = Xtr[sel], ytr[sel]
    models = []
    for a in QL:
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(a), n_estimators=300, learning_rate=0.05,
                              num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                              random_state=seed, verbose=-1, n_jobs=8)
        m.fit(Xtr, ytr, categorical_feature=[11])
        models.append(m)
    out = np.zeros((len(origins), K, H, len(QL)))
    for k in range(K):
        X = _pv_feats(pv_all[:, k], ghi_all[:, k], cc_all[:, k], origins, H, k, doy).reshape(-1, 12)
        P = np.stack([m.predict(X) for m in models], -1)
        out[:, k] = np.clip(np.sort(P, -1), 0, None).reshape(len(origins), H, -1)
    return out


# --------------------------------------------------------------------------- Chronos-2
def load_chronos(path="amazon/chronos-2", device="cuda"):
    import torch
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(str(path), device_map=device, dtype=torch.float32)


def chronos_demand(pipe, D, origins, H, ctx=672, batch_size=256):
    inputs = [D[max(0, o - ctx):o].astype(np.float32) for o in origins]
    q, _ = pipe.predict_quantiles(inputs, prediction_length=H, quantile_levels=list(QL), batch_size=batch_size)
    return np.sort(np.stack([x[0].cpu().numpy() for x in q]), -1)


def pv_items(pv, ghi, cc, origins, H, ctx):
    items = []
    for o in origins:
        s = max(0, o - ctx)
        items.append({"target": pv[s:o].astype(np.float32),
                      "past_covariates": {"ghi": ghi[s:o].astype(np.float32) / 1000, "cc": cc[s:o].astype(np.float32) / 100},
                      "future_covariates": {"ghi": ghi[o:o + H].astype(np.float32) / 1000,
                                            "cc": cc[o:o + H].astype(np.float32) / 100}})
    return items


def chronos_pv(pipe, pv_all, ghi_all, cc_all, origins, H, ctx=672, batch_size=256, log=None):
    K = pv_all.shape[1]
    out = np.zeros((len(origins), K, H, len(QL)), np.float32)
    for k in range(K):
        for s in range(0, len(origins), 8192):
            o = origins[s:s + 8192]
            q, _ = pipe.predict_quantiles(pv_items(pv_all[:, k], ghi_all[:, k], cc_all[:, k], o, H, ctx),
                                          prediction_length=H, quantile_levels=list(QL), batch_size=batch_size)
            out[s:s + len(o), k] = np.stack([x[0].cpu().numpy() for x in q])
            if log:
                log(f"  chronos pv site {k} {s + len(o)}/{len(origins)}")
    return np.clip(np.sort(out, -1), 0, None)
