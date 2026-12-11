"""Load and align workload and solar data at the planning resolution."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA, SITES, Config


def load_workload(cfg: Config) -> pd.DataFrame:
    """7-day workload on a relative-day axis (both services start at day 0, 00:00 UTC).

    Code trace (May 10-16) and conversation trace (May 12-18) are each kept in
    chronological order and overlaid by relative day; weekday alignment is not claimed.
    Columns (per second rates): D = work units/s (reference replica-seconds per second),
    R = requests/s, Wpre = prefill work units/s, plus per-service D_code/D_conv.
    """
    rule = f"{cfg.step_min}min"
    out = {}
    for svc in ("code", "conv"):
        d = pd.read_parquet(DATA / f"azure_{svc}_5min.parquet").resample(rule).sum()
        d = d.iloc[: 7 * 24 * 60 // cfg.step_min]
        pre = d[f"{svc}_in_tok"] / cfg.ref_prefill_tps
        dec = d[f"{svc}_out_tok"] / cfg.ref_decode_tps
        out[f"D_{svc}"] = ((pre + dec) / cfg.dt_s).to_numpy() * cfg.demand_scale
        out[f"Wpre_{svc}"] = (pre / cfg.dt_s).to_numpy() * cfg.demand_scale
        out[f"R_{svc}"] = (d[f"{svc}_req"] / cfg.dt_s).to_numpy() * cfg.demand_scale
    df = pd.DataFrame(out)
    df["D"] = df.D_code + df.D_conv
    df["R"] = df.R_code + df.R_conv
    df["Wpre"] = df.Wpre_code + df.Wpre_conv
    spd = 24 * 60 // cfg.step_min
    df["day"] = np.arange(len(df)) // spd
    df["tod"] = np.arange(len(df)) % spd
    # nominal timestamps (conv timeline) only for plotting
    df.index = pd.date_range("2024-05-12", periods=len(df), freq=rule, tz="UTC")
    return df


def _hourly_to_step(s: pd.Series, offset_min: int, rule: str) -> pd.Series:
    """Hourly-average series stamped at hour start -> step series (linear interp. of centred values)."""
    s = s.copy()
    s.index = s.index + pd.Timedelta(minutes=offset_min)
    full = pd.date_range(s.index.min().floor("D"), s.index.max().ceil("D") - pd.Timedelta(rule), freq=rule, tz="UTC")
    return s.reindex(s.index.union(full)).interpolate("time").reindex(full).fillna(0.0).clip(lower=0)


def load_solar(cfg: Config) -> dict:
    """PV actual (kW per kWp) and forecast covariate GHI (W/m2), per site, at step resolution.

    PVGIS hourly values are treated as hour averages centred at HH:30.
    Open-Meteo radiation is the mean over the *preceding* hour -> centred at HH-00:30.
    """
    rule = f"{cfg.step_min}min"
    pv = pd.read_parquet(DATA / "pv_hourly.parquet")
    wx = pd.read_parquet(DATA / "wx_fcst_hourly.parquet")
    pv_s, ghi_s, cc_s = {}, {}, {}
    for s in SITES:
        p = pv[pv.site == s.code].set_index("time")["pv_kw_per_kwp"].sort_index()
        w = wx[wx.site == s.code].set_index("time").sort_index()
        pv_s[s.code] = _hourly_to_step(p, 30, rule)
        ghi_s[s.code] = _hourly_to_step(w["shortwave_radiation"], -30, rule)
        cc_s[s.code] = _hourly_to_step(w["cloud_cover"], -30, rule)
    pvdf = pd.DataFrame(pv_s)
    idx = pvdf.index
    ghi = pd.DataFrame(ghi_s).reindex(idx).ffill().fillna(0)
    cc = pd.DataFrame(cc_s).reindex(idx).ffill().fillna(0)
    return dict(pv=pvdf, ghi=ghi, cloud=cc)


QUANTILES = np.array([0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                      0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99])
