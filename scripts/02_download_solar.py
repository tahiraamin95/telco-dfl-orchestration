"""Stage 1: photovoltaic + weather-forecast data for the simulated telco sites.

* PVGIS 6 / v5.3 hourly series (EU JRC, free): modeled AC PV output for 1 kWp,
  optimal tilt, south-facing, 14 % system loss. Treated as the *actual* PV.
* Open-Meteo Historical Forecast API (free, non-commercial, CC-BY 4.0 attribution):
  weather forecasts as available at issue time -> forecast covariates.

Outputs data/processed/pv_hourly.parquet and data/processed/wx_fcst_hourly.parquet
(long format: time, site...). Raw JSON responses are cached in data/raw/.
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed"
for d in (RAW / "pvgis", RAW / "openmeteo", OUT):
    d.mkdir(parents=True, exist_ok=True)

SITES = {  # illustrative telco edge sites in one region (Iberia)
    "MAD": (40.4168, -3.7038),
    "SVQ": (37.3891, -5.9845),
    "BCN": (41.3874, 2.1686),
    "VLC": (39.4699, -0.3763),
    "BIO": (43.2630, -2.9350),
}
YEARS = (2022, 2023)
UA = {"User-Agent": "research-sim/0.1"}


def get_json(url, params, cache: Path):
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(5):
        r = requests.get(url, params=params, headers=UA, timeout=120)
        if r.status_code == 200:
            cache.write_text(r.text)
            return r.json()
        print("  retry", attempt, r.status_code, r.text[:200])
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()


def pvgis(site, lat, lon):
    js = get_json(
        "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc",
        dict(lat=lat, lon=lon, startyear=YEARS[0], endyear=YEARS[1], pvcalculation=1,
             peakpower=1, loss=14, optimalangles=1, outputformat="json", components=0),
        RAW / "pvgis" / f"{site}.json")
    df = pd.DataFrame(js["outputs"]["hourly"])
    t = pd.to_datetime(df["time"], format="%Y%m%d:%H%M", utc=True)
    # PVGIS stamps hourly values at HH:MM (MM = sun-position minute); assign to the hour.
    out = pd.DataFrame({"time": t.dt.floor("h"), "site": site,
                        "pv_kw_per_kwp": df["P"].astype(float) / 1000.0,
                        "ghi_poa": df["G(i)"].astype(float), "t2m": df["T2m"].astype(float)})
    meta = js["inputs"]["mounting_system"]["fixed"]
    print(f"  {site}: tilt={meta['slope']['value']} az={meta['azimuth']['value']}, "
          f"annual yield={out.pv_kw_per_kwp.sum() / len(YEARS):.0f} kWh/kWp")
    return out


def openmeteo(site, lat, lon):
    js = get_json(
        "https://historical-forecast-api.open-meteo.com/v1/forecast",
        dict(latitude=lat, longitude=lon, start_date=f"{YEARS[0]}-01-01",
             end_date=f"{YEARS[1]}-12-31", timezone="UTC",
             hourly="shortwave_radiation,direct_radiation,diffuse_radiation,cloud_cover,temperature_2m"),
        RAW / "openmeteo" / f"{site}.json")
    h = js["hourly"]
    out = pd.DataFrame({k: h[k] for k in h if k != "time"})
    out.insert(0, "time", pd.to_datetime(h["time"], utc=True))
    out.insert(1, "site", site)
    return out


def main():
    pv, wx = [], []
    for s, (lat, lon) in SITES.items():
        print("site", s)
        pv.append(pvgis(s, lat, lon))
        wx.append(openmeteo(s, lat, lon))
    pv = pd.concat(pv, ignore_index=True)
    wx = pd.concat(wx, ignore_index=True)
    pv.to_parquet(OUT / "pv_hourly.parquet")
    wx.to_parquet(OUT / "wx_fcst_hourly.parquet")
    m = pv.merge(wx, on=["time", "site"])
    print(m.groupby("site")[["pv_kw_per_kwp", "shortwave_radiation"]].corr().round(3))
    print("rows", len(pv), len(wx), "NaN in forecasts:", int(wx.isna().sum().sum()))


if __name__ == "__main__":
    main()
