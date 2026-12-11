""": analysis variant switch.

S2_M5_VARIANT unset -> the analysis fixed in advance, unchanged (original M5).
S2_M5_VARIANT=m5m -> the matched accuracy head M5m replaces M5 everywhere (rows of closed_loop_*_m5m.csv and their
                       per-step parquet, relabelled M5); every other method, the oracle and all settings unchanged.
                       Outputs go to *_m5m names, so nothing of the original analysis is overwritten.
"""
import os
from pathlib import Path

import pandas as pd

V = os.environ.get("S2_M5_VARIANT", "")
assert V in ("", "m5m"), V
SFX = f"_{V}" if V else ""


def _alt(path, steps):
    p = Path(path)
    if steps:                                          # closed_loop_test_steps.parquet -> closed_loop_test_m5m_steps.parquet
        return p.with_name(p.name.replace("_steps.parquet", f"{SFX}_steps.parquet"))
    return p.with_name(p.stem + SFX + p.suffix)


def _swap(df, alt, reader, path):
    if not V or not Path(path).name.startswith("closed_loop_"):
        return df
    if not alt.exists():
        if (df.method == "M5").any():
            raise FileNotFoundError(f"variant {V}: {alt} missing but {path} has M5 rows")
        return df
    x = reader(alt)
    assert set(x.method.unique()) == {"M5m"}, set(x.method.unique())
    return pd.concat([df[df.method != "M5"], x.assign(method="M5")], ignore_index=True)


def read_csv(path, **kw):
    return _swap(pd.read_csv(path, **kw), _alt(path, False), pd.read_csv, path)


def read_parquet(path, **kw):
    return _swap(pd.read_parquet(path, **kw), _alt(path, True), pd.read_parquet, path)
