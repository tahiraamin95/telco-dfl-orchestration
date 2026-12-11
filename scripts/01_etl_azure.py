"""Stage 1 ETL: aggregate Azure LLM inference 2024 traces into fixed time bins.

Input: data/raw/azure/AzureLLMInferenceTrace_{code,conv}_1week.csv (CC-BY, Stojkovic et al. HPCA'25)
Output: data/processed/azure_llm_5min.parquet with per-service columns
        req, in_tok, out_tok (sum per bin) and p99 of out_tok per bin.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/azure"
OUT = ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)
BIN = "5min"


def aggregate(path: Path) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, chunksize=4_000_000,
                             dtype={"ContextTokens": "int32", "GeneratedTokens": "int32"}):
        ts = pd.to_datetime(chunk["TIMESTAMP"], utc=True, format="ISO8601")
        chunk = chunk.assign(bin=ts.dt.floor(BIN))
        g = chunk.groupby("bin").agg(req=("ContextTokens", "size"),
                                     in_tok=("ContextTokens", "sum"),
                                     out_tok=("GeneratedTokens", "sum"))
        parts.append(g)
    df = pd.concat(parts).groupby(level=0).sum()
    return df


def main():
    frames = {}
    for svc in ["code", "conv"]:
        df = aggregate(RAW / f"AzureLLMInferenceTrace_{svc}_1week.csv")
        frames[svc] = df.add_prefix(f"{svc}_")
        print(svc, df.index.min(), df.index.max(), len(df), "bins,", int(df.req.sum()), "requests")
    # Each service keeps its own complete 7-day window (code: May 10-16, conv: May 12-18).
    # Alignment into one workload happens in teleorch.data (weekday-matched splice).
    for svc, df in frames.items():
        idx = pd.date_range(df.index.min(), df.index.max(), freq=BIN, tz="UTC")
        print(svc, "missing bins:", len(idx.difference(df.index)))
        df = df.reindex(idx).interpolate(limit=3).astype("float64")
        df.index.name = "time"
        df.to_parquet(OUT / f"azure_{svc}_5min.parquet")
        print(df.describe().T[["mean", "min", "max"]])


if __name__ == "__main__":
    main()
