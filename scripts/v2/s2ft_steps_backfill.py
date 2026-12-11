"""Per-step log backfill for test-day closed-loop lanes that were run before per-step logging existed
(fold 6/4/2 M0-M4, fold 6 M5). The closed loop is deterministic (planner R1 seeded, no wall-clock limits), so the
lanes are re-run on the GPU exactly as s2_run.py ran them (same lane order and batch size) and only the per-step rows
are kept: results_v2/ft/f<fold>/closed_loop_test_steps.parquet. closed_loop_test.csv is NOT modified.
Verification: every re-run lane's aggregates must equal the stored CSV row (cost, each cost term, energy, compliant
requests, starts); max abs / rel differences -> results_v2/ft/f<fold>/steps_backfill_test.json (verified = rel <= 1e-9).
M5 seed-0 lanes that repeat M4 seed 0 (reused_from set, or the fold's m5_identity.json closed_loop_identical) get
M4 seed 0's per-step rows (relabelled) instead of a re-run. The oracle is not backfilled (60 s wall-clock MILP limit:
not reproducible); its per-step log is written by s2_oracle.py itself.
Usage: S2_FOLD=<f> s2ft_steps_backfill.py [max_batches] (with max_batches: run at most that many pending batches and
exit; the queue calls it batch by batch so that a closed-loop job never waits more than one batch)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_eval import (FOLD, LANE_KEYS, OUT, OUTF, append_steps, lane, log, make_env, run_lanes, steps_path,  # noqa: E402
                     windows_ft)

CHECK = ("cost", "c_energy", "c_grid", "c_slo", "c_start", "energy_kwh", "grid_kwh", "compliant", "starts")


def key_of(r):
    fc = r["fc"]
    fc = "" if fc is None or (isinstance(fc, float) and fc != fc) else str(fc)
    return (r["method"], fc, round(float(r["margin"]), 4), float(r["cvar"]), bool(r["reserve"]), int(r["seed"]),
            r["policy"], r["window"])


def batch_size():
    b = 48
    bf = OUT / "ft" / "state" / "batch.txt"
    if bf.exists():
        b = int(bf.read_text().strip())
    pj = OUT / "ft" / "batch_probe.json"
    if pj.exists():
        b = int(json.loads(pj.read_text()).get("best_single", b))
    return b


def m5_copies(d):
    """Index of M5 seed-0 rows whose steps are M4 seed 0's."""
    m5 = (d.method == "M5") & (d.seed == 0)
    ident = OUTF / "m5_identity.json"
    if ident.exists() and json.loads(ident.read_text()).get("closed_loop_identical"):
        return d.index[m5]
    if "reused_from" in d:
        return d.index[m5 & d.reused_from.notna()]
    return d.index[[]]


def main():
    maxb = int(sys.argv[1]) if len(sys.argv) > 1 else None
    csv = OUTF / "closed_loop_test.csv"
    d = pd.read_csv(csv)
    sp = steps_path(csv)
    have = set()
    if sp.exists():
        s = pd.read_parquet(sp, columns=list(LANE_KEYS))
        have = {key_of(r) for r in s.drop_duplicates().to_dict("records")}
    copy_ix = set(m5_copies(d))
    miss = [i for i, r in d.iterrows() if key_of(r) not in have]
    run_ix = [i for i in miss if i not in copy_ix]
    log(f"fold {FOLD}: {len(d)} lanes, {len(have)} with steps, {len(run_ix)} to re-run, "
        f"{len([i for i in miss if i in copy_ix])} M5 seed-0 lanes to copy from M4 seed 0")
    rep_p = OUTF / "steps_backfill_test.json"
    rep = json.loads(rep_p.read_text()) if rep_p.exists() else {"batches": []}
    if run_ix:
        env = make_env()
        W = windows_ft(env, "test", FOLD)
        wo = {w["wid"]: (k, w) for k, w in enumerate(W)}
        sub = d.loc[run_ix].copy()
        sub["_w"] = sub.window.map(lambda x: wo[x][0])
        # s2_run.py order: lanes built method -> seed spec -> margin -> window, then stable sort by (cvar, method, seed, margin)
        sub = sub.sort_values(["cvar", "method", "seed", "margin", "_w"], kind="stable")
        assert sub.policy.nunique() == 1
        pol = sub.policy.iloc[0]
        lanes = [lane(r.method, None if (isinstance(r.fc, float) and r.fc != r.fc) else r.fc, float(r.margin),
                      wo[r.window][1], cvar=float(r.cvar), reserve=bool(r.reserve), seed=int(r.seed))
                 for r in sub.itertuples()]
        B = batch_size()
        job = sub.method.map(lambda m: "base" if m in ("M0", "M1", "M2", "M3", "M4") else "m5" if m == "M5" else "m6m7").to_numpy()
        chunks = [(j, ix[b:b + B]) for j in ("base", "m5", "m6m7") for ix in [np.flatnonzero(job == j)] for b in range(0, len(ix), B)]
        nch = len(chunks)
        chunks = chunks[:maxb] if maxb else chunks
        for c, (j, ix) in enumerate(chunks):                 # batches per original s2_run job (same composition)
            df = run_lanes(env, [lanes[i] for i in ix], pol, tag=f"f{FOLD} steps backfill {j} pending batch {c + 1}/{nch}")
            ref = sub.iloc[ix].reset_index(drop=True)
            assert [key_of(r) for r in df.to_dict("records")] == [key_of(r) for r in ref.to_dict("records")]
            diff = {c: float(np.max(np.abs(df[c].to_numpy() - ref[c].to_numpy()))) for c in CHECK}
            rel = {c: float(np.max(np.abs(df[c].to_numpy() - ref[c].to_numpy()) / np.maximum(np.abs(ref[c].to_numpy()), 1e-9)))
                   for c in CHECK}
            ok = max(rel.values()) <= 1e-9
            rep["batches"].append(dict(job=j, lanes=len(df), max_abs_diff=diff, max_rel_diff=rel, bit_identical=max(diff.values()) == 0.0,
                                       verified=ok))
            log(f"batch {c + 1} ({j}): {'VERIFIED' if ok else 'MISMATCH'} vs stored CSV, max rel diff {max(rel.values()):.2e}")
            append_steps(csv, df.attrs.pop("steps"))
            rep_p.write_text(json.dumps(rep, indent=1))
    if maxb and run_ix and nch > maxb:
        log(f"{maxb} batch(es) done, {nch - maxb} pending: exit (next call continues)")
        return
    # M5 seed 0 = M4 seed 0 (bit-identical forecasts, same planner seed)
    cp = [i for i in miss if i in copy_ix]
    if cp:
        s = pd.read_parquet(sp)
        m4 = s[(s.method == "M4") & (s.seed == 0)]
        need = d.loc[cp]
        got = m4[m4.set_index(["margin", "window"]).index.isin(pd.MultiIndex.from_frame(need[["margin", "window"]]))].copy()
        assert len(got) == len(cp) * s.step.nunique(), (len(got), len(cp))
        got["method"] = "M5"
        got["fc"] = f"f{FOLD}/m5_s0"
        append_steps(csv, got)
        rep["m5_seed0_copied_from_m4_seed0"] = len(cp)
        log(f"{len(cp)} M5 seed-0 lanes: per-step rows copied from M4 seed 0")
    s = pd.read_parquet(sp, columns=list(LANE_KEYS))
    left = len(d) - len({key_of(r) for r in s.drop_duplicates().to_dict("records")} & {key_of(r) for _, r in d.iterrows()})
    rep["lanes_without_steps"] = left
    rep["verified_all"] = all(b["verified"] for b in rep["batches"])
    rep_p.write_text(json.dumps(rep, indent=1))
    log(f"done: lanes without steps {left}; all re-run batches verified: {rep['verified_all']}")
    assert left == 0


if __name__ == "__main__":
    main()
