"""(post hoc, review 11 Dec): request-level check of the Erlang-C latency model.

For sampled 15-min steps of the three test days, the actual requests of the Azure traces (both services, real arrival
times and token counts) are replayed through a first-come-first-served queue with n replicas at one site. Each request
occupies a replica for its own work / speed (the model's replica-second unit), and its TTFT is
wait + own prefill / speed + largest round trip into the site. Requests are thinned at random so the site runs at a
target utilisation rho = load / (n * speed). The 5 minutes before the step warm the queue up; only requests that
arrive inside the step are scored.
Compared per step: the request-level share with TTFT > 1.5 s (and the request-level p99 TTFT) against the model of the
evaluation: Erlang-C P(wait > budget) with the step's mean work and mean prefill per request.
Writes results_v2/paper/checks/latency_check.{json,csv}.
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_workload  # noqa: E402
from teleorch.system import system_from_workload, tail_violation  # noqa: E402

RAW = ROOT / "data" / "raw" / "azure"
OUTD = ROOT / "results_v2" / "paper" / "checks"
DAYS = (6, 4, 2)
START = {"code": pd.Timestamp("2024-05-10", tz="UTC"), "conv": pd.Timestamp("2024-05-12", tz="UTC")}
RHOS = (0.70, 0.80, 0.90, 0.95, 0.98)
STEP_EVERY = 4                 # every 4th step of each day (24 steps per day)
WARM = 300.0
SITES = {"MAD": 0, "SVQ": 3}   # one H100 site (n_max 16) and one A100 site (n_max 13)


def load_requests(cfg):
    """-> dict day -> DataFrame(t = seconds since the start of the relative day, work, pre) of both services."""
    out = {d: [] for d in DAYS}
    for svc in ("code", "conv"):
        x = pd.read_csv(RAW / f"AzureLLMInferenceTrace_{svc}_1week.csv", engine="pyarrow")
        ts = pd.to_datetime(x.TIMESTAMP, utc=True, format="ISO8601")
        rel = (ts - START[svc]).dt.total_seconds().to_numpy()
        day = (rel // 86400).astype(int)
        pre = x.ContextTokens.to_numpy() / cfg.ref_prefill_tps
        work = pre + x.GeneratedTokens.to_numpy() / cfg.ref_decode_tps
        for d in DAYS:
            m = day == d
            out[d].append(pd.DataFrame(dict(t=rel[m] - d * 86400, work=work[m], pre=pre[m])))
        print(f"loaded {svc}: {len(x):,} requests", flush=True)
    return {d: pd.concat(v).sort_values("t", ignore_index=True) for d, v in out.items()}


def simulate(arr, svc, n):
    """FCFS G/G/n: arrival times (sorted), service times -> waits."""
    free = [0.0] * n
    heapq.heapify(free)
    wait = np.empty(len(arr))
    for i, (a, s) in enumerate(zip(arr, svc)):
        f = heapq.heappop(free)
        st = a if a > f else f
        wait[i] = st - a
        heapq.heappush(free, st + s)
    return wait


def main():
    cfg = Config()
    sysm = system_from_workload(cfg, load_workload(cfg))
    rtt_max = sysm.rtt_ms.max(0) / 1000.0
    req = load_requests(cfg)
    rng = np.random.default_rng(16)
    rows = []
    for d in DAYS:
        r = req[d]
        t = r.t.to_numpy()
        for step in range(0, 96, STEP_EVERY):
            t0, t1 = step * 900.0, (step + 1) * 900.0
            win = (t >= t0 - WARM) & (t < t1)
            inside = (t >= t0) & (t < t1)
            D = r.work.to_numpy()[inside].sum() / 900.0               # work units per second in the step
            wbar = r.work.to_numpy()[inside].mean()
            pbar = r.pre.to_numpy()[inside].mean()
            a_all, w_all, p_all = t[win], r.work.to_numpy()[win], r.pre.to_numpy()[win]
            sc_all = a_all >= t0
            for site, k in SITES.items():
                n, s = int(sysm.nmax[k]), float(sysm.speed[k])
                for rho in RHOS:
                    p = rho * n * s / D
                    if p > 1:
                        continue
                    keep = rng.random(len(a_all)) < p
                    a, w, pr, sc = a_all[keep], w_all[keep], p_all[keep], sc_all[keep]
                    wait = simulate(a, w / s, n)
                    ttft = wait + pr / s + rtt_max[k]
                    late_sim = float((ttft[sc] > cfg.ttft_slo_s).mean())
                    lam, mu = p * D / wbar, s / wbar
                    late_mod = tail_violation(n, lam, mu, cfg.ttft_slo_s - pbar / s - rtt_max[k])
                    rows.append(dict(day=d, step=step, site=site, n=n, speed=s, rho=rho, req=int(sc.sum()),
                                     late_sim=late_sim, late_model=float(late_mod),
                                     late_queue_only=float(((wait[sc] + pbar / s + rtt_max[k]) > cfg.ttft_slo_s).mean()),
                                     p99_ttft_sim=float(np.quantile(ttft[sc], 0.99))))
        print(f"day {d} done, rows {len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    OUTD.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTD / "latency_check.csv", index=False)
    summ = {}
    for (site, rho), g in df.groupby(["site", "rho"]):
        wts = g.req / g.req.sum()
        summ[f"{site}_{rho:.2f}"] = dict(steps=len(g), late_sim_pct=float(100 * (wts * g.late_sim).sum()),
                                         late_model_pct=float(100 * (wts * g.late_model).sum()),
                                         late_queue_only_pct=float(100 * (wts * g.late_queue_only).sum()),
                                         share_steps_p99_ok=float((g.p99_ttft_sim <= cfg.ttft_slo_s).mean()),
                                         median_p99_ttft=float(g.p99_ttft_sim.median()),
                                         spearman_steps=float(g[["late_sim", "late_model"]].rank().corr().iloc[0, 1]))
    print(json.dumps(summ, indent=1), flush=True)
    (OUTD / "latency_check.json").write_text(json.dumps(dict(rhos=RHOS, sites=SITES, days=DAYS, step_every=STEP_EVERY,
                                                             summary=summ), indent=1))


if __name__ == "__main__":
    main()
