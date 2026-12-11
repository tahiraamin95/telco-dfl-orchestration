"""Practical planner, check P3 (results_v2/): planning-step wall time with 52
windows batched on the GPU, warm-started.

52 validation windows (workload day 4, seed 21: start origins drawn without replacement so that 16
consecutive origins + horizon stay in day 4; PV days from pv_days_val2022 with replacement), chronos_ft
scenarios; each window rolled over 16 consecutive planning origins; n0 of the next step = committed step
t+1 of the previous plan; warm start = previous plan shifted by one step. Step 1 is cold (reported
separately); the criterion uses the 15 warm steps. Before timing: CUDA graphs of all fixed batch
buckets are captured (router.warmup) and one cold + one warm planning run are done untimed. All timed
steps are reported (no exclusions), with GPU memory (PyTorch peak, nvidia-smi total in use, and Windows per-process
dedicated / shared / local / non-local counters for this process, firefox and dwm).
Pass: median warm step <= 20 s. Writes results_v2/step1_p3_runtime.csv / _summary.json.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FC, OUT, val_setup  # noqa: E402
from teleorch.v2.cost import Model  # noqa: E402
from teleorch.v2.practical import PracticalPlanner  # noqa: E402

SPD, STEPS, NWIN, SEED = 96, 16, 52, 21
ROUTER_CAP = 1 << 15                                     # largest routing batch / CUDA-graph bucket
PP_KW = dict(tau=0.03, smooth_kw=dict(iters=80, newton_iters=20, newton_chunk=512), router_kw=dict(max_bucket=ROUTER_CAP))


def smi_used():
    import subprocess
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.strip().splitlines()[0])
    except Exception:
        return -1


PS_MEM = r"""
$c = '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage','\GPU Process Memory(*)\Local Usage','\GPU Process Memory(*)\Non Local Usage','\GPU Adapter Memory(*)\Dedicated Usage','\GPU Adapter Memory(*)\Shared Usage'
(Get-Counter $c).CounterSamples | ForEach-Object { "$($_.Path)`t$($_.InstanceName)`t$($_.CookedValue)" }
"""


def win_gpu_mem(pid):
    """Windows WDDM GPU memory counters (MiB), per process (this python, firefox, dwm) and adapter totals.
    'local' = resident in VRAM, 'non_local' = paged to shared system memory; the per-process 'dedicated'
    counter is the dedicated-segment commitment and need not be resident (e.g. dwm)."""
    import subprocess
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", PS_MEM], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception:
        return {}
    import psutil
    names = {}
    res = {}
    for line in out.splitlines():
        parts = line.split("	")
        if len(parts) != 3:
            continue
        path, inst, val = parts[0].lower(), parts[1], float(parts[2]) / 2**20
        ctr = path.rsplit("\\", 1)[-1].replace(" usage", "").replace(" ", "_")
        if "gpu adapter memory" in path:
            res[f"adapter_{ctr}_mib"] = res.get(f"adapter_{ctr}_mib", 0.0) + val
            continue
        try:
            p = int(inst.split("_")[1])
        except Exception:
            continue
        if p not in names:
            try:
                names[p] = "python_self" if p == pid else psutil.Process(p).name().lower().replace(".exe", "")
            except Exception:
                names[p] = "?"
        nm = names[p]
        if nm in ("python_self", "firefox", "dwm"):
            res[f"{nm}_{ctr}_mib"] = res.get(f"{nm}_{ctr}_mib", 0.0) + val
    return {k: round(v, 1) for k, v in res.items()}


def windows(H):
    do = set(np.load(FC / "demand_origins.npy").tolist())
    days = np.load(FC / "pv_days_val2022.npy")
    rng = np.random.default_rng(SEED)
    ok = [t for t in range(4 * SPD, 5 * SPD) if t + STEPS - 1 + H <= 5 * SPD and all(t + j in do for j in range(STEPS))]
    return rng.choice(ok, NWIN, replace=False), rng.choice(days, NWIN)


def main():
    from teleorch.config import Config
    H = Config().horizon
    t0s, pdays = windows(H)
    T = np.concatenate([t0s + j for j in range(STEPS)])                      # step-major
    P = np.concatenate([pdays * SPD + (t0s + j) % SPD for j in range(STEPS)])
    v = val_setup(t=T, p=P, methods=["chronos_ft"])
    m = Model(v["sys"], "cuda", torch.float32)
    pp = PracticalPlanner(m, **PP_KW)
    N = v["n_inst"]
    get = lambda j: [v[k][N + j * NWIN: N + (j + 1) * NWIN] for k in ("n0", "lb", "D", "PV", "wq", "wp")]
    a0 = get(0)
    pp.router.warmup(pp._tables(a0[4], a0[5]))                               # capture all graph buckets
    xw, _ = pp.plan(*a0)                                                     # untimed cold + warm runs
    pp.plan(*a0, x0=xw.float())
    torch.cuda.reset_peak_memory_stats()
    rows, prev, n0 = [], None, None
    for j in range(STEPS):
        a = get(j)
        if n0 is not None:
            a[0] = n0
        x0 = None if prev is None else torch.cat([prev[:, 1:], prev[:, -1:]], 1)
        pp.stats = {}
        torch.cuda.synchronize()
        t0 = time.time()
        x, f = pp.plan(*a, x0=x0)
        torch.cuda.synchronize()
        wall = time.time() - t0
        rows.append(dict(step=j, warm=prev is not None, wall_s=wall, smi_used_mib=smi_used(),
                         **win_gpu_mem(os.getpid()), **pp.stats))
        print(f"step {j:2d} {'warm' if prev is not None else 'cold'} {wall:6.2f}s  continuous {pp.stats['continuous_s']:.2f}s "
              f"integer+LS {pp.stats['integer_ls_s']:.2f}s  LS iters {pp.stats['ls_iters']} moves {pp.stats['ls_moves']}", flush=True)
        prev, n0 = x.float(), x[:, 0].float()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step1_p3_runtime.csv", index=False)
    w = df[df.warm]
    med = float(w.wall_s.median())
    summ = dict(gpu=torch.cuda.get_device_name(0), router_buckets=list(pp.router.BUCKETS), windows=NWIN, steps=STEPS, settings=PP_KW,
                median_warm_s=med, p95_warm_s=float(w.wall_s.quantile(.95)), max_warm_s=float(w.wall_s.max()),
                cold_s=float(df.wall_s.iloc[0]), passes=bool(med <= 20.0),
                median_continuous_s=float(w.continuous_s.median()), median_integer_ls_s=float(w.integer_ls_s.median()),
                median_ls_iters=float(w.ls_iters.median()),
                torch_peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                torch_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                smi_used_mib_max=int(df.smi_used_mib.max()), smi_used_mib_median=float(df.smi_used_mib.median()),
                win_gpu_mem_mib_max={c: float(df[c].max()) for c in df.columns if c.endswith("_mib") and c != "smi_used_mib"},
                win_gpu_mem_note="Windows counters: local = resident in VRAM, non_local = paged to shared system "
                                 "memory; per-process dedicated = dedicated-segment commitment (not necessarily resident)",
                gpu_total_mib=torch.cuda.get_device_properties(0).total_memory // 2**20,
                all_steps_s=df.wall_s.round(2).tolist(),
                est_deployed_run_h=med * 192 / 3600,
                note="one deployed run = 192 planning steps for 52 windows of one method and site set")
    (OUT / "step1_p3_runtime_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
