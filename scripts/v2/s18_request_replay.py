"""(post hoc, review 11 Dec): request-level re-scoring of logged closed-loop decisions.

The decisions of a lane do not depend on the latency model, so a rerun with S2_LOG_SITES=1 (s2_run.py --sites) gives the
same trajectories plus, per step, the replica counts n_k, the routed loads L_k (work units / s, backlog included) and the
fresh share of served work. Here every real request of the test day (Azure code + conv traces, real arrival times and
token counts) is replayed through a first-come-first-served queue at the site it is routed to:
  * a request is served in its step with probability (sum_k L_k * fresh share) / D_t; otherwise it counts as late
    (unserved work is late in the model too);
  * a served request goes to site k with probability L_k / sum_k L_k;
  * backlog work carried into the step occupies replicas: requests are drawn from the same step until their work
    reaches the logged backlog share of the load; they get uniform arrival times in the step and are not scored;
  * replicas follow n_k step by step (added replicas are free at the step start; removed replicas are the earliest
    free ones, which finish their current request);
  * TTFT = wait + own prefill / speed + largest round trip into the site; on time if TTFT <= 1.5 s.
Random numbers are fixed per request and per day (common random numbers across lanes).
Caveats: the queue starts empty at 00:00; requests are not re-routed between sites inside a step.

  python s18_request_replay.py prep # per-day request caches
  python s18_request_replay.py replay # all *_sites lanes of folds 6, 4, 2 -> results_v2/paper/checks/request_replay_lanes.csv
  python s18_request_replay.py analyze # comparisons -> results_v2/paper/checks/request_replay.json
"""
import heapq
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from teleorch.config import Config  # noqa: E402

RAW = ROOT / "data" / "raw" / "azure"
CACHE = ROOT / "results_v2" / "cache" / "requests"
OUTD = ROOT / "results_v2" / "paper" / "checks"
FOLDS = (6, 4, 2)
SPD, DT = 96, 900.0
START = {"code": pd.Timestamp("2024-05-10", tz="UTC"), "conv": pd.Timestamp("2024-05-12", tz="UTC")}
LANE = ["method", "fc", "margin", "seed", "window"]
K = 5


# ---------------------------------------------------------------------- cache
def prep():
    cfg = Config()
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = {d: [] for d in FOLDS}
    for svc in ("code", "conv"):
        x = pd.read_csv(RAW / f"AzureLLMInferenceTrace_{svc}_1week.csv", engine="pyarrow")
        rel = (pd.to_datetime(x.TIMESTAMP, utc=True, format="ISO8601") - START[svc]).dt.total_seconds().to_numpy()
        day = (rel // 86400).astype(int)
        pre = x.ContextTokens.to_numpy() / cfg.ref_prefill_tps
        work = pre + x.GeneratedTokens.to_numpy() / cfg.ref_decode_tps
        for d in FOLDS:
            m = day == d
            parts[d].append(np.stack([rel[m] - d * 86400, work[m], pre[m]], 1))
        print(f"loaded {svc}: {len(x):,}", flush=True)
    for d in FOLDS:
        a = np.concatenate(parts[d])
        a = a[np.argsort(a[:, 0], kind="stable")]
        rng = np.random.default_rng(1800 + d)
        u = rng.random((len(a), 2))                                   # u_serve, u_site
        step = np.minimum((a[:, 0] // DT).astype(np.int64), SPD - 1)
        # backlog pool: per step, a fixed random order of the step's requests and fixed uniform arrival offsets
        perm = np.empty(len(a), np.int64)
        off = rng.random(len(a)) * DT
        lo = np.searchsorted(step, np.arange(SPD + 1))
        for s in range(SPD):
            perm[lo[s]:lo[s + 1]] = lo[s] + rng.permutation(lo[s + 1] - lo[s])
        np.savez(CACHE / f"day{d}.npz", t=a[:, 0], work=a[:, 1], pre=a[:, 2], u=u, step=step, lo=lo, perm=perm, off=off)
        print(f"day {d}: {len(a):,} requests", flush=True)


# ---------------------------------------------------------------------- replay one lane
_C = {}


def _day(d):
    if d not in _C:
        _C.clear()
        _C[d] = dict(np.load(CACHE / f"day{d}.npz"))
    return _C[d]


def sim_site(arr, svc, sstep, nk, ttft_add, scored, slo, work):
    """FCFS with a step-varying replica count. arr sorted. Returns (scored requests on time, their work)."""
    free = [0.0] * int(nk[0])
    heapq.heapify(free)
    cur, ok, okw = 0, 0, 0.0
    for a, s, st, ta, sc, w in zip(arr, svc, sstep, ttft_add, scored, work):
        while cur < st:
            cur += 1
            dn = int(nk[cur]) - len(free)
            if dn > 0:
                t0 = cur * DT
                for _ in range(dn):
                    heapq.heappush(free, t0)
            elif dn < 0:
                for _ in range(-dn):
                    heapq.heappop(free)
        f = heapq.heappop(free)
        b = a if a > f else f
        heapq.heappush(free, b + s)
        if sc and (b - a) + ta <= slo:
            ok += 1
            okw += w
    return ok, okw


def replay_lane(job):
    d, n, L, ff, D, speed, rtt, slo = job["day"], job["n"], job["L"], job["ff"], job["D"], job["speed"], job["rtt"], job["slo"]
    c = _day(d)
    t, work, pre, u, step, lo, perm, off = c["t"], c["work"], c["pre"], c["u"], c["step"], c["lo"], c["perm"], c["off"]
    Ls = L.sum(1)
    p_serve = np.where(D > 0, np.minimum(1.0, Ls * ff / np.maximum(D, 1e-12)), 0.0)
    share = np.where(Ls[:, None] > 0, L / np.maximum(Ls, 1e-12)[:, None], 1.0 / K)
    cum = np.cumsum(share, 1)
    served = u[:, 0] < p_serve[step]
    site = (u[:, 1][:, None] > cum[step][:, :-1]).sum(1)
    # backlog requests (not scored)
    bi, bt = [], []
    for s in range(SPD):
        bw = Ls[s] * (1.0 - ff[s]) * DT
        if bw <= 1e-9:
            continue
        idx = perm[lo[s]:lo[s + 1]]
        cw = np.cumsum(work[idx])
        m = int(np.searchsorted(cw, bw)) + 1
        reps = 1
        if m > len(idx):                                              # backlog larger than the step's work: repeat
            reps = int(np.ceil(bw / max(cw[-1], 1e-12)))
            m = len(idx)
        for r in range(reps):
            bi.append(idx[:m])
            bt.append(s * DT + ((off[idx[:m]] + r * 0.37 * DT) % DT))
    bi = np.concatenate(bi) if bi else np.zeros(0, np.int64)
    bt = np.concatenate(bt) if bt else np.zeros(0)
    bsite = (u[bi, 1][:, None] > cum[step[bi]][:, :-1]).sum(1)
    ok, floor, okw = 0, 0, 0.0
    per_site = []
    for k in range(K):
        r = served & (site == k)
        bk = bsite == k
        arr = np.concatenate([t[r], bt[bk]])
        w = np.concatenate([work[r], work[bi[bk]]])
        pr = np.concatenate([pre[r], pre[bi[bk]]])
        sc = np.concatenate([np.ones(r.sum(), bool), np.zeros(bk.sum(), bool)])
        o = np.argsort(arr, kind="stable")
        arr, w, pr, sc = arr[o], w[o], pr[o], sc[o]
        st = np.minimum((arr // DT).astype(np.int64), SPD - 1)
        okk, okwk = sim_site(arr.tolist(), (w / speed[k]).tolist(), st.tolist(), n[:, k],
                             (pr / speed[k] + rtt[k]).tolist(), sc.tolist(), slo, w.tolist())
        ok += okk
        okw += okwk
        floor += int((sc & ((pr / speed[k] + rtt[k]) > slo)).sum())       # late even with zero wait
        per_site.append(int(okk))
    return dict(req_rl=int(len(t)), ontime_rl=int(ok), work_rl=float(work.sum()), ontime_work_rl=float(okw), unserved_rl=int((~served).sum()),
                backlog_req=int(len(bi)), prefill_floor_rl=floor, **{f"ontime_k{k}": per_site[k] for k in range(K)})


def replay():
    from teleorch.data import load_workload
    from teleorch.system import system_from_workload
    cfg = Config()
    wl = load_workload(cfg)
    sysm = system_from_workload(cfg, wl)
    speed = np.asarray(sysm.speed, float)
    rtt = sysm.rtt_ms.max(0) / 1000.0
    Dall = wl.D.to_numpy()
    jobs, meta = [], []
    for f in FOLDS:
        p = ROOT / "results_v2" / "ft" / f"f{f}" / "closed_loop_test_sites_steps.parquet"
        s = pd.read_parquet(p)
        s["fc"] = s["fc"].astype(str)
        for key, g in s.groupby(LANE, sort=False):
            g = g.sort_values("t")
            assert len(g) == SPD and int(g.t.iloc[0]) == f * SPD, (f, key, len(g))
            tt = g.t.to_numpy()
            jobs.append(dict(day=f, n=np.rint(g[[f"n{k}" for k in range(K)]].to_numpy()).astype(int),
                             L=g[[f"L{k}" for k in range(K)]].to_numpy(), ff=g.ffresh.to_numpy(), D=Dall[tt],
                             speed=speed, rtt=rtt, slo=cfg.ttft_slo_s))
            meta.append(dict(fold=f, **dict(zip(LANE, key)), requests=g.requests.sum(), compliant=g.compliant.sum(),
                             energy_kwh=g.energy_kwh.sum(), viol_work=g.viol_work.sum(), cost=g.cost.sum()))
        print(f"fold {f}: {sum(m['fold'] == f for m in meta)} lanes", flush=True)
    # sort jobs by day so each worker keeps one day cache
    order = sorted(range(len(jobs)), key=lambda i: jobs[i]["day"])
    res = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("S18_WORKERS", "20"))) as ex:
        for j, (i, r) in enumerate(zip(order, ex.map(replay_lane, [jobs[i] for i in order], chunksize=2))):
            res[i] = r
            if (j + 1) % 20 == 0:
                print(f"{j + 1}/{len(jobs)} lanes", flush=True)
    df = pd.DataFrame([{**m, **r} for m, r in zip(meta, res)])
    OUTD.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTD / "request_replay_lanes.csv", index=False)
    print(df.groupby(["fold", "method", "margin"])[["compliant", "requests", "ontime_rl", "req_rl"]].sum()
          .assign(model=lambda x: 100 * x.compliant / x.requests, replay=lambda x: 100 * x.ontime_rl / x.req_rl)
          [["model", "replay"]].round(3).to_string(), flush=True)


# ---------------------------------------------------------------------- analysis
def analyze(B=10000):
    df = pd.read_csv(OUTD / "request_replay_lanes.csv")
    rng = np.random.default_rng(18)
    out = {"per_point": {}, "compare": {}, "calibration": {}}
    df["late_model"] = 100 * (1 - df.compliant / df.requests)
    df["late_rl"] = 100 * (1 - df.ontime_rl / df.req_rl)
    out["calibration"] = dict(spearman_lanes=float(df[["late_model", "late_rl"]].rank().corr().iloc[0, 1]),
                              mean_late_model_pct=float(df.late_model.mean()), mean_late_rl_pct=float(df.late_rl.mean()))
    pts = {}                      # (fold, method) -> list over margins of per-window arrays
    for (f, mth, mg), g in df.groupby(["fold", "method", "margin"]):
        g = g.sort_values("window")
        pts.setdefault((f, mth), []).append((mg, g.ontime_rl.to_numpy(float), g.req_rl.to_numpy(float),
                                             g.energy_kwh.to_numpy(float), g.compliant.to_numpy(float),
                                             g.requests.to_numpy(float)))
        out["per_point"][f"f{f}_{mth}_{mg:+.3f}"] = dict(
            replay_comp_pct=float(100 * g.ontime_rl.sum() / g.req_rl.sum()),
            model_comp_pct=float(100 * g.compliant.sum() / g.requests.sum()),
            e_per_1000_ontime_replay=float(1000 * g.energy_kwh.sum() / g.ontime_rl.sum()),
            e_per_1000_model=float(1000 * g.energy_kwh.sum() / g.compliant.sum()),
            unserved_pct=float(100 * g.unserved_rl.sum() / g.req_rl.sum()),
            ontime_work_pct=float(100 * g.ontime_work_rl.sum() / g.work_rl.sum()),
            e_per_1000_ontime_work=float(1000 * g.energy_kwh.sum() / g.ontime_work_rl.sum()),
            prefill_floor_pct=float(100 * g.prefill_floor_rl.sum() / g.req_rl.sum()))
    nwin = {f: len(pts[(f, "M6")][0][1]) for f in FOLDS}

    def stat(Wd, f, mth):
        """Wd: dict fold -> (B, nwin) weights (zeros for folds not drawn). -> (B, M) comp, (B, M) energy per 1000."""
        c, e = [], []
        for mg, ok, rq, en, *_ in pts[(f, mth)]:
            w = Wd
            c.append(100 * (w @ ok) / (w @ rq))
            e.append(1000 * (w @ en) / (w @ ok))
        return np.stack(c, 1), np.stack(e, 1)

    def pooled_stat(Wd, mth):
        c, e = 0, 0
        num_ok, num_rq, num_en = None, None, None
        for f in FOLDS:
            arrs = pts[(f, mth)]
            ok = np.stack([Wd[f] @ a[1] for a in arrs], 1)
            rq = np.stack([Wd[f] @ a[2] for a in arrs], 1)
            en = np.stack([Wd[f] @ a[3] for a in arrs], 1)
            num_ok = ok if num_ok is None else num_ok + ok
            num_rq = rq if num_rq is None else num_rq + rq
            num_en = en if num_en is None else num_en + en
        return 100 * num_ok / num_rq, 1000 * num_en / num_ok

    def interp_rows(c, e, level):
        r = np.full(c.shape[0], np.nan)
        for b in range(c.shape[0]):
            o = np.argsort(c[b])
            if c[b][o][0] <= level <= c[b][o][-1]:
                r[b] = np.interp(level, c[b][o], e[b][o])
        return r

    # bootstrap weights: row 0 = point estimate
    Wf = {}
    for f in FOLDS:
        Wf[f] = np.vstack([np.ones(nwin[f]), rng.multinomial(nwin[f], np.ones(nwin[f]) / nwin[f], size=B)]).astype(float)
    dsel = np.vstack([np.ones(3, int), rng.multinomial(3, np.ones(3) / 3, size=B)])     # pooled: days, then windows
    Wp = {f: Wf[f] * dsel[:, [i]] for i, f in enumerate(FOLDS)}
    pairs = [("M6", "M5"), ("M6", "M5m"), ("M6", "M4"), ("M5", "M4"), ("M4", "M0")]
    for scope in ("f6", "f4", "f2", "pooled"):
        if scope == "pooled":
            S = {m: pooled_stat(Wp, m) for m in ("M0", "M4", "M5", "M6", "M5m")}
        else:
            f = int(scope[1])
            S = {m: stat(Wf[f], f, m) for m in ("M0", "M4", "M5", "M6", "M5m")}
        for a, b in pairs:
            ca, ea = S[a]
            cb, eb = S[b]
            if a == "M4" and b == "M0":
                # tuned operating points: each margin of M4 vs the single M0 point, energy and compliance
                for j, mg in enumerate(sorted({p[0] for p in pts[(6, 'M4')]})):
                    de = 100 * (ea[:, j] / eb[:, 0] - 1)
                    dc = ca[:, j] - cb[:, 0]
                    out["compare"][f"{scope}_M4{mg:+.3f}_vs_M0"] = dict(
                        dE_pct=float(de[0]), dE_ci=[float(x) for x in np.nanquantile(de[1:], [0.025, 0.975])],
                        dComp_pp=float(dc[0]), dComp_ci=[float(x) for x in np.nanquantile(dc[1:], [0.025, 0.975])])
                continue
            lo_ = max(ca[0].min(), cb[0].min())
            hi_ = min(ca[0].max(), cb[0].max())
            rec = dict(range_a=[float(ca[0].min()), float(ca[0].max())], range_b=[float(cb[0].min()), float(cb[0].max())])
            if lo_ <= hi_:
                lev = 0.5 * (lo_ + hi_)
                ra, rb = interp_rows(ca, ea, lev), interp_rows(cb, eb, lev)
                de = 100 * (ra / rb - 1)
                ok = np.isfinite(de[1:])
                rec.update(level=float(lev), dE_pct=float(de[0]),
                           dE_ci=[float(x) for x in np.nanquantile(de[1:], [0.025, 0.975])] if ok.any() else None,
                           p_pos=float(np.mean(de[1:][ok] > 0)) if ok.any() else None, bracketed_share=float(ok.mean()))
            # equal margin
            ma = sorted({p[0] for p in pts[(6, a)]})
            mb = sorted({p[0] for p in pts[(6, b)]})
            for mg in sorted(set(ma) & set(mb)):
                ia, ib = ma.index(mg), mb.index(mg)
                de = 100 * (ea[:, ia] / eb[:, ib] - 1)
                dc = ca[:, ia] - cb[:, ib]
                rec[f"margin{mg:+.3f}"] = dict(dE_pct=float(de[0]),
                                               dE_ci=[float(x) for x in np.nanquantile(de[1:], [0.025, 0.975])],
                                               dComp_pp=float(dc[0]),
                                               dComp_ci=[float(x) for x in np.nanquantile(dc[1:], [0.025, 0.975])])
            out["compare"][f"{scope}_{a}_vs_{b}"] = rec
    (OUTD / "request_replay.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["calibration"], indent=1))
    for k, v in out["compare"].items():
        print(k, {kk: vv for kk, vv in v.items() if not kk.startswith("range")})


if __name__ == "__main__":
    {"prep": prep, "replay": replay, "analyze": analyze}[sys.argv[1]]()
