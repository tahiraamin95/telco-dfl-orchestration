"""Step 2/3 head training, FAST TRACK. Base = out-of-sample M4 of the fold (results_v2/forecasts/ft/f<fold>/demand_m4.npy, ft/pv_m4.npy);
heads trained on the fold's 2 head days x head PV days; validation = val day x validation PV days.
  prep | m5 all|<t..> | m6 all|<t..> | m5seeds/m6seeds <t> (seed 1) | trainsel (Step 3: pilot trials, seeds 0, 1)

Original (superseded) docstring: Step 2 head training. CPU only: the heads
are tiny and the regret layer is HiGHS in a process pool, so the GPU stays free for the closed-loop jobs.

  prep: pools (training pairs days 0-4 x 2022 training PV days, validation day 5 x 2022 validation days),
                    normalisers (M4 = identity head), validation oracle costs (256 instances, MILP + PP), regret-pool V_or
  m5 <trial>|all: accuracy head, 24 trials (lr x weight decay x beta), 400 steps, checkpoint by validation loss
  m6 <trial>|all: DFL head, 24 trials (lambda x beta x lr), 50 steps, regret on 32 instances per step via the
                    LP-relaxation layer; checkpoints at steps 0, 10..., 50 (selection by validation exact regret:
                    s2_select.py, GPU)
  m5seeds / m6seeds <trial>: the selected configuration with seeds 1 and 2
All runs checkpoint and resume (results_v2/ckpt/s2heads/).
"""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_training_checks as T  # noqa: E402
from common import FC, OUT  # noqa: E402
from s2_eval import FOLD, FT, OUTF, PILOT  # noqa: E402
from s2ft_base import FOLDS  # noqa: E402
from teleorch.config import Config  # noqa: E402
from teleorch.data import load_solar, load_workload  # noqa: E402
from teleorch.dfl import QuantileHead, calibration_t, demand_features, pinball_t, pv_features  # noqa: E402
from teleorch.forecast import QL, SPD  # noqa: E402
from teleorch.system import system_from_workload  # noqa: E402
from teleorch.v2.instances import Instances, deployed_uniforms, scenarios  # noqa: E402

if __import__("os").environ.get("S2_CPU_PRIORITY") == "below" and sys.platform == "win32":   # parallel runs yield
    import ctypes                                                     # the CPU to the GPU jobs / MILP oracle; worker
    _k = ctypes.windll.kernel32                                       # processes inherit it (tested)
    _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    assert _k.SetPriorityClass(_k.GetCurrentProcess(), 0x4000), "SetPriorityClass failed"
torch.set_num_threads(4)
T.WORKERS = 10          # layer throughput is flat from 8 workers (0.17/s, ); free cores for the GPU planner
DT = torch.float64
CK = OUT / "ckpt" / "s2ft" / f"f{FOLD}"
FC2 = OUT / "forecasts"
M5_GRID = list(itertools.product((3e-4, 1e-3), (0.0, 1e-3), (0.0, 0.1)))      # lr, wd, beta (fast track: 8 trials)
M6_GRID = list(itertools.product((0.5, 0.9), (0.0, 0.1), (3e-4, 1e-3)))       # lambda, beta, lr (fast track: 8 trials)
SEEDS = (0, 1)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------- data
class Data:
    def __init__(self):
        cfg = self.cfg = Config()
        wl = load_workload(cfg)
        self.sys = system_from_workload(cfg, wl)
        self.D, self.R, self.Wp = wl.D.to_numpy(), wl.R.to_numpy(), wl.Wpre.to_numpy()
        sol = load_solar(cfg)
        self.pvidx, self.pv = sol["pv"].index, sol["pv"].to_numpy()
        self.do, self.po = np.load(FC / "demand_origins.npy"), np.load(FC / "pv_origins.npy")
        self.dpos = {int(o): i for i, o in enumerate(self.do)}
        self.ppos = {int(o): i for i, o in enumerate(self.po)}
        self.qD, self.qP = np.load(FT / f"f{FOLD}" / "demand_m4.npy"), np.load(FT / "pv_m4.npy", mmap_mode="r")
        self.H, self.K = cfg.horizon, self.sys.K
        self.U = deployed_uniforms(np.load(FC / "copula_corr.npy"), cfg.n_scenarios, self.K, "cpu", DT)
        self.kwp = torch.as_tensor(self.sys.pv_kwp, dtype=DT)

    def origins(self, days):
        """demand origins whose whole horizon lies inside the given workload days"""
        o = self.do
        return o[np.isin(o // SPD, days) & np.isin((o + self.H - 1) // SPD, days) & (o >= 1)]

    def pairs(self, days, pv_days, per_origin, seed):
        o = self.origins(days)
        rng = np.random.default_rng(seed)
        t = np.repeat(o, per_origin)
        p = rng.choice(pv_days, len(t)) * SPD + t % SPD
        return t, p

    def batch(self, t, p):
        H, K = self.H, self.K
        qD = torch.as_tensor(self.qD[[self.dpos[int(x)] for x in t]], dtype=DT)
        qP = np.zeros((len(p), K, H, len(QL)), np.float32)
        for i, x in enumerate(p):
            j = self.ppos.get(int(x))
            if j is not None:
                qP[i] = self.qP[j]
        yD = torch.as_tensor(np.stack([self.D[t + h] for h in range(H)], 1), dtype=DT)
        yP = torch.as_tensor(np.stack([self.pv[p + h] for h in range(H)], 2), dtype=DT)       # (N, K, H)
        return dict(qD=qD, qP=torch.as_tensor(qP, dtype=DT), yD=yD, yP=yP,
                    D_last=torch.as_tensor(self.D[t - 1], dtype=DT),
                    tod=torch.as_tensor((t[:, None] + np.arange(H)) % SPD, dtype=DT),
                    doy=torch.as_tensor(self.pvidx.day_of_year.to_numpy()[p].astype(float), dtype=DT))

    def instances(self, t, p):
        return Instances(self.sys, self.D, self.R, self.Wp, self.pv, t, p, device="cpu", dtype=DT)


def new_heads(K, seed):
    torch.manual_seed(seed)
    return QuantileHead(6).to(DT), QuantileHead(7 + K).to(DT)


def apply_heads(hD, hP, bt, H):
    qD, qP = bt["qD"], bt["qP"]
    if hD is not None:
        qD = torch.clamp(hD(qD, demand_features(qD, bt["D_last"], bt["tod"], H), qD[..., 10].clamp(min=1e-3)), min=0.0)
    if hP is not None:
        dark = (bt["qP"][..., -1] <= 1e-6).unsqueeze(-1)
        q2 = torch.clamp(hP(bt["qP"], pv_features(bt["qP"], bt["tod"], bt["doy"]), torch.ones_like(bt["qP"][..., 0])), min=0.0)
        qP = torch.where(dark, torch.zeros_like(q2), q2)
    return qD, qP


def forecast_terms(qD, qP, bt):
    day = bt["qP"][..., -1] > 1e-6
    pin_D = pinball_t(qD, bt["yD"])
    pin_P = pinball_t(qP[day], bt["yP"][day]) if day.any() else qD.sum() * 0
    cal = calibration_t(qD / 20.0, bt["yD"] / 20.0, 0.02) + (calibration_t(qP[day], bt["yP"][day], 0.01) if day.any() else 0)
    return dict(pin_D=pin_D, pin_P=pin_P, cal=cal)


def fc_loss(o, norm, beta):
    return 0.5 * (o["pin_D"] / norm["pin_D"] + o["pin_P"] / norm["pin_P"]) + beta * o["cal"] / norm["cal"]


def sub(bt, idx):
    return {k: v[idx] for k, v in bt.items()}


# ---------------------------------------------------------------------- prep
def prep():
    d = Data()
    cfg = d.cfg
    f = FOLDS[FOLD]
    tr22, va22 = np.load(FT / "pv_days_heads.npy"), np.load(FT / "pv_days_val.npy")
    t_tr, p_tr = d.pairs(f["heads"], tr22, 8, 101)
    t_va, p_va = d.pairs([f["val"]], va22, 8, 102)
    rng = np.random.default_rng(12)
    dva = d.origins([f["val"]])
    t_vx = rng.choice(dva, 256)
    p_vx = rng.choice(va22, 256) * SPD + t_vx % SPD
    rp = np.random.default_rng(13).choice(len(t_tr), min(1024, len(t_tr)), replace=False)
    pools = dict(t_tr=t_tr, p_tr=p_tr, t_va=t_va, p_va=p_va, t_vx=t_vx, p_vx=p_vx, reg=rp)
    CK.mkdir(parents=True, exist_ok=True)
    (CK / "pools.pkl").write_bytes(pickle.dumps(pools))
    log(f"fold {FOLD}: pools: train {len(t_tr)} (head days {f['heads']}), val loss {len(t_va)} (day {f['val']}), "
        f"val exact 256, regret pool {len(rp)}")
    va = d.batch(t_va, p_va)
    with torch.no_grad():
        o = forecast_terms(va["qD"], va["qP"], va)
    norm = {k: float(v) for k, v in o.items()}
    # validation oracle costs (exact; MILP + PP oracle plan) and regret-pool relaxed oracle
    T.CK = CK / "layer"
    inst = d.instances(t_vx, p_vx)
    c_or, _, orc = T.oracle_and_vor(_cuda_inst(inst), "vx", r1_seed=0)      # oracle MIP start: R1 planner
    np.save(CK / "vx_c_or.npy", c_or)
    T._W.pop("pp", None)                                                # free the GPU (one GPU job at a time; no spill)
    torch.cuda.empty_cache()
    insr = d.instances(t_tr[rp], p_tr[rp])
    vor = T.pmap(T.w_vor, T.inst_items(insr, [(j, f"reg_{j:04d}") for j in range(len(rp))]), "reg_vor")
    (CK / "reg_vor.pkl").write_bytes(pickle.dumps([dict(V_or=v["V_or"], x_or=v["x_or"]) for v in vor]))
    # regret normaliser: M4 relaxed regret on the first 64 pool instances
    bt = d.batch(t_tr[rp[:64]], p_tr[rp[:64]])
    D_s, PV_s = scenarios(bt["qD"], bt["qP"], d.U, d.kwp)
    items = T.inst_items(d.instances(t_tr[rp[:64]], p_tr[rp[:64]]), [(j, f"rn_{j:04d}") for j in range(64)], D_s, PV_s,
                         extra=lambda j: dict(V_or=vor[j]["V_or"], x_or=vor[j]["x_or"], grad=False))
    r = np.array([x["regret"] for x in T.pmap(T.w_relaxed, items, "reg_norm")])
    norm["regret"] = float(np.mean(r))
    (CK / "norm.json").write_text(json.dumps(norm, indent=1))
    log("norm", norm, f"MILP oracle better on {np.mean([o['c_or_milp'] < o['c_or_pp'] for o in orc]):.2f}")


def _cuda_inst(inst):
    """oracle_and_vor plans the PP oracle on the GPU: a cuda float32 view of the instances."""
    new = object.__new__(Instances)
    new.__dict__.update(inst.__dict__)
    for k in ("D", "wq", "wp", "PV", "n0", "lb"):
        setattr(new, k, getattr(inst, k).to("cuda", torch.float32))
    new.dev, new.dt = "cuda", torch.float32
    return new


# ---------------------------------------------------------------------- M5
def run_m5(trial, seed=0):
    lr, wd, beta = M5_GRID[trial]
    name = f"m5_t{trial:02d}_s{seed}"
    out = CK / name
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    d, pools, norm = Data(), pickle.loads((CK / "pools.pkl").read_bytes()), json.loads((CK / "norm.json").read_text())
    tr, va = d.batch(pools["t_tr"], pools["p_tr"]), d.batch(pools["t_va"], pools["p_va"])
    hD, hP = new_heads(d.K, seed)
    opt = torch.optim.Adam(list(hD.parameters()) + list(hP.parameters()), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(1000 + seed)
    best, hist = (np.inf, None, -1), []
    for step in range(401):
        if step % 25 == 0:
            with torch.no_grad():
                v = forecast_terms(*apply_heads(hD, hP, va, d.H), va)
            vl = float(fc_loss(v, norm, beta))
            hist.append(dict(step=step, val_loss=vl, **{k: float(x) for k, x in v.items()}))
            if vl < best[0]:
                best = (vl, {"hD": {k: x.clone() for k, x in hD.state_dict().items()},
                             "hP": {k: x.clone() for k, x in hP.state_dict().items()}}, step)
        if step == 400:
            break
        bt = sub(tr, torch.as_tensor(rng.choice(len(pools["t_tr"]), 512, replace=False)))
        loss = fc_loss(forecast_terms(*apply_heads(hD, hP, bt, d.H), bt), norm, beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(hD.parameters()) + list(hP.parameters()), 1.0)
        opt.step()
    torch.save(best[1], out / "best.pt")
    (out / "done.json").write_text(json.dumps(dict(trial=trial, seed=seed, lr=lr, wd=wd, beta=beta, best_val_loss=best[0],
                                                   best_step=best[2], hist=hist), indent=1))
    log(f"{name}: best val loss {best[0]:.4f} at step {best[2]}")


# ---------------------------------------------------------------------- M6
def run_m6(trial, seed=0, steps=50, rb=24, every=10):
    lam, beta, lr = M6_GRID[trial]
    name = f"m6_t{trial:02d}_s{seed}"
    out = CK / name
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    d, pools, norm = Data(), pickle.loads((CK / "pools.pkl").read_bytes()), json.loads((CK / "norm.json").read_text())
    vor = pickle.loads((CK / "reg_vor.pkl").read_bytes())
    tr = d.batch(pools["t_tr"], pools["p_tr"])
    rp = pools["reg"]
    hD, hP = new_heads(d.K, seed)
    params = list(hD.parameters()) + list(hP.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(2000 + seed)
    hist, start = [], 0
    done = sorted(out.glob("step*.pt"))
    if done:                                                            # resume from the last checkpoint
        ck = torch.load(done[-1])
        hD.load_state_dict(ck["hD"]), hP.load_state_dict(ck["hP"]), opt.load_state_dict(ck["opt"])
        rng.bit_generator.state, hist, start = ck["rng"], ck["hist"], ck["step"]
    for step in range(start, steps + 1):
        if step % every == 0 and not (out / f"step{step:03d}.pt").exists():
            torch.save(dict(hD=hD.state_dict(), hP=hP.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state,
                            hist=hist, step=step), out / f"step{step:03d}.pt")
        if step == steps:
            break
        t1 = time.time()
        bt = sub(tr, torch.as_tensor(rng.choice(len(pools["t_tr"]), 512, replace=False)))
        o = forecast_terms(*apply_heads(hD, hP, bt, d.H), bt)
        loss = (1 - lam) * fc_loss(o, norm, 0.0) + beta * o["cal"] / norm["cal"]
        ri = rng.choice(len(rp), rb, replace=False)
        idx = rp[ri]
        br = d.batch(pools["t_tr"][idx], pools["p_tr"][idx])
        qD, qP = apply_heads(hD, hP, br, d.H)
        D_s, PV_s = scenarios(qD, qP, d.U, d.kwp)
        items = T.inst_items(d.instances(pools["t_tr"][idx], pools["p_tr"][idx]), [(j, f"k{j}") for j in range(rb)],
                             D_s.detach(), PV_s.detach(), extra=lambda j: dict(V_or=vor[ri[j]]["V_or"], x_or=vor[ri[j]]["x_or"]))
        res = T.pmap_nock(T.w_relaxed, items)
        gD = torch.as_tensor(np.stack([r["gD"] for r in res]), dtype=DT)
        gP = torch.as_tensor(np.stack([r["gP"] for r in res]), dtype=DT)
        reg = float(np.mean([r["regret"] for r in res]))
        sur = ((D_s * gD).sum() + (PV_s * gP).sum()) / rb                 # d(mean relaxed regret)
        loss = loss + lam * sur / norm["regret"]
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        hist.append(dict(step=step, relaxed_regret=reg, pin_D=float(o["pin_D"]), pin_P=float(o["pin_P"]), cal=float(o["cal"]),
                         grad_norm=gn, s=time.time() - t1, ipm_fallbacks=int(sum(r["ipm_fallbacks"] for r in res))))
        log(f"{name} step {step}: relaxed regret {reg:.3f} pinD {float(o['pin_D']):.4f} |g| {gn:.3f} ({time.time() - t1:.0f}s)")
    (out / "done.json").write_text(json.dumps(dict(trial=trial, seed=seed, lam=lam, beta=beta, lr=lr, hist=hist), indent=1))


# ---------------------------------------------------------------------- M5m
def run_m5m(trial, seed=0, steps=50, rb=24, every=10):
    """Matched accuracy head: the M5 loss and grid with M6's budget and data stream. Each step draws exactly what
    run_m6 draws (same generator, same order): 512 forecast-loss instances + rb regret-pool instances; the forecast
    loss is taken on all 512 + rb. Checkpoints at steps 0, every..., steps (selection by exact regret, s2_select)."""
    lr, wd, beta = M5_GRID[trial]
    name = f"m5m_t{trial:02d}_s{seed}"
    out = CK / name
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    d, pools, norm = Data(), pickle.loads((CK / "pools.pkl").read_bytes()), json.loads((CK / "norm.json").read_text())
    tr = d.batch(pools["t_tr"], pools["p_tr"])
    rp = pools["reg"]
    hD, hP = new_heads(d.K, seed)
    params = list(hD.parameters()) + list(hP.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    rng = np.random.default_rng(2000 + seed)
    hist = []
    for step in range(steps + 1):
        if step % every == 0:
            torch.save(dict(hD=hD.state_dict(), hP=hP.state_dict(), step=step), out / f"step{step:03d}.pt")
        if step == steps:
            break
        bt = sub(tr, torch.as_tensor(rng.choice(len(pools["t_tr"]), 512, replace=False)))
        idx = rp[rng.choice(len(rp), rb, replace=False)]
        br = d.batch(pools["t_tr"][idx], pools["p_tr"][idx])
        both = {k: torch.cat([bt[k], br[k]], 0) for k in bt}
        o = forecast_terms(*apply_heads(hD, hP, both, d.H), both)
        loss = fc_loss(o, norm, beta)
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        hist.append(dict(step=step, loss=float(loss), pin_D=float(o["pin_D"]), pin_P=float(o["pin_P"]), cal=float(o["cal"]),
                         grad_norm=gn))
    (out / "done.json").write_text(json.dumps(dict(trial=trial, seed=seed, lr=lr, wd=wd, beta=beta, steps=steps, rb=rb,
                                                   hist=hist), indent=1))
    log(f"{name}: done, last loss {hist[-1]['loss']:.4f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "m5m":                                                # m5m <trials t,t|all> <seeds s,s>
        trials = range(8) if sys.argv[2] == "all" else [int(x) for x in sys.argv[2].split(",")]
        for s in [int(x) for x in sys.argv[3].split(",")]:
            for tr_ in trials:
                run_m5m(tr_, seed=s)
        sys.exit(0)
    log(f"fold {FOLD}: {' '.join(sys.argv[1:])}")
    if cmd == "prep":
        if not (CK / "norm.json").exists():
            prep()
    elif cmd in ("m5", "m6"):
        fn = run_m5 if cmd == "m5" else run_m6
        trials = range(8) if sys.argv[2] == "all" else [int(x) for x in sys.argv[2].split(",")]
        for tr_ in trials:
            fn(tr_)
    elif cmd in ("m5seeds", "m6seeds"):
        fn = run_m5 if cmd == "m5seeds" else run_m6
        for s in SEEDS[1:]:
            for tr_ in sorted({int(x) for x in sys.argv[2].split(",")}):
                fn(tr_, seed=s)
    elif cmd == "one":                                              # one run (parallel trainsel units)
        (run_m5 if sys.argv[2] == "m5" else run_m6)(int(sys.argv[3]), seed=int(sys.argv[4]))
    elif cmd == "trainsel":                                         # Step 3: pilot hyperparameters, no re-tuning
        sel = json.loads((PILOT / "head_selection.json").read_text())
        for s in SEEDS:
            run_m5(sel["m5_trial"], seed=s)
        for s in SEEDS:
            for tr_ in sorted({sel["m6_trial"], sel["m7_trial"]}):
                run_m6(tr_, seed=s)
