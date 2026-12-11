"""Step 1.2: training-layer checks B2, C, C2, D.

Layer: teleorch/v2/relaxed.py (LP relaxation, exact basis sensitivity, central subgradient of the realised
cost). Exact regret = exact realised cost of the PRACTICAL-PLANNER (PP) integer plan minus the oracle cost
(min of the oracle MILP plan and the PP plan on the realised inputs, both scored exactly).
CPU parts run in a process pool (1 HiGHS thread each); PP plans on the GPU. Resumable (results_v2/ckpt/s1tc).
Usage: s1_training_checks.py b2 | c screen | c final | c2 | d
"""
import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT  # noqa: E402

WORKERS = 22
CK = OUT / "ckpt" / "s1tc"
EPS = (1.0, 0.3, 0.1)
T0 = time.time()
_W = {}
SMOKE = {}                                   # test overrides only (n_inst, n_dir, n_draws); empty in real runs
# fallback: softplus SLO temperature of the training
# layer. T None = hard SLO (default). tag prefixes the checkpoints of layer-dependent steps, suf the output files.
ST = dict(T=None, tag="", suf="")
SEL = OUT / "step1_softplus_selection.json"


def tt(tag):
    return ST["tag"] + tag


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# ---------------------------------------------------------------------- worker side (numpy, HiGHS)
def _init():
    warnings.filterwarnings("ignore")
    from teleorch.config import Config
    from teleorch.data import load_workload
    from teleorch.system import system_from_workload
    from teleorch.v2.milp import Net, Planner
    from teleorch.v2.relaxed import RelaxedLayer
    cfg = Config()
    sysm = system_from_workload(cfg, load_workload(cfg))
    _W.update(sys=sysm, net=Net.pooled(sysm), Planner=Planner, L0=RelaxedLayer(sysm), L1=None, RL=RelaxedLayer)


def _exact(n0, x, D, PV, wq, wp):
    """Exact realised cost of an integer plan x (H-1, K) (routing LP with the plan fixed, cuts to tol)."""
    full = np.concatenate([np.asarray(n0)[None], np.asarray(x)], 0)
    pl = _W["Planner"](_W["sys"], _W["net"], threads=1, time_limit=120.0, max_rounds=30)
    r = pl.solve(n0, None, np.asarray(D, float).reshape(1, -1, 1), np.asarray(PV, float)[None], wq, wp, fixed=full)
    return r.obj


def w_oracle(d):
    """Oracle cost: MILP on the realised outcome (60 s, 1 thread, MIP start = PP oracle plan), scored exactly."""
    n0, lb = d["n0"], d["lb"]
    pl = _W["Planner"](_W["sys"], _W["net"], threads=1, time_limit=60.0, mip_gap=1e-4, max_rounds=0, lp_rounds=10)  # one 60 s MIP run after LP-phase cuts (as P1)
    full = np.concatenate([n0[None], d["x_pp_or"]], 0)
    r = pl.solve(n0, lb, d["D"].reshape(1, -1, 1), d["PV"][None], d["wq"], d["wp"], warm=full)
    c_pp = _exact(n0, d["x_pp_or"], d["D"], d["PV"], d["wq"], d["wp"])
    c_milp = _exact(n0, r.x[1:], d["D"], d["PV"], d["wq"], d["wp"]) if r.x is not None else np.inf
    return dict(key=d["key"], c_or=min(c_pp, c_milp), c_or_pp=c_pp, c_or_milp=c_milp, milp_gap=r.gap, milp_status=r.status)


def w_exact(d):
    return dict(key=d["key"], c=_exact(d["n0"], d["x"], d["D"], d["PV"], d["wq"], d["wp"]))


def _layer(d, seed=0):
    """Relaxed layer for (softplus T, HiGHS seed); the hard-SLO seed-0 / seed-1 layers are L0 / L1 as before."""
    T = d.get("slo_T")
    if T is None:
        if not seed:
            return _W["L0"]
        if _W["L1"] is None:
            _W["L1"] = _W["RL"](_W["sys"])
            _W["L1"].pl.seed = int(seed)
        return _W["L1"]
    lays = _W.setdefault("layers", {})
    if (T, seed) not in lays:
        lays[(T, seed)] = _W["RL"](_W["sys"], slo_T=float(T))
        lays[(T, seed)].pl.seed = lays[(T, seed)].plv.seed = int(seed)
    return lays[(T, seed)]


def w_relaxed(d):
    """Relaxed regret (+ gradient w.r.t. D_s, PV_s if d['grad']). V_or computed once per instance if absent."""
    from teleorch.v2.relaxed import regret_and_grad
    L = _layer(d, int(d.get("seed", 0)))
    if d.get("grad", True):
        o = regret_and_grad(L, d, x_or=d.get("x_or"), V_or=d.get("V_or"))
        o.pop("x_or", None)
        o["x_or"] = d.get("x_or") if d.get("x_or") is not None else None
    else:
        x, md = L.plan(d["n0"], d["lb"], d["D_s"], d["PV_s"], d["wq_plan"], d["wp_plan"])
        V, _ = L.realised(d["n0"], d["lb"], x, d["D"], d["PV"], d["wq"], d["wp"])
        o = dict(regret=V - d["V_or"], V=V, x=x, plan_obj=md["r"].obj)
    o["ipm_fallbacks"] = getattr(L, "ipm_fallbacks", 0)
    o["tl_retries"] = getattr(L, "tl_retries", 0)
    o["key"] = d["key"]
    return o


def w_vor(d):
    from teleorch.v2.relaxed import regret_and_grad  # noqa: F401
    L = _layer(d)
    x_or, _ = L.plan(d["n0"], d["lb"], d["D"][None], d["PV"][None], d["wq"], d["wp"])
    V_or, _ = L.realised(d["n0"], d["lb"], x_or, d["D"], d["PV"], d["wq"], d["wp"])
    return dict(key=d["key"], x_or=x_or, V_or=V_or)


def pmap(fn, items, tag, chunk_log=50):
    """Process-pool map with a per-item checkpoint (CK/tag/<key>.pkl)."""
    ck = CK / tag
    ck.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for d in items:
        f = ck / f"{d['key']}.pkl"
        if f.exists():
            out[d["key"]] = pickle.loads(f.read_bytes())
        else:
            todo.append(d)
    log(f"{tag}: {len(out)} cached, {len(todo)} to run")
    if todo:
        if "ex" not in _W:                                                   # one persistent pool
            _W["ex"] = ProcessPoolExecutor(WORKERS, initializer=_init)
        for j, r in enumerate(_W["ex"].map(fn, todo, chunksize=1)):
            (ck / f"{r['key']}.pkl").write_bytes(pickle.dumps(r))
            out[r["key"]] = r
            if (j + 1) % chunk_log == 0:
                log(f"{tag}: {j + 1}/{len(todo)}")
    return [out[d["key"]] for d in items]


def pmap_nock(fn, items):
    """Process-pool map without per-item checkpoints (training steps; the caller checkpoints)."""
    if "ex" not in _W:
        _W["ex"] = ProcessPoolExecutor(WORKERS, initializer=_init)
    return list(_W["ex"].map(fn, items, chunksize=1))


# ---------------------------------------------------------------------- GPU side
def pp_plans(n0, lb, D_s, PV_s, wq, wp, chunk=64, r1_seed=None, cvar_w=0.0):
    """Cold PP plans (float32 GPU, settings of P2/P3); inputs torch on any device -> numpy (N, H-1, K).
    r1_seed (Step 2, restart policy R1 at a cold step): adds one start = capacity-share
    start + seeded uniform +-1.5 noise (generator seeded by (r1_seed, instance index)). cvar_w: CVaR planner (M7)."""
    from p3_runtime import PP_KW
    from teleorch.v2.cost import Model
    from teleorch.v2.practical import PracticalPlanner
    if "pp" not in _W:
        from teleorch.config import Config
        from teleorch.data import load_workload
        from teleorch.system import system_from_workload
        cfg = Config()
        _W["pp"] = PracticalPlanner(Model(system_from_workload(cfg, load_workload(cfg)), "cuda", torch.float32), **PP_KW)
    pp = _W["pp"]
    f = lambda a: a.detach().to("cuda", torch.float32)
    xs = []
    for s in range(0, n0.shape[0], chunk):
        sl = slice(s, s + chunk)
        a = [f(z[sl]) for z in (n0, lb, D_s, PV_s, wq, wp)]
        x0 = None
        if r1_seed is not None:
            st = pp.sp.init(a[0], a[2])
            nz = torch.stack([torch.rand(st.shape[1:], generator=torch.Generator().manual_seed(int(r1_seed * 1_000_003 + i)))
                              for i in range(s, s + st.shape[0])]).to(st) * 3 - 1.5
            x0 = [pp.sp.project(st + nz, a[0], a[1])]
        x, _ = pp.plan(*a, cvar_w=cvar_w, x0=x0)
        xs.append(x.cpu().numpy())
    return np.concatenate(xs)


def npy(a):
    return a.detach().cpu().numpy().astype(float)


def inst_items(inst, idx_keys, D_s=None, PV_s=None, extra=None):
    """Per-instance numpy dicts for the workers."""
    H = inst.D.shape[1]
    out = []
    for j, key in idx_keys:
        d = dict(key=key, slo_T=ST["T"], n0=npy(inst.n0[j]), lb=npy(inst.lb[j]), D=npy(inst.D[j]), PV=npy(inst.PV[j]),
                 wq=npy(inst.wq[j]), wp=npy(inst.wp[j]), wq_plan=np.full(H, inst.wq_plan), wp_plan=np.full(H, inst.wp_plan))
        if D_s is not None:
            d.update(D_s=npy(D_s[j]), PV_s=npy(PV_s[j]))
        if extra:
            d.update(extra(j))
        out.append(d)
    return out


# ---------------------------------------------------------------------- shared: oracle + exact PP regret
def oracle_and_vor(inst, tag, r1_seed=None):
    """Oracle exact cost (MILP + PP) and relaxed oracle V_or per instance."""
    N, S = len(inst), 16
    Do, PVo, wqo, wpo = inst.oracle_inputs()
    x_or_pp = pp_plans(inst.n0, inst.lb, Do.expand(-1, S, -1), PVo.expand(-1, S, -1, -1), wqo.expand(-1, S, -1),
                       wpo.expand(-1, S, -1), r1_seed=r1_seed)
    keys = [(j, f"{tag}_{j:04d}") for j in range(N)]
    orc = pmap(w_oracle, inst_items(inst, keys, extra=lambda j: dict(x_pp_or=x_or_pp[j])), f"{tag}_oracle")
    vor = pmap(w_vor, inst_items(inst, keys), tt(f"{tag}_vor"))
    return np.array([o["c_or"] for o in orc]), vor, orc


def exact_pp_regret(inst, qD, qP, U, kwp, c_or, tag):
    from teleorch.v2.instances import scenarios
    D_s, PV_s = scenarios(qD, qP, U, kwp)
    wq, wp = inst.plan_w(D_s.shape[1])
    x = pp_plans(inst.n0, inst.lb, D_s, PV_s, wq, wp)
    keys = [(j, f"{tag}_{j:04d}") for j in range(len(inst))]
    ex = pmap(w_exact, inst_items(inst, keys, extra=lambda j: dict(x=x[j])), f"{tag}_exact")
    return np.array([e["c"] for e in ex]) - c_or


def relaxed_grad(inst, qD0, qP0, U, kwp, vor, tag, seed=0):
    """Relaxed regret and its gradient w.r.t. the quantiles (torch chain through the scenario copula)."""
    from teleorch.v2.instances import scenarios
    qD = qD0.clone().requires_grad_(True)
    qP = qP0.clone().requires_grad_(True)
    D_s, PV_s = scenarios(qD, qP, U, kwp)
    keys = [(j, f"{tag}_{j:04d}") for j in range(len(inst))]
    items = inst_items(inst, keys, D_s, PV_s, extra=lambda j: dict(V_or=vor[j]["V_or"], x_or=vor[j]["x_or"], seed=seed))
    res = pmap(w_relaxed, items, tt(tag))
    gD = torch.as_tensor(np.stack([r["gD"] for r in res]), dtype=D_s.dtype, device=D_s.device)
    gP = torch.as_tensor(np.stack([r["gP"] for r in res]), dtype=PV_s.dtype, device=PV_s.device)
    torch.autograd.backward([D_s, PV_s], [gD, gP])
    return np.array([r["regret"] for r in res]), qD.grad.detach(), qP.grad.detach(), res


def relaxed_regret(inst, qD, qP, U, kwp, vor, tag, seed=0):
    from teleorch.v2.instances import scenarios
    with torch.no_grad():
        D_s, PV_s = scenarios(qD, qP, U, kwp)
    keys = [(j, f"{tag}_{j:04d}") for j in range(len(inst))]
    items = inst_items(inst, keys, D_s, PV_s, extra=lambda j: dict(V_or=vor[j]["V_or"], grad=False, seed=seed))
    return np.array([r["regret"] for r in pmap(w_relaxed, items, tt(tag))])


# ---------------------------------------------------------------------- B2
def run_b2():
    from common import val_setup
    v = val_setup(dtype=torch.float64)
    inst, names, N = v["inst"], v["names"], v["n_inst"]
    c_or, vor, orc = oracle_and_vor(inst, "b2")
    # PP plans: cold plans of P2 (same validation set and order)
    ck = sorted((OUT / "ckpt" / "p2_chunk64").glob("*.pt"))
    x_pp = torch.cat([torch.load(f)["x1"] for f in ck]).numpy()
    assert x_pp.shape[0] == N * len(names), x_pp.shape
    rows = []
    for b, mth in enumerate(names):
        keys = [(j, f"b2_{mth}_{j:04d}") for j in range(N)]
        sl = slice(b * N, (b + 1) * N)
        ex = pmap(w_exact, inst_items(inst, keys, extra=lambda j: dict(x=x_pp[b * N + j])), f"b2_{mth}_exact")
        items = inst_items(inst, keys, v["D"][sl], v["PV"][sl],
                           extra=lambda j: dict(V_or=vor[j]["V_or"], grad=False))
        rl = pmap(w_relaxed, items, f"b2_{mth}_relaxed")
        for j in range(N):
            rows.append(dict(method=mth, inst=j, exact_regret=ex[j]["c"] - c_or[j], exact_pp_cost=ex[j]["c"],
                             relaxed_regret=rl[j]["regret"], V_relaxed=rl[j]["V"], c_or=c_or[j],
                             oracle_milp_gap=orc[j]["milp_gap"], oracle_from_milp=orc[j]["c_or_milp"] <= orc[j]["c_or_pp"]))
        log(f"B2 {mth} done")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step1_b2_relaxation.csv", index=False)
    sp_, pe = spearmanr(df.relaxed_regret, df.exact_regret).correlation, pearsonr(df.relaxed_regret, df.exact_regret)[0]
    rel = (df.V_relaxed - df.exact_pp_cost) / df.exact_pp_cost
    summ = dict(n=len(df), spearman=float(sp_), pearson=float(pe), passes=bool(sp_ >= 0.90 and pe >= 0.90),
                by_method={m: dict(spearman=float(spearmanr(g.relaxed_regret, g.exact_regret).correlation),
                                   pearson=float(pearsonr(g.relaxed_regret, g.exact_regret)[0]) if g.relaxed_regret.std() > 0 else None,
                                   median_exact_regret=float(g.exact_regret.median()),
                                   median_relaxed_regret=float(g.relaxed_regret.median())) for m, g in df.groupby("method")},
                median_rel_V_relaxed_vs_exact_pp=float(rel.median()), p95_rel_V_relaxed_vs_exact_pp=float(rel.quantile(.95)),
                share_negative_exact_regret=float((df.exact_regret < -1e-6).mean()),
                share_oracle_from_milp=float(df.oracle_from_milp.mean()), median_oracle_milp_gap=float(df.oracle_milp_gap.median()))
    # relaxation gap vs the P1 MILP (64 instances, 16 scenarios)
    p1 = OUT / "step1_p1_milp_bounds.csv"
    if p1.exists():
        summ["relaxation_gap_vs_P1_milp"] = relaxation_gap_p1(pd.read_csv(p1))
    (OUT / "step1_b2_relaxation_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    log(json.dumps(summ, indent=1, default=float))


def w_relax_obj(d):
    from teleorch.v2.relaxed import RelaxedLayer  # noqa: F401
    x, md = _W["L0"].plan(d["n0"], d["lb"], d["D_s"], d["PV_s"], d["wq_plan"], d["wp_plan"])
    return dict(key=d["key"], obj=md["r"].obj)


def relaxation_gap_p1(p1):
    P = pickle.loads((OUT / "ckpt" / "p1" / "pp_plans.pkl").read_bytes())
    items = [dict(key=f"p1rel_{d['i']:02d}", n0=d["n0"], lb=d["lb"], D_s=d["D"], PV_s=d["PV"], wq_plan=d["wq"][0],
                  wp_plan=d["wp"][0]) for d in P]
    ob = {r["key"]: r["obj"] for r in pmap(w_relax_obj, items, "p1_relaxed_obj")}
    p1 = p1.assign(relaxed_obj=[ob[f"p1rel_{i:02d}"] for i in p1.i])
    ref = p1.milp_incumbent_model.where(p1.milp_incumbent_model.notna(), p1.pp_model_cost)
    g = (ref - p1.relaxed_obj) / ref
    return dict(n=int(len(g)), median=float(g.median()), p95=float(g.quantile(.95)), note="(MILP objective - LP-relaxation objective) / MILP objective, 16 scenarios")


# ---------------------------------------------------------------------- C (+ D)
def metrics(ift, fd):
    out = dict(n=int(len(fd)))
    if len(fd) < 3:
        return out
    big = np.abs(fd) > 1e-3 * np.abs(fd).max()
    out.update(pearson=float(pearsonr(ift, fd)[0]), spearman=float(spearmanr(ift, fd).correlation),
               sign_agreement=float(np.mean(np.sign(ift[big]) == np.sign(fd[big]))),
               ols_slope_fd_on_ift=float(np.polyfit(ift, fd, 1)[0]))
    return out


def passes(mm):
    return bool(mm.get("pearson", 0) >= 0.90 and mm.get("sign_agreement", 0) >= 0.90
                and 0.80 <= mm.get("ols_slope_fd_on_ift", 0) <= 1.25)


def step_q(qD0, qP0, gD, gP, step):
    nD = gD.flatten(1).norm(dim=1)
    nP = gP.flatten(1).norm(dim=1)
    sD = torch.where((nD > 0)[:, None, None], step * qD0.flatten(1).norm(dim=1)[:, None, None] * gD / nD.clamp(min=1e-30)[:, None, None], torch.zeros_like(gD))
    sP = torch.where((nP > 0)[:, None, None, None], step * qP0.flatten(1).norm(dim=1)[:, None, None, None] * gP / nP.clamp(min=1e-30)[:, None, None, None], torch.zeros_like(gP))
    return torch.cummax(qD0 - sD, -1).values, torch.cummax((qP0 - sP).clamp(min=0), -1).values


def run_c(mode):
    from s1_gradcheck_v2 import directions, setup
    seed, n_inst, n_dir = (5, 64, 2) if mode == "screen" else (6, 128, 3)
    n_inst, n_dir = SMOKE.get("n_inst", n_inst), SMOKE.get("n_dir", n_dir)
    tag = f"c{mode}"
    cfg, sysm, inst, qD0, qP0, U, kwp, t, p = setup(seed, n_inst)
    c_or, vor, _ = oracle_and_vor(inst, tag) if mode == "final" else (None, pmap(w_vor, inst_items(inst, [(j, f"{tag}_{j:04d}") for j in range(n_inst)]), f"{tag}_vor"), None)
    r, gD, gP, res = relaxed_grad(inst, qD0, qP0, U, kwp, vor, f"{tag}_grad")
    r1 = relaxed_regret(inst, qD0, qP0, U, kwp, vor, f"{tag}_seed1", seed=1)
    sigma = np.abs(r1 - r)
    log(f"C {mode}: gradients done; median sigma {np.median(sigma):.2e}, median regret {np.median(r):.3f}, "
        f"IPM fallbacks {sum(x['ipm_fallbacks'] for x in res)}")
    rows = []
    for d, (dD, dP) in enumerate(directions(qD0, qP0, sysm.K, n_inst, n_dir)):
        ift = ((gD * dD).sum((1, 2)) + (gP * dP).sum((1, 2, 3))).cpu().numpy()
        diff = {}
        for eps in EPS:
            rr = [relaxed_regret(inst, qD0 + sg * eps * dD, (qP0 + sg * eps * dP).clamp(min=0), U, kwp, vor,
                                 f"{tag}_d{d}_e{eps}_{'p' if sg > 0 else 'm'}") for sg in (1.0, -1.0)]
            diff[eps] = rr[0] - rr[1]
        for i in range(n_inst):
            row = dict(direction=d, inst=i, t=int(t[i]), p=int(p[i]), regret=float(r[i]), sigma=float(sigma[i]), ift=float(ift[i]))
            for eps in EPS:
                row[f"diff_{eps}"] = float(diff[eps][i])
                row[f"fd_{eps}"] = float(diff[eps][i] / (2 * eps))
            rows.append(row)
        log(f"direction {d} done")
    df = pd.DataFrame(rows)
    orig = metrics(df.ift.to_numpy(), df["fd_1.0"].to_numpy())
    orig["pass"] = passes(orig)
    red = {}
    for eps in EPS:
        keep = df[f"diff_{eps}"].abs() > 3 * df.sigma
        mm = metrics(df.ift[keep].to_numpy(), df[f"fd_{eps}"][keep].to_numpy())
        mm.update(excluded_share=float(1 - keep.mean()), n_excluded=int((~keep).sum()))
        red[str(eps)] = mm
    keep01 = df["diff_0.1"].abs() > 3 * df.sigma
    cliff = (df["fd_1.0"] - df["fd_0.1"]).abs() > 0.5 * df["fd_0.1"].abs()
    df["kept_eps0.1"], df["cliff"] = keep01, cliff & keep01
    red["cliff_share_of_kept"] = float(cliff[keep01].mean()) if keep01.any() else None
    red["pass"] = bool(passes(red["0.1"]) and red["0.1"]["excluded_share"] <= 0.20)
    out = dict(mode=mode, seed=seed, n_inst=n_inst, n_dir=n_dir, layer="LP relaxation, gamma 0, central subgradient",
               median_noise_sigma=float(np.median(sigma)), median_relaxed_regret=float(np.median(r)),
               ipm_fallbacks=int(sum(x["ipm_fallbacks"] for x in res)),
               median_solve_s=float(np.median([x["s"] for x in res])), original_check=orig, redesigned_check=red)
    out.update(slo_T=ST["T"])
    df.to_csv(OUT / f"step1_c_{mode}{ST['suf']}.csv", index=False)
    if mode == "final":
        np.save(CK / "cfinal_c_or.npy", c_or)
        torch.save(dict(gD=gD.cpu(), gP=gP.cpu()), CK / f"cfinal_grad{ST['suf']}.pt")
    (OUT / f"step1_c_{mode}{ST['suf']}_summary.json").write_text(json.dumps(out, indent=1, default=float))
    log(json.dumps(out, indent=1, default=float))


def run_d():
    from s1_gradcheck_v2 import setup
    cfg, sysm, inst, qD0, qP0, U, kwp, t, p = setup(6, SMOKE.get("n_inst", 128))
    c_or = np.load(CK / "cfinal_c_or.npy")
    g = torch.load(CK / f"cfinal_grad{ST['suf']}.pt")
    gD, gP = g["gD"].to(qD0.device), g["gP"].to(qD0.device)
    r0 = exact_pp_regret(inst, qD0, qP0, U, kwp, c_or, "d_base")
    desc, rows = {}, dict(inst=np.arange(len(inst)), exact_regret_before=r0)
    for step in (0.03, 0.01, 0.10):
        qD1, qP1 = step_q(qD0, qP0, gD, gP, step)
        r1 = exact_pp_regret(inst, qD1, qP1, U, kwp, c_or, tt(f"d_step{step}"))
        ch = r1 - r0
        rows[f"exact_regret_after_{step}"] = r1
        desc[str(step)] = dict(share_decreased=float(np.mean(ch < -1e-9)), share_unchanged=float(np.mean(np.abs(ch) <= 1e-9)),
                               share_increased=float(np.mean(ch > 1e-9)), median_change=float(np.median(ch)),
                               mean_change=float(np.mean(ch)), median_exact_regret_before=float(np.median(r0)))
        log(f"D step {step}: {desc[str(step)]}")
    desc["pass"] = bool(desc["0.03"]["share_decreased"] >= 0.80)
    desc["slo_T"] = ST["T"]
    pd.DataFrame(rows).to_csv(OUT / f"step1_d_descent{ST['suf']}.csv", index=False)
    (OUT / f"step1_d_descent{ST['suf']}_summary.json").write_text(json.dumps(desc, indent=1, default=float))
    log(json.dumps(desc, indent=1, default=float))


# ---------------------------------------------------------------------- C2
def run_c2(n_draws=32):
    from s1_gradcheck_v2 import setup
    n_draws = SMOKE.get("n_draws", n_draws)
    cfg, sysm, inst, qD0, qP0, U, kwp, t, p = setup(7, SMOKE.get("n_inst", 64))
    N = len(inst)
    c_or, vor, _ = oracle_and_vor(inst, "c2")
    r, gD, gP, res = relaxed_grad(inst, qD0, qP0, U, kwp, vor, "c2_grad")
    sD = 0.1 * qD0.flatten(1).norm(dim=1) / np.sqrt(qD0[0].numel())
    sP = 0.1 * qP0.flatten(1).norm(dim=1) / np.sqrt(qP0[0].numel())
    gen = torch.Generator(device="cpu").manual_seed(7)
    eD = torch.zeros_like(qD0)
    eP = torch.zeros_like(qP0)
    for j in range(n_draws):
        zD = torch.randn(qD0.shape, generator=gen, dtype=qD0.dtype).to(qD0.device)
        zP = torch.randn(qP0.shape, generator=gen, dtype=qP0.dtype).to(qP0.device)
        dq = lambda sg: (torch.cummax(qD0 + sg * sD[:, None, None] * zD, -1).values.clamp(min=0),
                         torch.cummax((qP0 + sg * sP[:, None, None, None] * zP).clamp(min=0), -1).values)
        Jp = exact_pp_regret(inst, *dq(1.0), U, kwp, c_or, f"c2_z{j}_p")
        Jm = exact_pp_regret(inst, *dq(-1.0), U, kwp, c_or, f"c2_z{j}_m")
        w = torch.as_tensor((Jp - Jm) / 2, dtype=qD0.dtype, device=qD0.device)
        eD += w[:, None, None] * zD / sD[:, None, None] / n_draws
        eP += w[:, None, None, None] * zP / sP[:, None, None, None] / n_draws
        log(f"C2 draw {j + 1}/{n_draws}")
    cos = lambda a, b: (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp(min=1e-30)
    ga, ea = torch.cat([gD.flatten(1), gP.flatten(1)], 1), torch.cat([eD.flatten(1), eP.flatten(1)], 1)
    c_all, c_D, c_P = (cos(ga, ea).cpu().numpy(), cos(gD.flatten(1), eD.flatten(1)).cpu().numpy(),
                       cos(gP.flatten(1), eP.flatten(1)).cpu().numpy())
    pd.DataFrame(dict(inst=np.arange(N), cosine=c_all, cosine_D=c_D, cosine_PV=c_P, relaxed_regret=r)).to_csv(OUT / f"step1_c2_perturbed{ST['suf']}.csv", index=False)
    out = dict(n=N, draws=n_draws, antithetic=True, share_positive=float((c_all > 0).mean()), passes=bool((c_all > 0).mean() >= 0.75),
               median_cosine=float(np.median(c_all)), median_cosine_D=float(np.median(c_D)), median_cosine_PV=float(np.median(c_P)))
    out["slo_T"] = ST["T"]
    (OUT / f"step1_c2_perturbed{ST['suf']}_summary.json").write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1))


# ---------------------------------------------------------------------- 1.3 fallback: temperature selection
def run_select(grid=(0.03, 0.1, 0.3)):
    """Softplus temperature on validation instances (seed 8, 64): D procedure (3 % step) per T, largest share of
    strictly decreased exact regret wins (tie -> smaller T). Writes SEL."""
    from s1_gradcheck_v2 import setup
    cfg, sysm, inst, qD0, qP0, U, kwp, t, p = setup(8, SMOKE.get("n_inst", 64))
    eps_dt = (1.0 - cfg.slo_quantile) * cfg.dt_s
    scale = float(np.median(eps_dt * npy(inst.D).mean(-1)))                # inst.D (N, H): one origin
    log(f"select: SLO budget scale s = {scale:.3f}")
    c_or, _, _ = oracle_and_vor(inst, "sel")           # hard-T vor also computed (cheap); exact c_or is layer-free
    r0 = exact_pp_regret(inst, qD0, qP0, U, kwp, c_or, "sel_base")
    res = {}
    for tr in grid:
        ST.update(T=tr * scale, tag=f"sp{tr}_")
        vor = pmap(w_vor, inst_items(inst, [(j, f"sel_{j:04d}") for j in range(len(inst))]), tt("sel_vor"))
        r, gD, gP, rr = relaxed_grad(inst, qD0, qP0, U, kwp, vor, "sel_grad")
        qD1, qP1 = step_q(qD0, qP0, gD, gP, 0.03)
        r1 = exact_pp_regret(inst, qD1, qP1, U, kwp, c_or, tt("sel_step0.03"))
        ch = r1 - r0
        res[str(tr)] = dict(T=tr * scale, share_decreased=float(np.mean(ch < -1e-9)), share_increased=float(np.mean(ch > 1e-9)),
                            median_change=float(np.median(ch)), mean_change=float(np.mean(ch)),
                            median_relaxed_regret=float(np.median(r)), median_solve_s=float(np.median([x["s"] for x in rr])),
                            ipm_fallbacks=int(sum(x["ipm_fallbacks"] for x in rr)))
        log(f"select t_rel {tr}: {res[str(tr)]}")
    best = max(grid, key=lambda tr: (res[str(tr)]["share_decreased"], -tr))
    out = dict(seed=8, n_inst=len(inst), scale=scale, grid=list(grid), per_T=res, chosen_t_rel=best, chosen_T=best * scale,
               median_exact_regret_before=float(np.median(r0)))
    SEL.write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1))


if __name__ == "__main__":
    m = sys.argv[1]
    if "--softplus" in sys.argv:
        sel = json.loads(SEL.read_text())
        ST.update(T=float(sel["chosen_T"]), tag=f"sp{sel['chosen_t_rel']}_", suf="_softplus")
        sys.argv.remove("--softplus")
        log(f"softplus SLO: t_rel {sel['chosen_t_rel']}, T {ST['T']:.4f}")
    if m == "select":
        run_select()
    if m == "b2":
        run_b2()
    elif m == "c":
        run_c(sys.argv[2])
    elif m == "d":
        run_d()
    elif m == "c2":
        run_c2()
