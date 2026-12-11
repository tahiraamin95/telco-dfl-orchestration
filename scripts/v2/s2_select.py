"""FAST TRACK:
  eval m6: validation exact regret of every M6 checkpoint of this fold (cached per checkpoint; GPU planner)
  eval m7: pilot only: CVaR-planner validation exact regret of each finished M6 run's selected checkpoint (s0)
  pick: pilot only: M5 trial (validation loss), M6 trial (validation exact regret, best checkpoint incl. the
                identity at step 0), M7 trial (CVaR regret) -> results_v2/ft/f6/head_selection.json
  export: per seed (0, 1): M5 best checkpoint, M6 checkpoint by this fold's validation exact regret (early
                stopping), M7 = the M6-selected checkpoint of the M7 trial -> results_v2/forecasts/ft/f<fold>/{demand,pv}_{m5,m6,m7}_s<seed>.npy
Folds 4 and 2 use the pilot's trials (no re-tuning).

Original docstring: Step 2 checkpoint / trial selection by validation EXACT regret (GPU planner + CPU exact routing LP) and export
of the selected heads as forecast arrays.

  eval m6 | m7 | m5: exact validation regret of every available checkpoint (cached per checkpoint)
  pick: selection table (results_v2/step2_head_selection.json)
  export: forecasts results_v2/forecasts/{demand,pv}_{m5,m6,m7}_s{seed}.npy for the selected heads
Validation exact regret: 256 fixed instances (day 5 x 2022 validation PV days), PP plan with the R1 start rule
(seed 0) from the head-adjusted M4 quantiles, exact realised cost (routing LP, plan fixed) minus the oracle cost
(min of MILP and PP oracle plans). M7: the same with the CVaR planner (w = 0.5).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s1_training_checks as T  # noqa: E402
from s2_heads import CK, SEEDS, Data, apply_heads, fc_loss, forecast_terms, log, new_heads  # noqa: E402
from s2_eval import FOLD, FT, OUTF, PILOT  # noqa: E402
from teleorch.forecast import SPD  # noqa: E402
from teleorch.dfl import demand_features, pv_features  # noqa: E402
from teleorch.v2.instances import scenarios  # noqa: E402

SEL = CK / "selection"
CVAR = 0.5


def _heads(path, K):
    ck = torch.load(path)
    hD, hP = new_heads(K, 0)
    hD.load_state_dict(ck["hD"]), hP.load_state_dict(ck["hP"])
    return hD, hP


def exact_val_regret(d, pools, c_or, hD, hP, tag, cvar_w=0.0):
    f = SEL / f"{tag}.json"
    if f.exists():
        return json.loads(f.read_text())
    t, p = pools["t_vx"], pools["p_vx"]
    bt = d.batch(t, p)
    with torch.no_grad():
        qD, qP = apply_heads(hD, hP, bt, d.H)
        D_s, PV_s = scenarios(qD, qP, d.U, d.kwp)
    inst = d.instances(t, p)
    wq, wp = inst.plan_w(D_s.shape[1])
    x = T.pp_plans(inst.n0, inst.lb, D_s, PV_s, wq, wp, r1_seed=0, cvar_w=cvar_w)
    T.CK = CK / "layer"
    keys = [(j, f"{tag}_{j:04d}") for j in range(len(t))]
    ex = T.pmap(T.w_exact, T.inst_items(inst, keys, extra=lambda j: dict(x=x[j])), f"sel_{tag}")
    r = np.array([e["c"] for e in ex]) - c_or
    va = d.batch(pools["t_va"], pools["p_va"])
    with torch.no_grad():
        v = forecast_terms(*apply_heads(hD, hP, va, d.H), va)
    norm = json.loads((CK / "norm.json").read_text())
    out = dict(tag=tag, mean_exact_regret=float(r.mean()), median_exact_regret=float(np.median(r)),
               val_fc_loss=float(fc_loss(v, norm, 0.0)), **{k: float(x_) for k, x_ in v.items()})
    SEL.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    log(out)
    return out


def _run_step(f):
    """m6_t03_s0_step020[_cvar].json -> (trial, seed, step)"""
    a = f.stem.split("_")
    return int(a[1][1:]), int(a[2][1:]), int(a[3][4:7])


def evaluate(kind):
    from s2_eval import gpu_priority
    gpu_priority()
    d, pools = Data(), pickle.loads((CK / "pools.pkl").read_bytes())
    c_or = np.load(CK / "vx_c_or.npy")
    if kind == "m6":
        exact_val_regret(d, pools, c_or, None, None, "base_m4", 0.0)
        for run in sorted(CK.glob("m6_t*_s*")):
            for ck in sorted(run.glob("step*.pt")):
                if ck.stem != "step000":                            # identity head = base_m4
                    exact_val_regret(d, pools, c_or, *_heads(ck, d.K), f"{run.name}_{ck.stem}", 0.0)
    elif kind == "m7":
        exact_val_regret(d, pools, c_or, None, None, "base_m4_cvar", CVAR)
        for run in sorted(CK.glob("m6_t*_s0")):
            if not (run / "done.json").exists():
                continue
            st, _ = seed_choice(int(run.name.split("_")[1][1:]), 0)
            if st > 0:
                exact_val_regret(d, pools, c_or, *_heads(run / f"step{st:03d}.pt", d.K), f"{run.name}_step{st:03d}_cvar", CVAR)


def seed_choice(trial, seed):
    """Checkpoint of one (trial, seed) M6 run by validation exact regret (plain planner); step 0 = identity (base M4)."""
    best = (json.loads((SEL / "base_m4.json").read_text())["mean_exact_regret"], 0)
    for f in sorted(SEL.glob(f"m6_t{trial:02d}_s{seed}_step*.json")):
        if not f.stem.endswith("_cvar"):
            best = min(best, (json.loads(f.read_text())["mean_exact_regret"], _run_step(f)[2]))
    return best[1], best[0]


def pick():
    assert FOLD == 6, "trials are picked on the pilot fold only"
    out = {}
    m5 = []
    for run in sorted(CK.glob("m5_t*_s0")):
        if (run / "done.json").exists():
            j = json.loads((run / "done.json").read_text())
            m5.append((j["best_val_loss"], int(j["trial"]), int(j["best_step"])))
    if m5:
        out["m5_trial"] = min(m5)[1]
        out["m5_trials"] = {t: dict(val_loss=v, best_step=s) for v, t, s in m5}
    runs = sorted(r for r in CK.glob("m6_t*_s0") if (r / "done.json").exists())
    if runs and (SEL / "base_m4.json").exists():
        per = {}
        for r in runs:
            tr = int(r.name.split("_")[1][1:])
            st, reg = seed_choice(tr, 0)
            per[tr] = dict(step=st, regret=reg)
        tr = min(per, key=lambda k: (per[k]["regret"], k))
        out.update(m6_trial=tr, m6_step=per[tr]["step"], m6_val_exact_regret=per[tr]["regret"], m6_per_trial=per,
                   m6_base_m4_regret=json.loads((SEL / "base_m4.json").read_text())["mean_exact_regret"])
        if (SEL / "base_m4_cvar.json").exists():
            base_c = json.loads((SEL / "base_m4_cvar.json").read_text())["mean_exact_regret"]
            per7 = {}
            for k, v in per.items():
                f = SEL / f"m6_t{k:02d}_s0_step{v['step']:03d}_cvar.json"
                if v["step"] == 0:
                    per7[k] = dict(step=0, regret=base_c)
                elif f.exists():
                    per7[k] = dict(step=v["step"], regret=json.loads(f.read_text())["mean_exact_regret"])
            if len(per7) == len(per):
                tr7 = min(per7, key=lambda k: (per7[k]["regret"], k))
                out.update(m7_trial=tr7, m7_val_exact_regret_cvar=per7[tr7]["regret"], m7_per_trial=per7,
                           m7_base_m4_regret_cvar=base_c)
    f_sel = OUTF / "head_selection.json"
    OUTF.mkdir(parents=True, exist_ok=True)
    if f_sel.exists():
        out = {**json.loads(f_sel.read_text()), **out}
    f_sel.write_text(json.dumps(out, indent=1))
    log(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}, indent=1))
    return out


def export():
    d = Data()
    sel = json.loads((PILOT / "head_selection.json").read_text())
    rows = {}
    for seed in SEEDS:
        run5 = CK / f"m5_t{sel['m5_trial']:02d}_s{seed}"
        if (run5 / "best.pt").exists():
            _export(d, _heads(run5 / "best.pt", d.K), f"m5_s{seed}")
            rows[f"m5_s{seed}"] = dict(ckpt=str(run5 / "best.pt"), **{k: json.loads((run5 / "done.json").read_text())[k]
                                                                      for k in ("best_val_loss", "best_step")})
        for kind in ("m6", "m7"):
            if f"{kind}_trial" not in sel:
                continue
            tr = sel[f"{kind}_trial"]
            run = CK / f"m6_t{tr:02d}_s{seed}"
            if not (run / "done.json").exists():
                continue
            st, r = seed_choice(tr, seed)
            _export(d, _heads(run / f"step{st:03d}.pt", d.K), f"{kind}_s{seed}")
            rows[f"{kind}_s{seed}"] = dict(trial=tr, ckpt=str(run / f"step{st:03d}.pt"), step=st, val_exact_regret=r)
    OUTF.mkdir(parents=True, exist_ok=True)
    f = OUTF / "head_exports.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **rows}, indent=1))
    log(rows)


def _export(d, heads, name):
    hD, hP = heads
    H = d.H
    out_dir = FT / f"f{FOLD}"
    with torch.no_grad():
        q0 = torch.as_tensor(d.qD, dtype=torch.float64)                    # all demand origins
        Dl = torch.as_tensor(d.D[np.maximum(d.do - 1, 0)], dtype=torch.float64)
        tod_d = torch.as_tensor((d.do[:, None] + np.arange(H)) % SPD, dtype=torch.float64)
        qD = torch.clamp(hD(q0, demand_features(q0, Dl, tod_d, H), q0[..., 10].clamp(min=1e-3)), min=0.0)
        np.save(out_dir / f"demand_{name}.npy", np.maximum.accumulate(qD.numpy().astype(np.float32), -1))
        out = np.zeros(d.qP.shape, np.float32)
        for s in range(0, len(d.po), 8192):
            p = d.po[s:s + 8192]
            qP = torch.as_tensor(np.asarray(d.qP[s:s + 8192]), dtype=torch.float64)
            tod = torch.as_tensor((p[:, None] + np.arange(H)) % SPD, dtype=torch.float64)
            doy = torch.as_tensor(d.pvidx.day_of_year.to_numpy()[p].astype(float), dtype=torch.float64)
            dark = (qP[..., -1] <= 1e-6).unsqueeze(-1)
            q2 = torch.clamp(hP(qP, pv_features(qP, tod, doy), torch.ones_like(qP[..., 0])), min=0.0)
            out[s:s + 8192] = torch.where(dark, torch.zeros_like(q2), q2).numpy()
        np.save(out_dir / f"pv_{name}.npy", np.maximum.accumulate(out, -1))


# ---------------------------------------------------------------------- M5m
SEL_M5M = OUTF.parent / "f6" / "head_selection_m5m.json"


def evaluate_m5m(seeds):
    """Exact validation regret of every M5m checkpoint (steps 10..50) of this fold for the given seeds; step 0 = the
    cached Base value (base_m4.json), exactly as for M6."""
    from s2_eval import gpu_priority
    gpu_priority()
    d, pools = Data(), pickle.loads((CK / "pools.pkl").read_bytes())
    c_or = np.load(CK / "vx_c_or.npy")
    exact_val_regret(d, pools, c_or, None, None, "base_m4", 0.0)
    for s in seeds:
        for run in sorted(CK.glob(f"m5m_t*_s{s}")):
            if not (run / "done.json").exists():
                continue
            for ck in sorted(run.glob("step*.pt")):
                if ck.stem != "step000":
                    exact_val_regret(d, pools, c_or, *_heads(ck, d.K), f"{run.name}_{ck.stem}", 0.0)


def seed_choice_m5m(trial, seed):
    """seed_choice for M5m: lowest validation exact regret over steps 0 (Base), 10..., 50; ties -> smaller step."""
    best = (json.loads((SEL / "base_m4.json").read_text())["mean_exact_regret"], 0)
    for f in sorted(SEL.glob(f"m5m_t{trial:02d}_s{seed}_step*.json")):
        best = min(best, (json.loads(f.read_text())["mean_exact_regret"], _run_step(f)[2]))
    return best[1], best[0]


def pick_m5m():
    """Pilot, seed 0: trial with the lowest selected-checkpoint regret (ties -> lower index); runner-up for seed 1."""
    assert FOLD == 6, "M5m trials are picked on the pilot fold only"
    per = {}
    for r in sorted(CK.glob("m5m_t*_s0")):
        if (r / "done.json").exists():
            tr = int(r.name.split("_")[1][1:])
            st, reg = seed_choice_m5m(tr, 0)
            per[tr] = dict(step=st, regret=reg)
    assert len(per) == 8, f"M5m pilot: {len(per)} of 8 seed-0 trials done"
    rank = sorted(per, key=lambda k: (per[k]["regret"], k))
    out = dict(m5m_trial=rank[0], m5m_runner_up=rank[1], m5m_step_s0=per[rank[0]]["step"],
               m5m_val_exact_regret_s0=per[rank[0]]["regret"], m5m_per_trial=per,
               base_m4_regret=json.loads((SEL / "base_m4.json").read_text())["mean_exact_regret"])
    SEL_M5M.write_text(json.dumps(out, indent=1))
    log(json.dumps(out, indent=1))


def export_m5m():
    d = Data()
    sel = json.loads(SEL_M5M.read_text())
    tr, rows = sel["m5m_trial"], {}
    for seed in SEEDS:
        run = CK / f"m5m_t{tr:02d}_s{seed}"
        assert (run / "done.json").exists(), f"{run} not trained"
        st, r = seed_choice_m5m(tr, seed)
        _export(d, _heads(run / f"step{st:03d}.pt", d.K), f"m5m_s{seed}")
        ru = sel["m5m_runner_up"]
        rows[f"m5m_s{seed}"] = dict(trial=tr, ckpt=str(run / f"step{st:03d}.pt"), step=st, val_exact_regret=r,
                                    runner_up=dict(trial=ru, **dict(zip(("step", "val_exact_regret"), seed_choice_m5m(ru, seed)))))
    f = OUTF / "head_exports_m5m.json"
    f.write_text(json.dumps(rows, indent=1))
    log(rows)


if __name__ == "__main__":
    log(f"fold {FOLD}: select {' '.join(sys.argv[1:])}")
    c = sys.argv[1]
    if c == "eval" and sys.argv[2] == "m5m":                         # eval m5m <seeds s,s>
        evaluate_m5m([int(x) for x in sys.argv[3].split(",")])
    elif c == "pick_m5m":
        pick_m5m()
    elif c == "export_m5m":
        export_m5m()
    elif c == "eval":
        evaluate(sys.argv[2])
    elif c == "pick":
        pick()
    elif c == "export":
        export()
