"""2x2 check of the matched Acc-head (review comment 6): training budget x checkpoint rule, seed 0, fold from S2_FOLD.

Cells (accuracy loss in all four; trial fixed per budget row):
  long + loss rule = M5 (pilot trial m5_trial, 400 steps, checkpoint by validation forecast loss) -> existing
  short + regret rule = M5m (pilot trial m5m_trial, 50 steps on M6's data stream, checkpoint by exact regret) -> existing
  short + loss rule = M5x (M5m's run, checkpoint among steps 0, 10..., 50 by validation forecast loss, M5 rule)
  long + regret rule = M5y (M5's run replayed with checkpoints every 50 steps, checkpoint among 0, 50..., 400 by
                              exact validation regret, M5m rule; step 0 = Base)
  train: replay run_m5 for the M5 trial, seed 0, saving checkpoints (check: the replay's best step equals best.pt)
  eval: exact validation regret of the replay's checkpoints 50..400 (GPU planner, cached like s2_select)
  export: pick M5x and M5y, export forecasts f<fold>/{demand,pv}_{m5x,m5y}_s0.npy, write factorial_f<fold>.json
           (records when a cell equals an existing method: then its closed-loop lanes are not rerun)
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_heads as Hh  # noqa: E402
from s2_heads import CK, M5_GRID, Data, apply_heads, fc_loss, forecast_terms, log, new_heads, sub  # noqa: E402
from s2_select import SEL, _export, _heads, exact_val_regret  # noqa: E402
from s2_eval import FOLD, OUTF, PILOT  # noqa: E402

SEED = 0
EVERY = 50


def m5_trial():
    return int(json.loads((PILOT / "head_selection.json").read_text())["m5_trial"])


def m5m_trial():
    return int(json.loads((PILOT / "head_selection_m5m.json").read_text())["m5m_trial"])


def run_dir():
    return CK / f"m5L_t{m5_trial():02d}_s{SEED}"


def train():
    """run_m5 replayed step for step (same generator, batches, optimizer), saving the heads every EVERY steps."""
    tr_ = m5_trial()
    lr, wd, beta = M5_GRID[tr_]
    out = run_dir()
    if (out / "done.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    d, pools, norm = Data(), pickle.loads((CK / "pools.pkl").read_bytes()), json.loads((CK / "norm.json").read_text())
    tr, va = d.batch(pools["t_tr"], pools["p_tr"]), d.batch(pools["t_va"], pools["p_va"])
    hD, hP = new_heads(d.K, SEED)
    opt = torch.optim.Adam(list(hD.parameters()) + list(hP.parameters()), lr=lr, weight_decay=wd)
    rng = np.random.default_rng(1000 + SEED)
    best, hist = (np.inf, -1), []
    for step in range(401):
        if step % 25 == 0:
            with torch.no_grad():
                vl = float(fc_loss(forecast_terms(*apply_heads(hD, hP, va, d.H), va), norm, beta))
            hist.append(dict(step=step, val_loss=vl))
            if vl < best[0]:
                best = (vl, step)
        if step % EVERY == 0:
            torch.save(dict(hD=hD.state_dict(), hP=hP.state_dict(), step=step), out / f"step{step:03d}.pt")
        if step == 400:
            break
        bt = sub(tr, torch.as_tensor(rng.choice(len(pools["t_tr"]), 512, replace=False)))
        loss = fc_loss(forecast_terms(*apply_heads(hD, hP, bt, d.H), bt), norm, beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(hD.parameters()) + list(hP.parameters()), 1.0)
        opt.step()
    orig = json.loads((CK / f"m5_t{tr_:02d}_s{SEED}" / "done.json").read_text())
    same = abs(best[0] - orig["best_val_loss"]) < 1e-6 and best[1] == orig["best_step"]
    (out / "done.json").write_text(json.dumps(dict(trial=tr_, seed=SEED, best_val_loss=best[0], best_step=best[1],
                                                   replay_matches_m5=bool(same), hist=hist), indent=1))
    log(f"m5 replay f{FOLD}: best {best} vs original ({orig['best_val_loss']}, {orig['best_step']}): match {same}")
    assert same, "replay does not reproduce the original M5 run"


def evaluate():
    from s2_eval import gpu_priority
    gpu_priority()
    d, pools = Data(), pickle.loads((CK / "pools.pkl").read_bytes())
    c_or = np.load(CK / "vx_c_or.npy")
    exact_val_regret(d, pools, c_or, None, None, "base_m4", 0.0)
    for ck in sorted(run_dir().glob("step*.pt")):
        if ck.stem != "step000":
            exact_val_regret(d, pools, c_or, *_heads(ck, d.K), f"{run_dir().name}_{ck.stem}", 0.0)


def val_loss(d, pools, norm, path, beta):
    va = d.batch(pools["t_va"], pools["p_va"])
    if path is None:
        hD, hP = new_heads(d.K, SEED)                                   # identity heads (step 0)
    else:
        hD, hP = _heads(path, d.K)
    with torch.no_grad():
        return float(fc_loss(forecast_terms(*apply_heads(hD, hP, va, d.H), va), norm, beta))


def export():
    d, pools, norm = Data(), pickle.loads((CK / "pools.pkl").read_bytes()), json.loads((CK / "norm.json").read_text())
    res = {}
    # M5x: M5m's run (trial m5m_trial, seed 0), checkpoint by validation forecast loss (M5 rule, trial's beta; ties -> earlier)
    tx = m5m_trial()
    beta = M5_GRID[tx][2]
    runx = CK / f"m5m_t{tx:02d}_s{SEED}"
    vls = {int(p.stem[4:]): val_loss(d, pools, norm, p, beta) for p in sorted(runx.glob("step*.pt"))}
    sx = min(vls, key=lambda s: (vls[s], s))
    m5m_step = int(json.loads((OUTF / "head_exports_m5m.json").read_text())[f"m5m_s{SEED}"]["step"])
    res["M5x"] = dict(trial=tx, step=sx, val_loss=vls, equals="M4" if sx == 0 else ("M5m" if sx == m5m_step else None))
    # M5y: M5's replay (trial m5_trial), checkpoint by exact validation regret (M5m rule; step 0 = Base; ties -> earlier)
    regs = {0: json.loads((SEL / "base_m4.json").read_text())["mean_exact_regret"]}
    for p in sorted(run_dir().glob("step*.pt")):
        if p.stem != "step000":
            regs[int(p.stem[4:])] = json.loads((SEL / f"{run_dir().name}_{p.stem}.json").read_text())["mean_exact_regret"]
    sy = min(regs, key=lambda s: (regs[s], s))
    m5_step = int(json.loads((run_dir() / "done.json").read_text())["best_step"])
    res["M5y"] = dict(trial=m5_trial(), step=sy, val_exact_regret=regs,
                      equals="M4" if sy == 0 else ("M5" if sy == m5_step else None))
    for name, run, st in (("m5x", runx, sx), ("m5y", run_dir(), sy)):
        _export(d, _heads(run / f"step{st:03d}.pt", d.K), f"{name}_s{SEED}")
    f = OUTF / "factorial.json"
    f.write_text(json.dumps(res, indent=1))
    log(json.dumps({k: dict(step=v["step"], equals=v["equals"]) for k, v in res.items()}))


if __name__ == "__main__":
    dict(train=train, eval=evaluate, export=export)[sys.argv[1]]()
