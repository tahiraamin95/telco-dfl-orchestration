#!/usr/bin/env bash
# Post hoc checks added after the main results (robustness and review checks), in order.
# Run from the repository root after run_all.sh. GPU stages need one CUDA GPU (about 10 GB); run them one at a time.
# Every closed-loop job resumes from its CSV file. S2_TAG names the output file results_v2/ft/f<day>/closed_loop_test_<tag>.csv.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONIOENCODING=utf-8
PY="python -u -W ignore"
S=scripts/v2
G="M4:0;M5:0,0.1;M6:-0.05,0;M5m:-0.05,0"     # lean grid that brackets sigma* on day 2
M5="-0.1,-0.05,0,0.05,0.1"

# 1. Denser margins near sigma* and perfect forecasts through the shared planner (PF)
for f in 6 4 2; do S2_FOLD=$f $PY $S/s2_run.py test M4,M5,M6,M5m,PF --dense; done

# 2. Logged reruns for the request-level replay, and the PV forecaster without weather inputs
for f in 6 4 2; do S2_LOG_SITES=1 S2_FOLD=$f $PY $S/s2_run.py test M0,M4,M5,M6,M5m --sites; done
$PY $S/s17_pv_noweather.py fit
$PY $S/s17_pv_noweather.py heads
for f in 6 4 2; do S2_FOLD=$f $PY $S/s2_run.py test M4,M5,M6,M5m --nw; done

# 3. Sizing without day 2, forecaster grid, cost and power sensitivity (day 2)
S2_FOLD=2 S2_TAG=sizing S2_CFG='{"train_days":[0,1,3]}' $PY $S/s2_run.py test M4 --grid "$G"
S2_FOLD=6 S2_TAG=fcgrid $PY $S/s2_run.py test M1 --grid "M1:0.05;M3:-0.05"
for f in 4 2; do
  S2_FOLD=$f S2_TAG=fcgrid $PY $S/s2_run.py test M1 --grid "M1:-0.05;M3:-0.05"
  S2_FOLD=$f S2_TAG=fcgrid2 $PY $S/s2_run.py test M1 --grid "M1:-0.1,-0.15,-0.2,-0.3,-0.4;M3:-0.1,-0.15,-0.2,-0.3,-0.4"
done
S2_FOLD=2 S2_TAG=sens_cu2 S2_CFG='{"c_unserved":0.16}' $PY $S/s2_run.py test M4 --grid "$G"
S2_FOLD=2 S2_TAG=sens_idle05 S2_IDLE_SCALE=0.5 $PY $S/s2_run.py test M4 --grid "$G"
S2_FOLD=2 S2_TAG=sens_head12 S2_CFG='{"fleet_headroom":1.2}' $PY $S/s2_run.py test M4 --grid "$G"
S2_FOLD=2 S2_TAG=sens_speed08 S2_SPEED_SCALE=0.8 $PY $S/s2_run.py test M4 --grid "$G"

# 4. Scenario checks (day 2): 32 scenarios, and scenarios that vary over the horizon (AR(1), rho 0.8)
S2_FOLD=2 S2_TAG=sens_scen32 S2_CFG='{"n_scenarios":32}' S2_BATCH=24 $PY $S/s2_run.py test M4 --grid "$G;M7:-0.1,-0.05"
S2_FOLD=2 S2_TAG=sens_rho08 S2_SCEN_RHO=0.8 $PY $S/s2_run.py test M4 --grid "$G;M7:-0.1,-0.05"

# 5. Start-up ablation on the dense margins
for f in 6 4 2; do
  S2_FOLD=$f S2_TAG=abl_dense $PY $S/s2_run.py test M4u --grid "M4u:-0.05,-0.025,0.05;M6u@0,1:-0.05,-0.025,0.05"
done

# 6. 2x2 of Acc-head training length x checkpoint rule (seed 0): train, select, export, then the new cells
for f in 6 4 2; do
  for c in train eval export; do S2_FOLD=$f $PY $S/s22_factorial.py $c; done
  GF=$(S2_FOLD=$f $PY -c "
import json; from pathlib import Path
j = json.loads(Path('results_v2/ft/f$f/factorial.json').read_text())
print(';'.join(f'{k}:-0.05,0,0.1' for k in ('M5x', 'M5y') if j[k]['equals'] is None))")
  if [ -n "$GF" ]; then S2_FOLD=$f S2_TAG=fact $PY $S/s2_run.py test M4 --grid "$GF"; fi
done

# 7. Within-slot activation (1.5 min loading, replica usable in the same step), aware and unaware planners
for f in 6 4 2; do
  S2_FOLD=$f S2_TAG=act01 S2_ACT_DELAY=0.1 S2_WARM_FRAC=0.1 $PY $S/s2_run.py test M4 --grid "M4:$M5;M6:$M5"
  S2_FOLD=$f S2_TAG=act01 S2_ACT_DELAY=0.1 S2_WARM_FRAC=0.1 $PY $S/s2_run.py test M4u --grid "M4u:$M5;M6u:$M5"
done

# 8. Analyses (CPU)
export CUDA_VISIBLE_DEVICES=""
$PY $S/s13_perfect_forecast.py
$PY $S/s14_resampling.py
$PY $S/s15_dense_grid.py
$PY $S/s16_latency_check.py
$PY $S/s18_request_replay.py prep
$PY $S/s18_request_replay.py replay
$PY $S/s18_request_replay.py analyze
$PY $S/s19_noweather.py
$PY $S/s20_work_measure.py
$PY $S/s21_extra.py
$PY $S/s23_ablation_dense.py
$PY $S/s24_factorial_analysis.py
$PY $S/s25_activation.py
$PY $S/s9_paper_tables.py
