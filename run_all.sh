#!/usr/bin/env bash
# Full reproduction, in order. Run from the repository root.
# GPU stages need one CUDA GPU (about 10 GB); run them one at a time.
# Every closed-loop job resumes from its CSV file, so the script can be restarted.
# Two steps need a trial number printed by the step before them (marked below).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=. PYTHONIOENCODING=utf-8
PY="python -u -W ignore"
S=scripts/v2

# 1. Data and base forecasts
$PY scripts/01_etl_azure.py            # needs data/raw/azure/*.csv (see README)
$PY scripts/02_download_solar.py       # PVGIS and Open-Meteo
$PY scripts/03_forecasts.py            # Persistence, LightGBM, Chronos-2 zero-shot (GPU)

# 2. Out-of-sample fine-tuned base forecasters (Base) per test day
$PY $S/s2ft_base.py pv
for f in 6 4 2; do $PY $S/s2ft_base.py demand $f; done

# 3. Heads. Hyperparameters are chosen on the pilot (day 6) only.
S2_FOLD=6 $PY $S/s2_heads.py prep
S2_FOLD=6 $PY $S/s2_heads.py m5 all
S2_FOLD=6 $PY $S/s2_heads.py m6 all
S2_FOLD=6 $PY $S/s2_select.py eval m6
S2_FOLD=6 $PY $S/s2_select.py eval m7
S2_FOLD=6 $PY $S/s2_select.py pick
# Train the second seed of the selected trials (trial ids are printed by "pick"):
#   S2_FOLD=6 $PY $S/s2_heads.py m5seeds <trial>
#   S2_FOLD=6 $PY $S/s2_heads.py m6seeds <trial,...>
S2_FOLD=6 $PY $S/s2_select.py export
for f in 4 2; do
  S2_FOLD=$f $PY $S/s2_heads.py prep
  S2_FOLD=$f $PY $S/s2_heads.py trainsel
  S2_FOLD=$f $PY $S/s2_select.py eval m6
  S2_FOLD=$f $PY $S/s2_select.py export
done

# 4. Closed loop (validation and test) and oracle
S2_FOLD=6 $PY $S/s2_run.py val M0,M1,M2,M3,M4
for f in 6 4 2; do
  S2_FOLD=$f $PY $S/s2_run.py test M0,M1,M2,M3,M4
  S2_FOLD=$f $PY $S/s2_run.py test M5,M6
  S2_FOLD=$f $PY $S/s2_run.py test M7
  S2_FOLD=$f $PY $S/s2_oracle.py test
done
for f in 4 2; do S2_FOLD=$f $PY $S/s2_run.py val M4; done
S2_FOLD=6 $PY $S/s2_run.py val M5,M6,M7
for f in 6 4 2; do S2_FOLD=$f $PY $S/s2ft_steps_backfill.py; done
for f in 6 4 2; do S2_FOLD=$f $PY $S/s2_run.py test M7 --fine-m7; done     # M7 at margin -0.05

# 4b. Ablation and sensitivity runs
for f in 6 4 2; do S2_FOLD=$f $PY $S/s2_run.py test M4u,M6u; done        # start-up-unaware planner
S2_FOLD=6 $PY $S/s2_run.py test M4,M6 --warm 0.1                          # 1.5-min warm-up (pilot)
S2_FOLD=6 $PY $S/s2_run.py test M4u,M6u --warm 0.1
S2_FOLD=4 $PY $S/s2_run.py val M4 --pv 4                                  # doubled solar (day 4)
S2_FOLD=4 $PY $S/s2_run.py test M4,M5,M6 --pv 4

# 5. Matched Acc-head (same training budget and checkpoint rule as DFL-head)
S2_FOLD=6 $PY $S/s2_heads.py m5m all 0
S2_FOLD=6 $PY $S/s2_select.py eval m5m 0
S2_FOLD=6 $PY $S/s2_select.py pick_m5m
# TR=<trial printed by pick_m5m>
#   S2_FOLD=6 $PY $S/s2_heads.py m5m $TR 1
#   S2_FOLD=6 $PY $S/s2_select.py eval m5m 1
#   S2_FOLD=6 $PY $S/s2_select.py export_m5m
#   S2_FOLD=6 $PY $S/s2_run.py val M5m
#   S2_FOLD=6 $PY $S/s2_run.py test M5m
#   for f in 4 2; do
#     S2_FOLD=$f $PY $S/s2_heads.py m5m $TR 0,1
#     S2_FOLD=$f $PY $S/s2_select.py eval m5m 0,1
#     S2_FOLD=$f $PY $S/s2_select.py export_m5m
#     S2_FOLD=$f $PY $S/s2_run.py test M5m
#   done
$PY $S/m5m_bracket.py 6,4,2

# 6. Analyses
$PY $S/s2ft_analyze.py 6,4,2
$PY $S/s2ft_analyze_perfold.py 6,4,2
S2_M5_VARIANT=m5m $PY $S/s2ft_analyze.py 6,4,2
S2_M5_VARIANT=m5m $PY $S/s2ft_analyze_perfold.py 6,4,2
$PY $S/s2ft_analyze_perfold.py 4,2                       # without the pilot day
S2_M5_VARIANT=m5m $PY $S/s2ft_analyze_perfold.py 4,2
$PY $S/s2ft_tail.py all
S2_M5_VARIANT=m5m $PY $S/s2ft_tail.py all
$PY $S/s2ft_m5_identity.py
$PY $S/s2_noise.py
$PY $S/s6_tierA.py
$PY $S/s3_daynight.py
$PY $S/s5_mechanism.py
$PY $S/s5_startup_ablation_all.py
$PY $S/s5_warmup.py
$PY $S/s5_pv_ratio.py
$PY $S/s5_weather.py
$PY $S/s11_m4_vs_m0_ci.py

# 7. Paper tables, figures and checks (CPU)
export CUDA_VISIBLE_DEVICES=""
$PY $S/s9_paper_tables.py
$PY $S/s8_paper_figures.py
$PY $S/s7_framework_figure.py
$PY $S/s12_worked_example.py
$PY $S/s11_sizing_check.py
