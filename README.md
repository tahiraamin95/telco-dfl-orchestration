# Forecast-driven, solar-aware orchestration of AI inference across telco data centers

Code and result files for the paper:

> T. Amin, J. Woo, and W.-C. Song, "Forecast-Driven, Solar-Aware Orchestration of AI Inference across Telco Data Centers: An Equal-SLO Evaluation of Decision-Focused Forecasting," submitted to *IEEE Access*.

The pipeline forecasts AI demand and solar output two hours ahead with a fine-tuned Chronos-2 model. A start-up-aware planner then sets the model replicas at five simulated edge sites, and a solar-first router splits the load. The study compares an accuracy-trained forecast head with a decision-focused (DFL) head at equal SLO compliance.

## Contents

| Folder | What it holds |
|---|---|
| `teleorch/` | Library: data loading, forecasters, system model, planner, router, cost, DFL layer and MILP oracle (`teleorch/v2/`) |
| `scripts/` | Data preparation and base forecasts (`01` to `03`) |
| `scripts/v2/` | Training, closed-loop evaluation, analysis, paper tables and figures |
| `data/processed/` | Processed workload, PV and weather inputs (5-min and hourly) |
| `results_v2/ft/` | Closed-loop results per test day (`f6`, `f4`, `f2`) and all analyses |
| `results_v2/paper/` | `facts.json` (every number in the paper), LaTeX tables, checks |
| `figures/` | Paper figures, regenerated from the result files |

Test days: day 6 (pilot), day 4 and day 2 of the one-week trace. Method labels in the code map to the paper as follows: M0 Reactive, M1 Persistence, M2 LightGBM, M3 Zero-shot, M4 Base, M5 Acc-head, M5m matched Acc-head, M6 DFL-head, M7 DFL+CVaR, OR Oracle.

## Installation

Python 3.11. A CUDA GPU (about 10 GB) is needed only for the full rerun.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=.
```

## Quick start: rebuild the tables and figures (CPU, a few minutes)

The repository includes the result files, so the paper tables, figures and the worked example can be rebuilt without a GPU:

```bash
export CUDA_VISIBLE_DEVICES=""
python scripts/v2/s9_paper_tables.py      # results_v2/paper/facts.json and tables/*.tex
python scripts/v2/s8_paper_figures.py     # figures/fig_*.pdf
python scripts/v2/s7_framework_figure.py  # figures/fig_framework.pdf
python scripts/v2/s12_worked_example.py   # results_v2/paper/checks/worked_example.json
python scripts/v2/s11_sizing_check.py     # results_v2/paper/checks/sizing_check.json
```

## Full reproduction

`run_all.sh` lists every stage in order, from the raw data to the analyses. The full run takes several days on one GPU, mainly for training the DFL heads and for the closed-loop evaluation. Every closed-loop job resumes from its CSV file. The oracle has a 60 s time limit per step, so it is reproducible only up to that limit.

`run_posthoc.sh` then runs the post hoc checks of the paper: the denser margin grid, perfect forecasts through the shared planner, the request-level replay, the PV forecaster without weather inputs, the cost, power, throughput and scenario sensitivity checks, the start-up ablation on the dense grid, the 2x2 of training length and checkpoint rule, and within-slot activation. Their results are in `results_v2/ft/f<day>/closed_loop_test_<tag>.csv` and `results_v2/paper/checks/`.

Raw data:
- **Azure LLM inference traces 2024** (code and conversation, one week each): download `AzureLLMInferenceTrace_code_1week.csv` and `AzureLLMInferenceTrace_conv_1week.csv` from <https://github.com/Azure/AzurePublicDataset> into `data/raw/azure/`.
- **PVGIS** hourly PV and **Open-Meteo** archived weather forecasts are downloaded by `scripts/02_download_solar.py`.
- **Chronos-2** weights are downloaded from Hugging Face on first use.

## Data and licenses

| Source | License |
|---|---|
| Azure LLM inference traces 2024 | CC BY 4.0 |
| PVGIS (© European Communities, 2001-2026) | Free reuse with acknowledgment |
| Open-Meteo weather data | CC BY 4.0 |
| Chronos-2 (Amazon) | Apache 2.0 |

The files in `data/processed/` are derived from these sources and keep their licenses. The code is released under the MIT License (`LICENSE`).

## Citation

If you use this code, please cite the paper above.
