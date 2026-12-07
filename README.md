# Personalized Cycling Training Plans

This repository contains the source code for the paper **"Data-driven computational framework for personalized training plans in cycling: a proof of concept"**.

It implements a modular computational framework that goes from routinely recorded training data (power output and heart rate) to an optimized, personalized training plan. Each component (metric, predictive model, optimizer) can be replaced independently.

## Features

The framework consists of three main components:
1.  **Continuous Performance Monitoring:** A submaximal performance metric ($PO@HR_{target}$), computed from training data, which avoids frequent laboratory testing.
2.  **Predictive Modeling:** Regression models (Lasso, Random Forest, XGBoost, and [RaFFLE](https://github.com/STAN-UAntwerp/fast-model-trees)) that predict the metric from training load, intensity distribution and duration features. The models are evaluated with a time-ordered (rolling-origin) evaluation and compared with simple benchmarks.
3.  **Prescriptive Optimization:** Differential Evolution to generate optimized training plans (load, duration, and intensity distribution), compared with simple control plans.

## Installation

This project is managed using `uv`. To set up the environment and install dependencies (Python 3.13), run:

```bash
# Install uv if you haven't already
pip install uv

# Sync dependencies and create virtual environment
uv sync
```

## Data

This project uses data from the [GoldenCheetah OpenData Project](https://github.com/GoldenCheetah/OpenData). No athlete data is included in this repository. First download the metadata file `athletes.csv` from the [OpenData project on OSF](https://osf.io/6hfpz/) (folder `INDEX`) and place it in the root of this repository. The 21 athletes of the paper are then selected and downloaded with:

```bash
uv run python select_athletes.py        # selection from athletes.csv (age, number of rides, other sports)
uv run python download_new_athletes.py  # download and preprocess the workouts
uv run python make_new_settings.py      # athlete settings (athlete_settings_new.json)
uv run python build_cache.py --settings athlete_settings_new.json
```

The data of the four athletes with lab tests (V1 to V4) are not public; they are available from the corresponding author upon reasonable request.

## Reproducing the results

| Paper | Command |
|---|---|
| Performance metric: lab comparison (Section 4.1) | `uv run python metric_audit.py` |
| Sensitivity of the metric (Table 7) | `uv run python metric_sensitivity.py athlete_settings_new.json` |
| Further checks of the metric and features | `uv run python round2_metric_checks.py`, `uv run python round2_data_pass.py` |
| Checks of the metric on synthetic rides | `uv run pytest tests/` |
| Rolling-origin evaluation (Tables 8 and 12) | `uv run python rolling_origin_evaluation.py --tag new --settings athlete_settings_new.json`, then `uv run python analyze_rolling_origin.py --tag new` |
| Load-only models and later forecast origins (Table 9) | `uv run python rolling_origin_evaluation.py --tag ablation_load --settings athlete_settings_new.json --models lasso_load,random_forest_load,xgboost_load,raffle_load`, then `uv run python round2_prediction_checks.py` |
| Optimized plans (Table 13) | `uv run python run_plans.py --tag new` (three seeds; `--tsb42 --tag new_tsb42 --targets fitness_fatigue --seeds 0` for the TSB plans) |
| Plans within the training range and control plans (Table 10) | `uv run python run_plans.py --tag new_in_range --in_range --targets metric --seeds 0`, `uv run python plan_checks.py`, then `uv run python plan_summary_round2.py` |
| Figures | `uv run python make_paper_figures.py scheme forecasts metric shap efforts` (written to `figures/`) |

The optimized plan parameters per athlete, run and week are given in `results/optimized_parameters.csv`. Outputs of the scripts are written to `results_revision/`.
