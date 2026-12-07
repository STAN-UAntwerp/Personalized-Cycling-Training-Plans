"""
Rolling-origin evaluation of the performance-prediction step (see
src/cycling/evaluation.py for the design).

Athlete constants are estimated from data available before the first forecast origin
only (burn-in = first `initial_days` of the modelling period, plus all earlier
recordings): HR_target = 60th and LT1-HR = 75th percentile of HR. FTP only rescales
the TSS-based features (TSS ~ 1/FTP^2, CIL ~ 1/FTP), which leaves every model used
here unchanged, so the value of athlete_settings.json is kept.

Usage:
  uv run python rolling_origin_evaluation.py --tag main
  uv run python rolling_origin_evaluation.py --tag legacy_metric --metric legacy
Outputs: results_revision/rolling_origin/<tag>/forecasts.pkl (+ data.pkl)
"""

import json
import time
from pathlib import Path

import click
import pandas as pd
from joblib import Parallel, delayed

from src.cycling.evaluation import evaluate_origin, model_specs, rolling_origins
from src.cycling.pipeline import (
    FEATURE_COLUMNS,
    clip_metric,
    clip_metric_legacy,
    daily_training,
    hr_percentile,
    load_cache,
    performance_metric,
    training_features,
)

with open("athlete_settings.json") as f:
    SETTINGS = json.load(f)
ATHLETES = list(SETTINGS)


def athlete_data(athlete_id, metric="fixed", clipping="none", initial_days=182,
                 constants="burn_in", hr_percentile_target=60, change="absolute",
                 settings=None):
    s = (settings or SETTINGS)[athlete_id]
    cache = load_cache(athlete_id)
    start, end = (pd.Timestamp(d) for d in s["date_range"])
    burn_in_end = start + pd.Timedelta(days=initial_days)
    if constants == "burn_in":
        hr_target = hr_percentile(cache, hr_percentile_target, end=burn_in_end)
        lt1_hr = hr_percentile(cache, 75, end=burn_in_end)
    else:  # values used for the submission (percentiles over all recordings)
        hr_target, lt1_hr = s["return_HR"], s["75_HR"]
    efforts = cache["efforts"] if metric == "fixed" else cache["efforts_legacy"]
    y = performance_metric(efforts, hr_target).loc[:end]
    if clipping == "paper":
        y, _ = clip_metric(y)
    elif clipping == "legacy":
        y, _ = clip_metric_legacy(y)
    y = y.loc[start:end].dropna()
    ftp = s["calculated_ftp"]
    X = training_features(daily_training(cache, ftp, lt1_hr), ftp, extra=True, change=change)
    y = y.loc[y.index.intersection(X.index)]
    return X, y, {"hr_target": hr_target, "lt1_hr": lt1_hr, "ftp": ftp}


def run_origin(athlete_id, X, y, o, k, models, gap, horizon):
    fc = evaluate_origin(X, y, o, k, model_specs(models), gap=gap, horizon=horizon)
    fc.insert(0, "athlete_id", athlete_id)
    return fc


@click.command()
@click.option("--tag", default="main")
@click.option("--metric", type=click.Choice(["fixed", "legacy"]), default="fixed")
@click.option("--clipping", type=click.Choice(["paper", "legacy", "none"]), default="none")
@click.option("--constants", type=click.Choice(["burn_in", "submitted"]), default="burn_in")
@click.option("--change", type=click.Choice(["relative", "absolute"]), default="absolute",
              help="definition of the 7-day change features")
@click.option("--models", default="fitness_only,fitness_fatigue,lasso,random_forest,xgboost,raffle")
@click.option("--athletes", default=None, help="comma-separated subset")
@click.option("--settings", "settings_path", default="athlete_settings.json")
@click.option("--initial_days", default=182, type=int)
@click.option("--gap", default=28, type=int)
@click.option("--horizon", default=28, type=int)
@click.option("--step", default=28, type=int)
@click.option("--n_jobs", default=12, type=int)
def main(tag, metric, clipping, constants, change, models, athletes, settings_path,
         initial_days, gap, horizon, step, n_jobs):
    with open(settings_path) as f:
        settings = json.load(f)
    out = Path("results_revision/rolling_origin") / tag
    out.mkdir(parents=True, exist_ok=True)
    ids = athletes.split(",") if athletes else list(settings)
    data_kwargs = dict(metric=metric, clipping=clipping, initial_days=initial_days,
                       constants=constants, change=change)
    eval_kwargs = dict(initial_days=initial_days, gap=gap, horizon=horizon, step=step)
    tasks, info = [], []
    for a in ids:
        X, y, consts = athlete_data(a, settings=settings, **data_kwargs)
        origins = rolling_origins(y, initial_days, step, gap, horizon)
        info.append({"athlete_id": a, **consts, "n_labels": len(y), "n_origins": len(origins)})
        # largest training sets first for load balancing
        tasks += [(len(o.train_dates), a, X, y, o, k) for k, o in enumerate(origins)]
    tasks.sort(key=lambda t: -t[0])
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(run_origin)(a, X, y, o, k, models.split(","), gap, horizon)
        for _, a, X, y, o, k in tasks
    )
    forecasts = pd.concat(results, ignore_index=True)
    info = pd.DataFrame(info)
    print(f"{len(tasks)} origins in {time.time() - t0:.0f}s")
    forecasts.to_pickle(out / "forecasts.pkl")
    info.to_csv(out / "athlete_info.csv", index=False)
    with open(out / "config.json", "w") as f:
        json.dump({**data_kwargs, **eval_kwargs, "models": models}, f, indent=2)
    print(info.to_string())


if __name__ == "__main__":
    main()
