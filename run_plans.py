"""
Prescriptive step (Section 2.3) for the athletes in a settings file.

For every athlete the 8-week plan replaces the last 8 weeks of the date range. The
prediction model (RaFFLE, the model with the lowest mean rolling-origin error) is
trained only on data before the plan start, with the same time-ordered hyperparameter
tuning as in the evaluation. Each plan is optimized for PO@HR_target ("metric") and
for TSB ("fitness_fatigue") with differential evolution, for several seeds.

Reported per athlete: observed PO@HR_target on the last plan day, the model prediction
under the training actually performed, the predictions under both optimized plans,
the TSB values, and the plan features outside the range seen in training.

Usage: uv run python run_plans.py --settings athlete_settings_new.json --tag new
"""

import json
import sys
import time
from pathlib import Path

import click
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src/cycling")
from prescribe import Athlete, ParametrizedPlanner  # noqa: E402

from rolling_origin_evaluation import athlete_data  # noqa: E402
from src.cycling.evaluation import model_specs, tune  # noqa: E402
from src.cycling.pipeline import FEATURE_COLUMNS, daily_training, load_cache  # noqa: E402

PLAN_DAYS = 56
MODEL = "raffle"


def setup(athlete_id, settings):
    """Model trained on data before the plan, planner inputs, and the actual outcome."""
    s = settings[athlete_id]
    X, y, consts = athlete_data(athlete_id, settings=settings)
    X_full = X
    X = X[FEATURE_COLUMNS]
    end = pd.Timestamp(s["date_range"][1])
    start = end - pd.Timedelta(days=PLAN_DAYS)
    dates = pd.date_range(start, periods=PLAN_DAYS)
    train_dates = y.index[y.index < start]

    spec = model_specs([MODEL])[0]
    params = tune(spec, X, y, train_dates)["level"][0]
    model = spec.make(**params)
    model.fit(X.loc[train_dates].to_numpy(), y.loc[train_dates].to_numpy())
    scaler = StandardScaler(with_mean=False, with_std=False).fit(X.loc[train_dates])

    athlete = Athlete(id=athlete_id, LT1_HR=consts["lt1_hr"], ftp=consts["ftp"], data={})
    athlete.set_data_from_daily(daily_training(load_cache(athlete_id), consts["ftp"],
                                               consts["lt1_hr"]), start - pd.Timedelta(days=1))
    last = dates[-1]
    observed = y.loc[:last].iloc[-1] if y.loc[:last].index.max() >= start else np.nan
    info = {
        "athlete_id": athlete_id,
        "plan_start": str(start.date()),
        "plan_end": str(last.date()),
        "params": params,
        "observed_end": float(observed),
        "observed_start": float(y.loc[train_dates].iloc[-1]),
        "pred_start": float(model.predict(X.loc[[start]].to_numpy())[0]),
        "pred_actual_end": float(model.predict(X.loc[[last]].to_numpy())[0]),
        "tsb_start": float(X.loc[start, "ctl_45"] - X.loc[start, "atl_15"]),
        "tsb_actual_end": float(X.loc[last, "ctl_45"] - X.loc[last, "atl_15"]),
        # standard time constants (42/7), second review round
        "ctl42_start": float(X_full.loc[start, "ctl_42"]),
        "atl7_start": float(X_full.loc[start, "atl_7"]),
        "tsb42_actual_end": float(X_full.loc[last, "ctl_42"] - X_full.loc[last, "atl_7"]),
    }
    return model, scaler, athlete, X.loc[:start], X.loc[train_dates], dates, info


def configure(planner, info, X_train, features, in_range=False, tsb42=False):
    """Options of the second review round: keep all plan features inside the range of
    the training history (penalty), and TSB with the standard constants 42 and 7."""
    if in_range:
        start = features.iloc[[-1]]  # features on the first plan day (history only)
        planner.range_lo = pd.concat([X_train, start]).min()
        planner.range_hi = pd.concat([X_train, start]).max()
    if tsb42:
        planner.tsb_decays = (42, 7)
        planner.tsb_start = (info["ctl42_start"], info["atl7_start"])
    return planner


def optimize(athlete_id, settings, target, seed, out, in_range=False, tsb42=False):
    t0 = time.time()
    model, scaler, athlete, features, X_train, dates, info = setup(athlete_id, settings)
    planner = ParametrizedPlanner(model=model, athlete=athlete, features=features,
                                  scaler=scaler, start_date=dates[0], target=target)
    planner.reference = info["pred_start"]  # objective = predicted change (same optimum)
    configure(planner, info, X_train, features, in_range, tsb42)
    plan = planner.generate(seed=seed)
    X_plan = planner._compute_features(plan)
    lo, hi = X_train.min(), X_train.max()
    if in_range:
        lo, hi = planner.range_lo, planner.range_hi
    outside = [c for c in X_plan.columns
               if (X_plan[c] < lo[c] - 1e-9).any() or (X_plan[c] > hi[c] + 1e-9).any()]
    res = {**info, "target": target, "seed": seed, **planner.result,
           "features_outside_training_range": outside, "seconds": time.time() - t0}
    d = out / athlete_id / target
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"result_seed{seed}.json", "w") as f:
        json.dump(res, f, indent=2)
    pd.to_pickle({"plan": plan, "X_plan": X_plan}, d / f"plan_seed{seed}.pkl")
    return res


@click.command()
@click.option("--settings", "settings_path", default="athlete_settings_new.json")
@click.option("--tag", default="new")
@click.option("--seeds", default="0,1,2")
@click.option("--athletes", default=None)
@click.option("--targets", default="metric,fitness_fatigue")
@click.option("--n_jobs", default=10, type=int)
@click.option("--in_range", is_flag=True, help="penalize plans outside the training range")
@click.option("--tsb42", is_flag=True, help="TSB = CTL42 - ATL7 instead of CTL45 - ATL15")
def main(settings_path, tag, seeds, athletes, targets, n_jobs, in_range, tsb42):
    with open(settings_path) as f:
        settings = json.load(f)
    out = Path("results_revision/plans") / tag
    out.mkdir(parents=True, exist_ok=True)
    ids = athletes.split(",") if athletes else list(settings)
    # several seeds for the model-based objective (stability); TSB is smooth -> one seed
    targets = targets.split(",")
    jobs = [(a, "metric", int(s)) for a in ids for s in seeds.split(",") if "metric" in targets]
    jobs += [(a, "fitness_fatigue", 0) for a in ids if "fitness_fatigue" in targets]
    # skip runs that already have a result (allows restarting with more workers)
    jobs = [(a, t, s) for a, t, s in jobs if not (out / a / t / f"result_seed{s}.json").exists()]
    print(f"{len(jobs)} runs to do")
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(optimize)(a, settings, t, s, out, in_range, tsb42) for a, t, s in jobs
    )
    pd.DataFrame(res).to_csv(out / f"runs_{'_'.join(targets)}.csv", index=False)


if __name__ == "__main__":
    main()
