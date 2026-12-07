"""
Control plans and checks of the prescriptive step (second review round, Reviewer 1).
For every athlete, with the same RaFFLE model as in run_plans.py (trained on the data
before the plan), the predicted PO@HR_target at the end of the plan is computed for

* the training actually performed (reference, as in Table 11)
* the optimized plans (three seeds; results_revision/plans/new)
* a constant plan: no load change, 2 rest days, duration SD 1 h and the athlete's own
  recent polarization (median PI28 of the last 8 weeks, limited to the bounds)
* 500 random plans with parameters drawn uniformly within the bounds of Table 4
* the optimized plan (seed 0) with 10 other seeds for the sampled daily durations

and the number of features outside the range of the training history, and TSB with the
standard time constants (CTL42 - ATL7).

Usage: uv run python plan_checks.py
Output: results_revision/plans/new/plan_checks.csv
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, "src/cycling")
from prescribe import ParametrizedPlanner  # noqa: E402

from run_plans import configure, setup  # noqa: E402

SETTINGS = json.load(open("athlete_settings_new.json"))
NUMBER = {a: i + 1 for i, a in enumerate(SETTINGS)}
PLANS = Path("results_revision/plans/new")
N_RANDOM = 500
BOUNDS = [(-0.1, 0.1), (0.5, 2.5), (1.0, 3.99), (1.0, 2.5)]


def check(athlete_id):
    warnings.filterwarnings("ignore")
    model, scaler, athlete, features, X_train, dates, info = setup(athlete_id, SETTINGS)
    planner = ParametrizedPlanner(model=model, athlete=athlete, features=features,
                                  scaler=scaler, start_date=dates[0], target="metric")
    configure(planner, info, X_train, features, in_range=True, tsb42=True)
    lo, hi = planner.range_lo, planner.range_hi

    def evaluate(x):
        plan = planner.params_to_plan(np.asarray(x))
        X_plan = planner._compute_features(plan)
        pred = float(model.predict(scaler.transform(X_plan.iloc[[-1]]))[-1])
        outside = int(((X_plan < lo - 1e-9) | (X_plan > hi + 1e-9)).any().sum())
        return pred, outside, planner.tsb(plan)

    n = len(dates) // 7
    opt = [json.load(open(PLANS / athlete_id / "metric" / f"result_seed{s}.json")) for s in range(3)]
    opt_eval = [evaluate(r["x"]) for r in opt]
    pi_recent = float(np.clip(X_train["polarisation_28"].iloc[-56:].median(), 1.0, 2.5))
    const = evaluate([0.0] * n + [1.0] * n + [2.0] * n + [pi_recent] * n)
    rng = np.random.default_rng(0)
    rand = [evaluate(np.concatenate([rng.uniform(lo_, hi_, n) for lo_, hi_ in BOUNDS]))
            for _ in range(N_RANDOM)]
    rand_pred = np.array([r[0] for r in rand])
    rand_in = np.array([r[1] == 0 for r in rand])
    seeds = []
    for k in range(1, 11):
        planner.duration_seed = k
        seeds.append(evaluate(opt[0]["x"])[0])
    planner.duration_seed = 0
    tsb42 = Path("results_revision/plans/new_tsb42") / athlete_id / "fitness_fatigue" / "result_seed0.json"
    tsb_plan = json.load(open(tsb42 if tsb42.exists() else PLANS / athlete_id / "fitness_fatigue" / "result_seed0.json"))
    ref = info["pred_actual_end"]
    return {
        "athlete": NUMBER[athlete_id], "athlete_id": athlete_id,
        "observed_end": info["observed_end"], "pred_actual": ref,
        "opt_mean": np.mean([o[0] for o in opt_eval]),
        "opt_seed0": opt_eval[0][0],
        "opt_outside_seed0": opt_eval[0][1],
        "opt_tsb42": np.mean([o[2] for o in opt_eval]),
        "tsbplan_tsb42": evaluate(tsb_plan["x"])[2],
        "tsbplan_pred": evaluate(tsb_plan["x"])[0],
        "actual_tsb42": info["tsb42_actual_end"],
        "const_pred": const[0], "const_outside": const[1], "const_tsb42": const[2],
        "pi_recent": pi_recent,
        "random_median": np.median(rand_pred), "random_p95": np.percentile(rand_pred, 95),
        "random_max": rand_pred.max(),
        "random_share_above_actual": (rand_pred > ref).mean(),
        "random_share_in_range": rand_in.mean(),
        "random_in_range_max": rand_pred[rand_in].max() if rand_in.any() else np.nan,
        "opt_rank_vs_random": (rand_pred < opt_eval[0][0]).mean(),
        "duration_seed_min": min(seeds), "duration_seed_max": max(seeds),
        "duration_seed_range": max(seeds) - min(seeds),
        "duration_seed_mean": float(np.mean(seeds)),
        "tsb_plan_source": "new_tsb42" if tsb42.exists() else "new",
    }


if __name__ == "__main__":
    rows = Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 8)(
        delayed(check)(a) for a in SETTINGS)
    df = pd.DataFrame(rows).sort_values("athlete")
    df.to_csv(PLANS / "plan_checks.csv", index=False)
    pd.set_option("display.width", 260)
    print(df.drop(columns="athlete_id").round(2).to_string(index=False))
