"""
Checks on the rolling-origin evaluation for the second review round (Reviewer 1).

1. Feature ablation: each ML model with all 12 features vs the same model with the
   training load features only (CTL/ATL and their changes; no intensity, duration or
   polarization features). Run first:
   uv run python rolling_origin_evaluation.py --tag ablation_load --settings athlete_settings_new.json \
       --models lasso_load,random_forest_load,xgboost_load,raffle_load
2. Later origins only (>= 365 labelled training days), since tuning at the first origins
   uses few validation days.
3. Leave out Athlete 2 (sensitivity analysis reported in the paper).
4. Selected Lasso penalties.

Usage: uv run python round2_prediction_checks.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyze_rolling_origin import boot_geo_ratio

BASE = Path("results_revision/rolling_origin")
OUT = BASE / "round2_checks"
OUT.mkdir(parents=True, exist_ok=True)
SETTINGS = json.load(open("athlete_settings_new.json"))
NUMBER = {a: i + 1 for i, a in enumerate(SETTINGS)}
MODELS = ["lasso", "random_forest", "xgboost", "raffle"]


def load(tag):
    fc = pd.read_pickle(BASE / tag / "forecasts.pkl")
    fc = fc[(fc["mode"] == "level") | (fc["method"] == "persistence")]
    return fc


def mae_table(fc):
    e = (fc["y"] - fc["pred"]).abs()
    return fc.assign(e=e).groupby(["athlete_id", "method"])["e"].mean().unstack()


def compare(mae, a, b):
    """Model a versus reference b over athletes."""
    r = (mae[a] / mae[b]).dropna()
    g, lo, hi = boot_geo_ratio(r.to_numpy())
    p = stats.wilcoxon(mae.loc[r.index, a], mae.loc[r.index, b]).pvalue
    return {"model": a, "reference": b, "n": len(r),
            "MAE_model": mae.loc[r.index, a].mean(), "MAE_ref": mae.loc[r.index, b].mean(),
            "mean_gain_pct": 100 * (1 - mae.loc[r.index, a].mean() / mae.loc[r.index, b].mean()),
            "geo_ratio": g, "lo": lo, "hi": hi, "wins": int((r < 1).sum()), "wilcoxon_p": p}


def main():
    pd.set_option("display.width", 220)
    fc = load("new")
    mae = mae_table(fc)

    # 3. Athlete 2 and leaving it out
    a2 = [a for a in SETTINGS if NUMBER[a] == 2][0]
    print("Athlete 2 MAE:\n", mae.loc[a2].round(2).to_string())
    rows = [compare(mae.drop(index=a2), m, ref) for m in MODELS + ["fitness_only", "fitness_fatigue"]
            for ref in ["persistence"]]
    loo = pd.DataFrame(rows)
    print("\nWithout Athlete 2:\n", loo.round(3).to_string(index=False))

    # 2. later origins only
    late = fc[fc["n_train"] >= 365]
    mae_late = mae_table(late)
    rows = [compare(mae_late, m, "persistence") for m in MODELS + ["fitness_only", "fitness_fatigue"]]
    rows += [compare(mae_late, m, "fitness_only") for m in MODELS]
    late_df = pd.DataFrame(rows)
    print(f"\nOrigins with >= 365 training days: {late.groupby('athlete_id').origin.nunique().sum()} "
          f"origins, {late.athlete_id.nunique()} athletes, "
          f"{late[late.method == 'persistence'].shape[0]} test days")
    print(late_df.round(3).to_string(index=False))

    # 4. Lasso penalties
    las = fc[fc["method"] == "lasso"].drop_duplicates(["athlete_id", "origin_id"])
    print("\nLasso alpha selected (origins):\n", las["params"].str.extract(r"'alpha': ([\d.]+)")[0]
          .value_counts().to_string())

    # 1. ablation
    out = {"without_athlete2": loo, "late_origins": late_df}
    if (BASE / "ablation_load" / "forecasts.pkl").exists():
        ab = load("ablation_load")
        mae_ab = mae_table(ab[ab["method"].str.endswith("_load")])
        both = mae.join(mae_ab, how="inner")
        rows = [compare(both, m, f"{m}_load") for m in MODELS]
        rows += [compare(both, f"{m}_load", "persistence") for m in MODELS]
        rows += [compare(both, f"{m}_load", "fitness_only") for m in MODELS]
        abl = pd.DataFrame(rows)
        print("\nAblation (all features vs load features only):\n", abl.round(3).to_string(index=False))
        out["ablation"] = abl
        both.rename(index=NUMBER).sort_index().round(2).to_csv(OUT / "ablation_per_athlete.csv")
    for k, v in out.items():
        v.to_csv(OUT / f"{k}.csv", index=False)


if __name__ == "__main__":
    main()
