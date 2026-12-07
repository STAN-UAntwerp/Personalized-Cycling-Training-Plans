"""
One pass over all workouts for the second review round (Reviewer 1):

* lag-aware efforts: the same one-minute efforts, but HR is paired with the rolling
  power of 30 s earlier (extra delay of the HR response), for the metric sensitivity;
* power cap: number of samples that were capped (power > 3000 W -> 1500 W, so the
  value 1500 W in the clipped files), and the normalized power of each affected
  workout with these samples set to missing instead of 1500 W.

Output: cache/round2/<athlete_id>.pkl with
  efforts_lag30 : DataFrame like cache["efforts"] (same workout index)
  cap           : DataFrame, one row per workout (file, n, n_capped, np, np_missing)

Usage: uv run python round2_data_pass.py [--n_jobs 8]
"""

import json
import os
from pathlib import Path

import click
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from build_cache import VALIDATION_ATHLETES
from src.cycling.data import Workout

OUT = Path("cache/round2")
LAG = 30


def read(path, validation):
    df = pd.read_csv(path, index_col=0, parse_dates=True,
                     usecols=lambda c: c in ("timestamp", "power", "heart_rate") or c.startswith("Unnamed"))
    if df.empty or "power" not in df:
        return None
    if validation:  # same rule as clip_power_values.py
        df["power"] = np.where(df["power"] > 3000, 1500, df["power"])
    return df


def run(athlete_id, validation=False):
    out = OUT / f"{athlete_id}.pkl"
    if out.exists():
        return f"{athlete_id}: done"
    cache = pd.read_pickle(f"cache/{athlete_id}.pkl")
    directory = Path(f"data/opendata_{athlete_id}" + ("" if validation else "_clipped"))
    rows, cap = [], []
    for w_idx, w in cache["workouts"].iterrows():  # same order and index as the cache
        df = read(directory / w["file"], validation)
        workout = Workout(df)
        for e in workout.all_efforts(power_lag=LAG):
            rows.append((w_idx, e["minute"], e["heart_rate"], e["power"]))
        capped = (df["power"] == 1500).to_numpy()
        np_missing = np.nan
        if capped.any():
            Workout_missing = Workout(df.assign(power=df["power"].where(~capped)))
            np_missing = Workout_missing.compute_normalized_power()
        cap.append({"file": w["file"], "date": w["date"], "n": int(df["power"].notna().sum()),
                    "n_capped": int(capped.sum()), "np": w["normalized_power"],
                    "np_missing": np_missing})
    efforts = pd.DataFrame(rows, columns=["workout", "minute", "heart_rate", "power"])
    efforts["date"] = cache["workouts"]["date"].to_numpy()[efforts["workout"].to_numpy()]
    pd.to_pickle({"efforts_lag30": efforts, "cap": pd.DataFrame(cap)}, out)
    return f"{athlete_id}: {len(cap)} workouts"


@click.command()
@click.option("--n_jobs", default=8, type=int)
def main(n_jobs):
    OUT.mkdir(parents=True, exist_ok=True)
    ids = list(json.load(open("athlete_settings_new.json")))
    ids.sort(key=lambda a: -sum(e.stat().st_size for e in os.scandir(f"data/opendata_{a}_clipped")))
    jobs = [(a, False) for a in ids] + [(a, True) for a in VALIDATION_ATHLETES]
    for msg in Parallel(n_jobs=n_jobs, verbose=5)(delayed(run)(a, v) for a, v in jobs):
        print(msg)


if __name__ == "__main__":
    main()
