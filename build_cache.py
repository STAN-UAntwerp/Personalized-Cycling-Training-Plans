"""
Parse every (clipped) workout of the 18 modelling athletes once and store compact
summaries in `cache/`, so that the performance metric and the training features can
be rebuilt quickly (and under alternative settings for sensitivity analyses).

Per athlete, `cache/<athlete_id>.pkl` holds a dict with
  workouts : DataFrame, one row per workout (date, moving seconds, NP, mean power,
             number of valid HR samples)
  hr_hist  : int32 array (n_workouts x 300), 1-bpm histogram of HR samples, used for
             time-in-zone and for HR percentiles over arbitrary periods
  efforts  : DataFrame of one-minute efforts from `Workout.all_efforts` (fixed)
  efforts_legacy : same, from `Workout.all_efforts_legacy` (submitted version)

Usage: uv run python build_cache.py [--n_jobs 10]
"""

import json
import os
from pathlib import Path

import click
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.cycling.data import Workout

CACHE_DIR = Path("cache")
N_HR_BINS = 300


def legacy_efforts(workout):
    """Submitted (misaligned) extraction, only kept for reproduction; it slices by
    timestamp and fails on workouts whose timestamps are not monotonic."""
    try:
        return workout.all_efforts_legacy()
    except KeyError:
        return []


def summarise_workout(path: str, clip_power: bool = False) -> dict | None:
    df = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True,
        usecols=lambda c: c in ("timestamp", "power", "heart_rate") or c.startswith("Unnamed"),
    )
    if df.empty or "power" not in df:
        return None
    if clip_power:  # same rule as clip_power_values.py
        df["power"] = np.where(df["power"] > 3000, 1500, df["power"])
    workout = Workout(df)
    hr = df["heart_rate"].to_numpy(dtype=float) if "heart_rate" in df else np.array([])
    hr = hr[~np.isnan(hr)]
    hist = np.bincount(
        np.clip(np.floor(hr).astype(int), 0, N_HR_BINS - 1), minlength=N_HR_BINS
    ).astype(np.int32)
    has_power = "power" in df and not df["power"].isna().all()
    return {
        "file": os.path.basename(path),
        "date": workout.date,
        "start": df.index[0],
        "rows": df.shape[0],
        "normalized_power": workout.compute_normalized_power() if has_power else 0.0,
        "average_power": df["power"].mean() if has_power else np.nan,
        "n_hr": int(len(hr)),
        "hr_hist": hist,
        "efforts": workout.all_efforts(),
        "efforts_legacy": legacy_efforts(workout),
    }


def build_athlete(athlete_id: str, validation: bool = False) -> str:
    out = CACHE_DIR / f"{athlete_id}.pkl"
    if out.exists():
        return f"{athlete_id}: cached"
    # validation athletes are only available unclipped -> clip in memory
    directory = Path(f"data/opendata_{athlete_id}" + ("" if validation else "_clipped"))
    files = sorted(f for f in os.listdir(directory) if f.endswith(".csv"))
    records = [summarise_workout(str(directory / f), clip_power=validation) for f in files]
    records = [r for r in records if r is not None]
    records.sort(key=lambda r: r["start"])

    workouts = pd.DataFrame(
        [
            {k: r[k] for k in ("file", "date", "start", "rows", "normalized_power",
                               "average_power", "n_hr")}
            for r in records
        ]
    )
    workouts["date"] = pd.to_datetime(workouts["date"])
    hr_hist = np.stack([r["hr_hist"] for r in records])

    def efforts_frame(key):
        rows = []
        for w_idx, r in enumerate(records):
            for minute_idx, e in enumerate(r[key]):
                rows.append(
                    (w_idx, e.get("minute", minute_idx), e["heart_rate"], e["power"])
                )
        frame = pd.DataFrame(rows, columns=["workout", "minute", "heart_rate", "power"])
        frame["date"] = workouts["date"].to_numpy()[frame["workout"].to_numpy()]
        return frame

    pd.to_pickle(
        {
            "workouts": workouts,
            "hr_hist": hr_hist,
            "efforts": efforts_frame("efforts"),
            "efforts_legacy": efforts_frame("efforts_legacy"),
        },
        out,
    )
    return f"{athlete_id}: {len(records)} workouts"


VALIDATION_ATHLETES = ["V1", "V2", "V3", "V4"]  # V1-V4 in Table 6


@click.command()
@click.option("--n_jobs", default=10, type=int)
@click.option("--validation", is_flag=True, help="Cache the lab-validation athletes.")
@click.option("--settings", "settings_path", default="athlete_settings.json")
def main(n_jobs, validation, settings_path):
    CACHE_DIR.mkdir(exist_ok=True)
    if validation:
        for msg in Parallel(n_jobs=4)(
            delayed(build_athlete)(a, True) for a in VALIDATION_ATHLETES
        ):
            print(msg)
        return
    with open(settings_path) as f:
        athlete_ids = list(json.load(f).keys())
    # largest athletes first for better load balancing
    athlete_ids.sort(
        key=lambda a: -sum(
            e.stat().st_size for e in os.scandir(f"data/opendata_{a}_clipped")
        )
    )
    for msg in Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(build_athlete)(a) for a in athlete_ids
    ):
        print(msg)


if __name__ == "__main__":
    main()
