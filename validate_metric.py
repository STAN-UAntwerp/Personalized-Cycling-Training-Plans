from src.cycling.data import load_workouts_from_csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.cycling.performance import high_intensity_performance

QUALITY_ATHLETE_IDS = [
    "V1",
    "V2",
    "V3",
    "V4",
]

min_regression_points = 50
filepath = Path("results/validation")
filepath.mkdir(parents=True, exist_ok=True)
graphpath = Path("graphs/validation")
graphpath.mkdir(parents=True, exist_ok=True)


def intensity_performance(i):
    athlete_id = QUALITY_ATHLETE_IDS[i]
    global min_regression_points
    window_weeks = 4

    workouts = load_workouts_from_csv(f"data/opendata_{athlete_id}_clipped")

    efforts = []
    hrs_all = []
    for workout in workouts:
        if workout.data_frame is None or "heart_rate" not in workout.data_frame.columns:
            continue
        hrs = workout.data_frame["heart_rate"].dropna().values
        hrs_all.extend(hrs[hrs > 0])
        efforts_workout = workout.all_efforts()
        efforts.extend(efforts_workout)

    return_HR = np.percentile(hrs_all, 60)
    HR_range = (return_HR - 15, return_HR + 15)

    intensity_performance_series, amount_of_efforts_series = high_intensity_performance(
        efforts,
        HR_range=HR_range,
        return_HR=return_HR,
        resting_HR=50,
        regression_window=window_weeks,
        min_points=min_regression_points,
        proportion_to_cut=0.2,
    )

    global filepath

    intensity_performance_series.to_csv(filepath / f"{athlete_id}.csv", index=True)
    amount_of_efforts_series.to_csv(filepath / f"{athlete_id}_efforts.csv", index=True)

    plt.style.use("seaborn-v0_8-paper")
    plt.figure(figsize=(6.8, 3.8))
    plt.plot(
        intensity_performance_series,
        marker="o",
        label="Trimmed Mean performance",
        color="blue",
        linewidth=0.5,
        markersize=1,
    )
    # plt.plot(
    #     intensity_performance_top_series,
    #     marker="o",
    #     label="Top Effort performance",
    #     color="orange",
    #     linewidth=0.5,
    #     markersize=1,
    # )
    plt.xlabel("Date")
    plt.ylabel("Predicted Power (watts)")
    plt.title(f"High-intensity performance Metric Over Time ({athlete_id})")
    plt.grid(True)
    plt.legend()
    plt.savefig(f"graphs/validation/{athlete_id}_{min_regression_points}pts.png")
    plt.close()


def compare_to_test_data(athlete_index: int):
    athlete_id = QUALITY_ATHLETE_IDS[athlete_index]
    performance_metric = pd.read_csv(
        f"results/validation/{athlete_id}.csv", parse_dates=True, index_col=0
    )

    lactate_data = pd.read_csv(
        f"results/validation/lactate_tests.csv", parse_dates=["date"]
    )
    lactate_data_athlete = lactate_data[lactate_data["athlete_id"] == athlete_id]
    tests = lactate_data_athlete[["date", "power_lt1"]].copy()
    tests["metric"] = performance_metric.reindex(tests["date"]).values

    print(tests)

    print(f"Athlete {athlete_id} comparison:\n====================")

    for i in range(1, tests.shape[0]):
        date = tests.iloc[i]["date"].date()
        power_lt1_rel_change = (
            tests.iloc[i]["power_lt1"] - tests.iloc[i - 1]["power_lt1"]
        ) / tests.iloc[i - 1]["power_lt1"]
        metric_rel_change = (
            tests.iloc[i]["metric"] - tests.iloc[i - 1]["metric"]
        ) / tests.iloc[i - 1]["metric"]

        print(
            f"Date: {date}, LT1 Power Change: {power_lt1_rel_change:.2%}, Predicted Metric Change: {metric_rel_change:.2%}"
        )


if __name__ == "__main__":
    for i in range(len(QUALITY_ATHLETE_IDS)):
        intensity_performance(i)
        compare_to_test_data(i)
