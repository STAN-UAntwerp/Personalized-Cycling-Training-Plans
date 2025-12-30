from cycling.data import load_workouts_from_csv
import pandas as pd
import matplotlib.pyplot as plt
import json

from cycling.performance import high_intensity_performance

with open("athlete_settings.json", "r") as f:
    ATHLETE_SETTINGS = json.load(f)

low_intensity = True
min_regression_points = 50
HR_range = [160, 200]
return_HR = 180
filepath = f"results/intensity_metric"

if low_intensity:
    min_regression_points = 120
    filepath = "all_intensity_metric"

import json


def intensity_performance(i):
    athlete_id = list(ATHLETE_SETTINGS.keys())[i]
    return_HR = ATHLETE_SETTINGS[athlete_id]["return_HR"]
    HR_range = [return_HR - 15, return_HR + 15]
    global min_regression_points
    window_weeks = 4

    workouts = load_workouts_from_csv(f"data/opendata_{athlete_id}_clipped")

    efforts = []
    for workout in workouts:
        efforts_workout = workout.all_efforts()
        efforts.extend(efforts_workout)

    intensity_performance_series, _ = high_intensity_performance(
        efforts,
        HR_range=HR_range,
        return_HR=return_HR,
        resting_HR=50,
        regression_window=window_weeks,
        min_points=min_regression_points,
        proportion_to_cut=0.2,
    )

    global filepath

    intensity_performance_series.to_csv(
        f"results/{filepath}_{athlete_id}.csv", index=True
    )

    plt.figure(figsize=(10, 5))
    plt.plot(
        intensity_performance_series,
        marker="o",
        label="Trimmed Mean performance",
        color="blue",
        linewidth=0.5,
        markersize=1,
    )
    plt.xlabel("Date")
    plt.ylabel("Predicted Power (watts)")
    plt.title(
        f"High-intensity performance Metric Over Time ({athlete_id}, hr range: {int(HR_range[0])}-{int(HR_range[1])} bpm)"
    )
    plt.grid(True)
    plt.savefig(f"graphs/{filepath}_{athlete_id}_{min_regression_points}pts.png")
    plt.close()


if __name__ == "__main__":
    for i in range(len(ATHLETE_SETTINGS)):
        intensity_performance(i)
