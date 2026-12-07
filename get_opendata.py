from pathlib import Path
from opendata import OpenData
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import os

from cycling.data import load_workouts_from_csv, plot_steady_state_efforts

QUALITY_ATHLETE_IDS = [
    "00b8b415-0abd-42d6-ac3e-0d122ba63fc3",
    "0066cbd9-2072-472f-8018-2e320f0b2e99",
    "f33781e2-ed4f-416a-acf9-ce7e45e89068",
    "fc6700f2-65af-4116-8e70-3c9d7c9c56d8",
    "fd1a5707-9b3a-41e5-8b29-db754d4ccec8",
    "fde35fe9-5c6c-4c46-a3af-bfcff42eef13",
    "ff6f5c3f-ba34-4cbf-baf1-2fa9660fa24f",
    "f4c77db8-8ea5-43fe-b6c2-c4f0eb4b5d90",
    "f4db7965-6fba-4a5f-bc5c-173f18f46a4a",
    "f57cfdb4-60d0-44d6-8ce0-aa8028486b8c",
    "f6de9502-3834-4f42-9e69-2f65bb40e40e",
    "f5b8bfcf-b234-42aa-8f6b-ba9a339b6088",
    "fa83ecc3-c206-4ec2-8331-38b7d34a4291",
    "f7de0204-86ec-4a10-93be-86d66d9e0430",
    "f7b0272c-2d40-43b2-bebb-6dd8d5ca40f8",
    "f833a933-2128-422f-8a5d-af9292e15312",
    "f8f34c9a-2649-497f-8e81-653e4c9712dd",
]

od = OpenData()
athlete_id = "00b8b415-0abd-42d6-ac3e-0d122ba63fc3"
all_athlete_critical_powers = {}
for athlete_id in QUALITY_ATHLETE_IDS:
    athlete_critical_powers = {}
    athlete = od.get_remote_athlete(athlete_id)
    metadata = athlete.metadata["RIDES"]
    for date, ride in metadata.items():
        if date < "2000/01/01 00:00:00 UTC":
            continue
        critical_powers = {}
        try:
            critical_powers["FTP"] = float(ride["METRICS"]["a_coggan_np"][0]) / float(
                ride["METRICS"]["a_coggan_if"][0]
            )
            critical_powers["20m"] = float(ride["METRICS"]["20m_critical_power"])
            critical_powers["30m"] = float(ride["METRICS"]["30m_critical_power"])
            critical_powers["60m"] = float(ride["METRICS"]["60m_critical_power"])
            date = datetime.strptime(date, "%Y/%m/%d %H:%M:%S UTC")
            athlete_critical_powers[date] = critical_powers
        except KeyError:
            continue
    all_athlete_critical_powers[athlete_id] = athlete_critical_powers

# Convert to DataFrame for analysis
df_list = []
for athlete_id, critical_powers in all_athlete_critical_powers.items():
    for date, powers in critical_powers.items():
        row = {"athlete_id": athlete_id, "date": date, **powers}
        df_list.append(row)

cp_df = pd.DataFrame(df_list)
cp_df.sort_values("date", inplace=True)
print(cp_df.head())

import matplotlib.pyplot as plt
import json

# Load athlete FTPs from settings
try:
    with open("athlete_settings.json", "r") as f:
        athlete_settings = json.load(f)
except FileNotFoundError:
    athlete_settings = {}

path = Path("FTP_investigation")
path.mkdir(exist_ok=True)

# Create plots
for athlete_id in QUALITY_ATHLETE_IDS:
    ftp = 0
    if athlete_id in athlete_settings and "ftp" in athlete_settings[athlete_id]:
        ftp = athlete_settings[athlete_id]["ftp"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    durations = ["FTP", "20m", "30m", "60m"]

    for idx, duration in enumerate(durations):
        ax = axes[idx // 2, idx % 2]

        athlete_data = cp_df[cp_df["athlete_id"] == athlete_id]
        if not athlete_data.empty:
            ax.plot(
                athlete_data["date"],
                athlete_data[duration],
                marker="o",
                alpha=0.6,
            )
            ax.axhline(
                y=ftp, color="r", linestyle="--", linewidth=2, label=f"FTP: {ftp}W"
            )

        # Set y-axis limits and ticks based on data range
        if not athlete_data.empty:
            y_min = max(0, athlete_data[duration].min() - 50)
            y_max = max(ftp + 10, athlete_data[duration].max() + 50)
            ax.set_ylim(y_min, y_max)
            ax.set_yticks(np.arange(int(y_min), int(y_max) + 1, 50))

        ax.set_xlabel("Date", fontsize=11)
        ax.set_ylabel("Power (W)", fontsize=11)
        ax.set_title(
            f"{duration} Critical Power Over Time", fontsize=12, fontweight="bold"
        )
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="both", which="major", labelsize=10)

    plt.tight_layout()
    plt.savefig(
        path / f"{athlete_id}_critical_power_analysis.png", dpi=300, bbox_inches="tight"
    )
    plt.close()

for athlete_id in QUALITY_ATHLETE_IDS:
    athlete_data = cp_df[cp_df["athlete_id"] == athlete_id]
    date_range = athlete_settings[athlete_id]["date_range"]
    start_date = datetime.strptime(date_range[0], "%Y-%m-%d")
    end_date = datetime.strptime(date_range[1], "%Y-%m-%d")
    athlete_date_range = athlete_data["date"].between(
        start_date,
        end_date,
    )
    athlete_data_date_range = athlete_data[athlete_date_range]
    ftp_mean = athlete_data_date_range["FTP"].mean()
    print(
        f"Athlete {athlete_id} - Mean FTP from {start_date} to {end_date}: {ftp_mean:.2f}W"
    )
    athlete_settings[athlete_id]["calculated_ftp"] = ftp_mean
with open("athlete_settings.json", "w") as f:
    json.dump(athlete_settings, f, indent=4)
# import json

# with open("athlete_yob.json", "w") as f:
#     json.dump(athlete_yob, f, indent=4)

# athlete = od.get_remote_athlete(athlete_id)
# athlete.store_locally()
# athlete = od.get_local_athlete(athlete_id)
# activities = athlete.activities()
# os.mkdir(f"data/opendata_{athlete_id}")
# i = 1
# for activity in list(activities):
#     date = datetime.strptime(activity.metadata["date"], "%Y/%m/%d %H:%M:%S UTC")
#     if date.year < 2000:  # skip invalid dates
#         continue
#     timestamps = [date + timedelta(seconds=secs) for secs in activity.data.secs]
#     power_data = activity.data.power
#     hr_data = activity.data.hr
#     altitude_data = activity.data.alt
#     workout_df = pd.DataFrame(
#         {
#             "power": power_data,
#             "heart_rate": hr_data,
#             "altitude": altitude_data,
#         }
#     )
#     workout_df.set_index(pd.DatetimeIndex(timestamps), inplace=True)
#     if len(workout_df) == 0:
#         continue
#     elif np.nansum(power_data) == 0:
#         continue
#     elif np.nansum(hr_data) == 0:
#         continue
#     else:
#         print(f"Saved workout {i} with power and heart rate data.")
#         workout_df.to_csv(f"data/opendata_{athlete_id}/workout_{i}.csv")
#         i += 1
