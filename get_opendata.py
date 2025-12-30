from pathlib import Path
from opendata import OpenData
from datetime import datetime
import pandas as pd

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
ftp_dict = {}
for athlete_id in QUALITY_ATHLETE_IDS:
    athlete = od.get_remote_athlete(athlete_id)
    athlete.store_locally()

    # Store workout files locally
    dir_path = Path(f"opendata/data/{athlete_id}")
    target_path = Path(f"data/opendata_{athlete_id}")
    target_path.mkdir(parents=True, exist_ok=True)
    i = 1
    for file in dir_path.glob("*.csv"):
        workout = pd.read_csv(file)
        workout = workout[["secs", "power", "hr"]]
        datetime_parts = file.stem.split("_")
        start_timestamp = pd.Timestamp(
            year=int(datetime_parts[0]),
            month=int(datetime_parts[1]),
            day=int(datetime_parts[2]),
            hour=int(datetime_parts[3]),
            minute=int(datetime_parts[4]),
            second=int(datetime_parts[5]),
        )
        workout.index = [start_timestamp + pd.to_timedelta(workout["secs"], unit="s")]
        workout = workout.drop(columns=["secs"])
        workout.columns = ["power", "heart_rate"]
        workout.to_csv(target_path / f"workout_{i}.csv")
        i += 1

    # get FTP data from athlete rides
    metadata = athlete.metadata["RIDES"]
    ftp_dict_athlete = {}
    for date, ride in metadata.items():
        if date < "2000/01/01 00:00:00 UTC":
            continue
        try:
            ftp = float(ride["METRICS"]["a_coggan_np"][0]) / float(
                ride["METRICS"]["a_coggan_if"][0]
            )
            date = datetime.strptime(date, "%Y/%m/%d %H:%M:%S UTC")
            ftp_dict_athlete[date] = ftp
        except KeyError:
            continue
    ftp_dict[athlete_id] = ftp_dict_athlete


# Convert to DataFrame for analysis
df_list = []
for athlete_id, ftp_data in ftp_dict.items():
    for date, ftp in ftp_data.items():
        row = {"athlete_id": athlete_id, "date": date, "FTP": ftp}
        df_list.append(row)

ftp_df = pd.DataFrame(df_list)
ftp_df.sort_values("date", inplace=True)

import json

with open("athlete_settings.json", "r") as f:
    athlete_settings = json.load(f)

for athlete_id in QUALITY_ATHLETE_IDS:
    athlete_data = ftp_df[ftp_df["athlete_id"] == athlete_id]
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
