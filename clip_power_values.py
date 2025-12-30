from src.cycling.data import load_workouts_from_csv
import numpy as np
from pathlib import Path

ATHLETE_ID_PAPER = {
    1: "00b8b415-0abd-42d6-ac3e-0d122ba63fc3",
    2: "0066cbd9-2072-472f-8018-2e320f0b2e99",
    3: "f33781e2-ed4f-416a-acf9-ce7e45e89068",
    4: "f4c77db8-8ea5-43fe-b6c2-c4f0eb4b5d90",
    5: "f4db7965-6fba-4a5f-bc5c-173f18f46a4a",
    6: "f57cfdb4-60d0-44d6-8ce0-aa8028486b8c",
    7: "f5b8bfcf-b234-42aa-8f6b-ba9a339b6088",
    8: "f6de9502-3834-4f42-9e69-2f65bb40e40e",
    9: "f7b0272c-2d40-43b2-bebb-6dd8d5ca40f8",
    10: "f7de0204-86ec-4a10-93be-86d66d9e0430",
    11: "f833a933-2128-422f-8a5d-af9292e15312",
    12: "f8f34c9a-2649-497f-8e81-653e4c9712dd",
    13: "fa83ecc3-c206-4ec2-8331-38b7d34a4291",
    14: "fc6700f2-65af-4116-8e70-3c9d7c9c56d8",
    15: "fd1a5707-9b3a-41e5-8b29-db754d4ccec8",
    16: "fde35fe9-5c6c-4c46-a3af-bfcff42eef13",
    17: "ff6f5c3f-ba34-4cbf-baf1-2fa9660fa24f",
    18: "internal_1",
}


def clip_power_values(id, threshold=3000, set_value=1500):
    workout_data = load_workouts_from_csv(f"data/opendata_{id}")
    path = Path(f"data/opendata_{id}_clipped")
    path.mkdir(parents=True, exist_ok=True)
    for i, workout in enumerate(workout_data):
        if workout.data_frame is None or "power" not in workout.data_frame.columns:
            continue
        power_values = workout.data_frame["power"].values
        clipped_power_values = np.where(
            power_values > threshold, set_value, power_values
        )
        workout.data_frame["power"] = clipped_power_values
        workout.data_frame.to_csv(path / f"workout_{i+1}.csv", index=True)


if __name__ == "__main__":
    for _, id in ATHLETE_ID_PAPER.items():
        clip_power_values(id)
