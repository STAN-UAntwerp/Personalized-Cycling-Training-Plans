import os
import click
import pandas as pd
from datetime import datetime
from progress.bar import ChargingBar

from src.cycling.model import Data, Model, evaluate
from src.cycling.data import load_workouts_from_csv


import json

with open("athlete_settings.json", "r") as f:
    ATHLETE_SETTINGS = json.load(f)


@click.command()
@click.option(
    "--model",
    type=click.Choice(
        ["lasso", "random_forest", "xgboost", "raffle"], case_sensitive=False
    ),
    default="lasso",
    help="Name of the model to evaluate.",
)
@click.option(
    "--athlete_index",
    type=int,
    default=None,
)
@click.option(
    "--all_athletes",
    is_flag=True,
    default=False,
    help="Evaluate the model on all athletes.",
)
def main(model, athlete_index, all_athletes):
    if not all_athletes and athlete_index is not None:
        athlete_id = list(ATHLETE_SETTINGS.keys())[athlete_index]
        workout_progress_bar = ChargingBar(
            "Loading workouts",
            max=len(os.listdir(f"data/opendata_{athlete_id}")),
        )
        workouts = load_workouts_from_csv(
            f"data/opendata_{athlete_id}_clipped", workout_progress_bar
        )
        workout_progress_bar.finish()
        data = {
            "workouts": [workout for workout in workouts],
            "ftp": ATHLETE_SETTINGS.get(athlete_id, {}).get("calculated_ftp"),
        }
        start_date, end_date = ATHLETE_SETTINGS.get(
            athlete_id,
        ).get("date_range")
        date_range = (
            datetime.strptime(start_date, "%Y-%m-%d").date() if start_date else None,
            datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else None,
        )
        model_obj = Model(
            model_name=model,
            model_params={},
            athlete_id=athlete_id,
            data=data,
            date_range=date_range,
            cross_validation_k=10,
            identifier=datetime.now(),
            metric="all_intensity_performance",  # intensity_performance or composite_performance OR all_intensity_performance
        )
        evaluate(model_obj, save=True)
    elif all_athletes:
        for i in range(len(ATHLETE_SETTINGS)):
            athlete_id = list(ATHLETE_SETTINGS.keys())[i]
            print(f"Evaluating athlete {athlete_id} ({i+1}/{len(ATHLETE_SETTINGS)})")
            workout_progress_bar = ChargingBar(
                "Loading workouts",
                max=len(os.listdir(f"data/opendata_{athlete_id}")),
            )
            workouts = load_workouts_from_csv(
                f"data/opendata_{athlete_id}_clipped", workout_progress_bar
            )
            workout_progress_bar.finish()
            data = {
                "workouts": [workout for workout in workouts],
                "ftp": ATHLETE_SETTINGS.get(athlete_id, {}).get("calculated_ftp"),
            }
            start_date, end_date = ATHLETE_SETTINGS.get(
                athlete_id,
            ).get("date_range")
            date_range = (
                (
                    datetime.strptime(start_date, "%Y-%m-%d").date()
                    if start_date
                    else None
                ),
                datetime.strptime(end_date, "%Y-%m-%d").date() if end_date else None,
            )
            model_obj = Model(
                model_name=model,
                model_params={},
                athlete_id=athlete_id,
                data=data,
                date_range=date_range,
                cross_validation_k=10,
                identifier=datetime.now(),
                metric="all_intensity_performance",  # intensity_performance or composite_performance OR all_intensity_performance
            )
            evaluate(model_obj, save=True)
    else:
        print("Please provide either --athlete_index or --all_athletes flag.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
