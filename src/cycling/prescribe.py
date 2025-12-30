from __future__ import annotations
from datetime import datetime
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import minimize, differential_evolution

from dataclasses import dataclass, field
from sklearn.base import BaseEstimator
from typing import Callable, Any, Optional

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

try:
    from pilot import RaFFLE
except ImportError:
    print("Could not import pilot.")
    RaFFLE = None

from data import load_workouts_from_csv

import sys
from pathlib import Path

# Add the root directory to the Python path
root_dir = Path(__file__).parent.parent.parent
sys.path.insert(0, str(root_dir))

with open("athlete_settings.json", "r") as f:
    ATHLETE_SETTINGS = json.load(f)

type Data = dict[str, Any]


def fitness(tss: np.ndarray, decay: float) -> np.ndarray:
    fitness = np.zeros_like(tss)
    exp = np.exp(-1 / decay)
    fitness[0] = tss[0]
    for i in range(1, len(tss)):
        fitness[i] = tss[i] + fitness[i - 1] * exp
    return fitness


def fatigue(tss: np.ndarray, decay: float) -> np.ndarray:
    return fitness(tss, decay)


def chronic_intensity_load(intensities: np.ndarray, decay: float) -> np.ndarray:
    intensities_clean = np.nan_to_num(intensities, nan=0.0)
    cil = np.zeros_like(intensities_clean)
    exp = np.exp(-1 / decay)
    cil[0] = 1000 * intensities_clean[0]
    for i in range(1, len(intensities_clean)):
        cil[i] = 1000 * intensities_clean[i] * (1 - exp) + cil[i - 1] * exp
    return cil


def polarisation_func(time_in_zone: np.ndarray, window: int) -> np.ndarray:
    time_z1 = time_in_zone[:, 0]
    time_z2 = time_in_zone[:, 1]
    time_z3 = time_in_zone[:, 2]

    time_z1_rolling = (
        pd.Series(time_z1).rolling(window=window, min_periods=1).sum().to_numpy()
    )
    time_z2_rolling = (
        pd.Series(time_z2).rolling(window=window, min_periods=1).sum().to_numpy()
    )
    time_z3_rolling = (
        pd.Series(time_z3).rolling(window=window, min_periods=1).sum().to_numpy()
    )

    total_time_rolling = time_z1_rolling + time_z2_rolling + time_z3_rolling

    # Avoid division by zero or very small values - require minimum training time
    # time_in_zone is in seconds, so 360 seconds = 0.1 hours minimum
    min_time_threshold = 360
    proportion_z1 = np.where(
        total_time_rolling > min_time_threshold,
        time_z1_rolling / total_time_rolling,
        0.0,
    )
    proportion_z2 = np.where(
        total_time_rolling > min_time_threshold,
        time_z2_rolling / total_time_rolling,
        0.0,
    )
    proportion_z3 = np.where(
        total_time_rolling > min_time_threshold,
        time_z3_rolling / total_time_rolling,
        0.0,
    )

    # Avoid log of very small or negative values
    # Add small epsilon to prevent division by zero in log calculation
    min_proportion_threshold = 0.01  # Minimum 1% of time in a zone
    with np.errstate(divide="ignore", invalid="ignore"):
        polarisation_z2_nonzero = 2 + (
            np.log10(
                np.maximum(
                    proportion_z1
                    * proportion_z3
                    / np.maximum(proportion_z2, min_proportion_threshold),
                    1e-10,
                )
            )
        )
        polarisation_z2_zero = 2 + (
            np.log10(np.maximum(proportion_z1 * (proportion_z3 - 0.01) / 0.01, 1e-10))
        )

    polarisation = np.where(
        proportion_z2 > min_proportion_threshold,
        polarisation_z2_nonzero,
        polarisation_z2_zero,
    )
    polarisation = np.where(proportion_z3 == 0, 0.0, polarisation)
    polarisation = np.where(proportion_z1 < proportion_z3, float("nan"), polarisation)
    polarisation = np.where(
        total_time_rolling <= min_time_threshold, float("nan"), polarisation
    )

    polarisation = np.nan_to_num(polarisation, nan=0.0)

    return polarisation


@dataclass
class Athlete:
    id: str
    LT1_HR: float
    ftp: float
    data: Data  # historical training data (need tss, durations and time in zone; possibly all workout data)
    fitfat_presets: dict = field(
        default_factory=lambda: {
            "fitness": 45.0,
            "fatigue": 15.0,
        }
    )

    def cumulative_load_bound(self) -> float:
        tss_series = pd.Series(self.data["tss"])
        tss_rolling = tss_series.rolling(window=21, min_periods=1).sum()
        return np.percentile(tss_rolling, 90) * 1.1

    def set_data_from_workouts(self, start_date: datetime, end_date: datetime) -> None:
        workout_data = list(load_workouts_from_csv(f"data/opendata_{self.id}_clipped"))

        workout_data_dict = {}
        for workout in workout_data:
            date = workout.date
            if date not in workout_data_dict:
                workout_data_dict[date] = []
            workout_data_dict[date].append(workout)

        workout_dates = workout_data_dict.keys()
        workout_date_range = pd.date_range(
            start=min(workout_dates), end=max(workout_dates), freq="D"
        )

        tss_history = np.zeros(len(workout_date_range))
        durations_history = np.zeros(len(workout_date_range))
        time_in_zone_history = np.zeros((len(workout_date_range), 3))

        for i, date in enumerate(workout_date_range):
            if date.date() in workout_data_dict:
                workouts_on_date = workout_data_dict[date.date()]
                # Sum TSS for multiple workouts on same day
                tss_history[i] = sum(
                    workout.compute_tss(ftp=self.ftp) for workout in workouts_on_date
                )
                # Sum durations for multiple workouts on same day
                durations_history[i] = sum(
                    workout.data_frame.shape[0] / 3600 for workout in workouts_on_date
                )
                # Get time in zone for workouts
                for workout in workouts_on_date:
                    time_in_zone_history[i, 0] += workout.data_frame[
                        workout.data_frame["heart_rate"] < self.LT1_HR
                    ].shape[0]
                    time_in_zone_history[i, 1] += workout.data_frame[
                        (self.LT1_HR <= workout.data_frame["heart_rate"])
                        & (workout.data_frame["heart_rate"] < self.LT1_HR / 0.9)
                    ].shape[0]
                    time_in_zone_history[i, 2] += workout.data_frame[
                        workout.data_frame["heart_rate"] >= self.LT1_HR / 0.9
                    ].shape[0]

        tss_history = tss_history[
            (workout_date_range.date >= start_date)
            & (workout_date_range.date <= end_date)
        ]
        durations_history = durations_history[
            (workout_date_range.date >= start_date)
            & (workout_date_range.date <= end_date)
        ]
        time_in_zone_history = time_in_zone_history[
            (workout_date_range.date >= start_date)
            & (workout_date_range.date <= end_date)
        ]

        self.data = {
            "tss": tss_history,
            "durations": durations_history,
            "time_in_zone": time_in_zone_history,
        }
        return None


@dataclass
class Plan:
    athlete: Athlete
    dates: pd.DatetimeIndex
    duration: np.ndarray  # n_weeks x 1 array of daily durations in hours
    tss: np.ndarray  # n_weeks x 1 array of daily TSS
    time_in_zone: (
        np.ndarray
    )  # n_weeks x 3 array of proportion of time in zone aggregated weekly

    def plot(self, path: Optional[Path] = None) -> None:
        import matplotlib.pyplot as plt

        plt.style.use("seaborn-v0_8-paper")

        _, axs = plt.subplots(3, 1, figsize=(6.8, 5), dpi=300)

        axs[0].bar(
            [x + 0.5 for x in range(len(self.duration))],
            self.duration,
            color="#b07c59",
            zorder=2,
        )
        axs[0].set_ylabel("Duration (hours)")
        axs[0].grid(axis="y")
        axs[0].set_xticks(range(0, len(self.dates) + 1, 7))
        axs[0].set_xticklabels([])
        axs[0].set_xlim(0, len(self.duration))

        axs[1].bar(
            [x + 0.5 for x in range(len(self.tss))], self.tss, color="#095aaa", zorder=2
        )
        axs[1].set_ylabel("Training Load (TSS)")
        axs[1].grid(axis="y")
        axs[1].set_xticks(range(0, len(self.dates) + 1, 7))
        axs[1].set_xticklabels([])
        for label in axs[1].get_xticklabels():
            label.set_x(label.get_position()[0] + 0.5)
        axs[1].set_xlim(0, len(self.tss))

        for week_id in range(8):
            self.time_in_zone[week_id] /= self.time_in_zone[week_id].sum()
            for count, offset in enumerate([0.1, 0.4, 0.7]):
                rects = axs[2].bar(
                    week_id + offset,
                    self.time_in_zone[week_id][count],
                    width=0.2,
                    color=["#698e5e", "#fcca28", "#b7384d"][count],
                    zorder=2,
                )
                axs[2].bar_label(rects, labels=[f"Z{count+1}"], padding=2, fontsize=6)

        axs[2].set_ylabel("Proportion in Zone")
        axs[2].set_xticks(range(8))
        axs[2].set_xticklabels([])
        axs[2].set_xticks([i + 0.5 for i in range(8)], minor=True)
        axs[2].set_xticklabels([f"week {i+1}" for i in range(8)], minor=True)
        axs[2].set_ylim(0, 1)
        axs[2].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        axs[2].grid(axis="y")
        axs[2].set_xlim(0, 8)
        plt.tight_layout()
        plt.savefig(
            f"{path}/training_plan_{self.athlete.id}.png"
            if path is not None
            else f"training_plan_{self.athlete.id}.png"
        )
        plt.close()

    def to_dict(self) -> dict:
        return {
            "athlete_id": self.athlete.id,
            "dates": self.dates.strftime("%Y-%m-%d").tolist(),
            "duration_hours": self.duration.tolist(),
            "tss": self.tss.tolist(),
            "time_in_zone": self.time_in_zone.tolist(),
        }

    def save(self, path: Optional[Path] = None) -> None:
        plan_dict = self.to_dict()
        with open(
            (
                path / f"training_plan_{self.athlete.id}.json"
                if path is not None
                else f"training_plan_{self.athlete.id}.json"
            ),
            "w",
        ) as f:
            json.dump(plan_dict, f, indent=4)


class ParametrizedPlanner:

    def __init__(
        self,
        model: BaseEstimator,  # trained regression model
        athlete: Athlete,
        features: pd.DataFrame,  # features used during model training, before scaling
        scaler: StandardScaler,
        start_date: datetime = None,
        amount_of_weeks: int = 8,
        rest_days: list = None,  # list containing which days of the week are rest days (0=Monday, 6=Sunday)
        target: str = "metric",
    ):
        self.model = model
        self.athlete = athlete
        self.features = features
        self.scaler = scaler
        self.dates = (
            pd.date_range(start=start_date, periods=amount_of_weeks * 7)
            if start_date
            else pd.date_range(
                features.index.max() + 1, periods=amount_of_weeks * 7
            )  # default to 8 weeks after final training date
        )
        self.rest_days = rest_days if rest_days else []
        self.target = target

    def _optimize_intensities_for_durations(
        self,
        daily_durations: np.ndarray,
        target_intensity_week: float,
    ) -> np.ndarray:
        n_days = (daily_durations > 0).sum()

        # Handle case where all days are rest days
        if n_days == 0:
            return np.zeros_like(daily_durations)

        daily_durations_positive = daily_durations[daily_durations > 0]
        intensity_upper_bounds = np.where(
            daily_durations_positive > 1.0, 0.9 ** (daily_durations_positive - 1.0), 1.0
        )
        bounds = [(0.3, ub) for ub in intensity_upper_bounds]

        # Use deterministic initial guess based on durations
        # Seed based on sum of durations for consistency
        seed = int(daily_durations_positive.sum() * 1000) % 2**31
        rng = np.random.RandomState(seed)
        initial_intensities = rng.normal(
            loc=target_intensity_week, scale=0.2, size=n_days
        )
        # Clip between 0.3 and 1.0
        initial_intensities = np.clip(initial_intensities, 0.3, 1.0)
        # Adjust to match weighted average
        current_weighted_avg = (
            np.dot(initial_intensities, daily_durations_positive)
            / daily_durations_positive.sum()
        )
        if current_weighted_avg > 0:
            initial_intensities *= target_intensity_week / current_weighted_avg
            initial_intensities = np.clip(initial_intensities, 0.3, 1.0)

        def weighted_average_constraint(intensities: np.ndarray) -> float:
            return (
                np.dot(intensities, daily_durations_positive)
                / daily_durations_positive.sum()
                - target_intensity_week
            )

        def objective(intensities: np.ndarray) -> float:
            sorted_indices_duration = np.argsort(daily_durations_positive)
            sorted_intensities = intensities[sorted_indices_duration]

            penalty = 0.0
            for i in range(1, len(sorted_intensities)):
                if sorted_intensities[i] < sorted_intensities[i - 1]:
                    penalty += (sorted_intensities[i - 1] - sorted_intensities[i]) ** 2

            return penalty

        result = minimize(
            objective,
            initial_intensities,
            bounds=bounds,
            method="SLSQP",
            constraints=[
                {
                    "type": "eq",
                    "fun": weighted_average_constraint,
                }
            ],
            options={
                "disp": False,
                "maxiter": 200,
                "ftol": 1e-6,
            },
        )

        optimized_intensities = np.zeros_like(daily_durations)
        optimized_intensities[daily_durations > 0] = result.x

        return optimized_intensities

    def _update_week_in_plan(
        self,
        week_index: int,
        plan: Plan,
        load_increase: list[float],
        duration_standard_deviation: list[float],
        amount_of_rest_days: list[int],
        polarisation: list[float],
        cumulative_load_bound: float,
    ) -> None:
        previous_week_tss = (
            plan.tss[week_index * 7 - 7 : week_index * 7].sum()
            if week_index > 0
            else self.features["ctl_45"].loc[self.dates[0] - pd.Timedelta(1, "D")] * 7
        )
        this_week_tss = min(
            previous_week_tss * (1 + load_increase[week_index]),
            cumulative_load_bound / 3,
        )
        if this_week_tss < 50 and self.target == "metric":
            this_week_tss = cumulative_load_bound / 6

        if this_week_tss == 0:
            plan.tss[week_index * 7 : (week_index + 1) * 7] = 0.0
            plan.duration[week_index * 7 : (week_index + 1) * 7] = 0.0
            plan.time_in_zone[week_index, :] = 0.0
            return

        proportion_zone_1 = 0.75
        proportion_zone_2 = 0.1875 / (
            10 ** (polarisation[week_index] - 2) + 0.75
        )  # translation of polarisation to zone proportions
        proportion_zone_3 = 1 - proportion_zone_1 - proportion_zone_2
        plan.time_in_zone[week_index, 0] = proportion_zone_1
        plan.time_in_zone[week_index, 1] = proportion_zone_2
        plan.time_in_zone[week_index, 2] = proportion_zone_3

        intensity_week = 1.05 * (
            proportion_zone_1 * 0.6 + proportion_zone_2 * 0.85 + proportion_zone_3 * 1.1
        )

        duration_minutes_mean = (
            this_week_tss
            / (intensity_week**2 * 100)
            / (7 - amount_of_rest_days[week_index])
            * 60
        )

        # Generate daily durations with variability
        # Use seeded random state for deterministic behavior during optimization
        rng = np.random.RandomState(week_index)  # Deterministic based on week
        daily_durations_minutes = rng.normal(
            loc=duration_minutes_mean,
            scale=duration_standard_deviation[week_index]
            * 60,  # update hours to minutes
            size=7 - amount_of_rest_days[week_index],
        )
        daily_durations = (
            np.clip(daily_durations_minutes, 60, None) / 60
        )  # convert to hours
        if (
            daily_durations.sum()
            != duration_minutes_mean * (7 - amount_of_rest_days[week_index]) / 60
        ):
            daily_durations *= (
                duration_minutes_mean
                * (7 - amount_of_rest_days[week_index])
                / 60
                / daily_durations.sum()
            )

        rest_days = range(0, 7, 7 // amount_of_rest_days[week_index])[
            : amount_of_rest_days[week_index]
        ]
        for i in rest_days:
            daily_durations = np.insert(daily_durations, i, 0.0)

        plan.duration[week_index * 7 : (week_index + 1) * 7] = daily_durations

        intensities = self._optimize_intensities_for_durations(
            daily_durations,
            intensity_week,
        )

        plan.tss[week_index * 7 : (week_index + 1) * 7] = (
            100 * daily_durations * intensities**2
        )

    def _convert_day_params_to_plan(
        self,
        load_increase: list[float],
        duration_standard_deviation: list[float],
        amount_of_rest_days: list[int],
        polarisation: list[float],
    ) -> Plan:
        n = len(self.dates)
        plan = Plan(
            athlete=self.athlete,
            dates=self.dates,
            duration=np.zeros(n),
            tss=np.zeros(n),
            time_in_zone=np.zeros((n // 7, 3)),
        )

        athlete = self.athlete
        cumulative_load_bound = athlete.cumulative_load_bound()

        for i in range(len(self.dates) // 7):
            self._update_week_in_plan(
                week_index=i,
                plan=plan,
                load_increase=load_increase,
                duration_standard_deviation=duration_standard_deviation,
                amount_of_rest_days=amount_of_rest_days,
                polarisation=polarisation,
                cumulative_load_bound=cumulative_load_bound,
            )

        return plan

    def _extend_feature_column(
        self,
        col: str,
        X_new: pd.DataFrame,
        combined_tss: np.ndarray,
        combined_durations: np.ndarray,
        combined_intensities: np.ndarray,
        combined_time_in_zone: np.ndarray,
        plan: Plan,
    ) -> None:
        """
        Extend a single feature column using combined historical + new data.

        Args:
            col: Feature column name
            X_new: DataFrame to fill
            combined_*: Full arrays including historical + new data
            new_data_start_idx: Index where new data begins in combined arrays
        """
        new_data_start_idx = -X_new.shape[0]
        plan_tss = plan.tss
        plan_intensities = combined_intensities[new_data_start_idx:]
        plan_durations = plan.duration

        match col.split("_")[0]:
            case "ctl":
                if col == "ctl_change_45":
                    last_hist_ctl = self.features["ctl_45"].loc[
                        pd.Timestamp(self.dates[0])
                    ]
                else:
                    last_hist_ctl = self.features[col].loc[pd.Timestamp(self.dates[0])]
                new_ctl = np.zeros(len(plan_tss))
                exp = np.exp(-1 / int(col.split("_")[-1]))
                new_ctl[0] = plan_tss[0] * (1 - exp) + last_hist_ctl * exp
                for i in range(1, len(plan_tss)):
                    new_ctl[i] = plan_tss[i] * (1 - exp) + new_ctl[i - 1] * exp
                if col == "ctl_change_45":
                    shifted_ctl = np.concatenate(
                        [
                            self.features["ctl_45"].loc[: pd.Timestamp(self.dates[0])],
                            new_ctl[:-7],
                        ]
                    )[-len(new_ctl) :]
                    X_new[col] = (new_ctl - shifted_ctl) / shifted_ctl
                else:
                    X_new[col] = new_ctl

            case "atl":
                if col == "atl_change_15":
                    last_hist_atl = self.features["atl_15"].loc[
                        pd.Timestamp(self.dates[0])
                    ]
                else:
                    last_hist_atl = self.features[col].loc[pd.Timestamp(self.dates[0])]
                new_atl = np.zeros(len(plan_tss))
                exp = np.exp(-1 / int(col.split("_")[-1]))
                new_atl[0] = plan_tss[0] * (1 - exp) + last_hist_atl * exp
                for i in range(1, len(plan_tss)):
                    new_atl[i] = plan_tss[i] * (1 - exp) + new_atl[i - 1] * exp
                if col == "atl_change_15":
                    shifted_atl = np.concatenate(
                        [
                            self.features["atl_15"].loc[: pd.Timestamp(self.dates[0])],
                            new_atl[:-7],
                        ]
                    )[-len(new_atl) :]
                    X_new[col] = (new_atl - shifted_atl) / shifted_atl
                else:
                    X_new[col] = new_atl

            case "cdl":
                last_hist_cdl = self.features[col].loc[
                    pd.Timestamp(self.dates[0]) - pd.Timedelta(days=1)
                ]
                new_cdl = np.zeros(len(plan_tss))
                exp = np.exp(-1 / int(col.split("_")[-1]))
                plan_durations_minutes = plan_durations * 60
                new_cdl[0] = plan_durations_minutes[0] * (1 - exp) + last_hist_cdl * exp
                for i in range(1, len(plan_durations_minutes)):
                    new_cdl[i] = (
                        plan_durations_minutes[i] * (1 - exp) + new_cdl[i - 1] * exp
                    )
                X_new[col] = new_cdl

            case "adl":
                last_hist_adl = self.features[col].loc[
                    pd.Timestamp(self.dates[0]) - pd.Timedelta(days=1)
                ]
                new_adl = np.zeros(len(plan_tss))
                exp = np.exp(-1 / int(col.split("_")[-1]))
                plan_durations_minutes = plan_durations * 60
                new_adl[0] = plan_durations_minutes[0] * (1 - exp) + last_hist_adl * exp
                for i in range(1, len(plan_durations_minutes)):
                    new_adl[i] = (
                        plan_durations_minutes[i] * (1 - exp) + new_adl[i - 1] * exp
                    )
                X_new[col] = new_adl

            case "tss":
                param = col.split("_")[-1]
                if param[:3] == "lag":
                    lag = int(param.split("lag")[-1])
                    # Fix: properly handle lag indexing to include all necessary values
                    if lag > 0:
                        X_new[col] = combined_tss[
                            new_data_start_idx - lag : len(combined_tss) - lag
                        ]
                    else:
                        X_new[col] = combined_tss[new_data_start_idx:]
                else:
                    window = int(col.split("_")[-1])
                    convolved = np.convolve(
                        combined_tss, np.ones(window) / window, mode="valid"
                    )
                    X_new[col] = convolved[new_data_start_idx:]

            case "durations":
                window = int(col.split("_")[-1])
                convolved = np.convolve(
                    combined_durations, np.ones(window) / window, mode="valid"
                )
                X_new[col] = convolved[new_data_start_idx:]

            case "hourly_tss":
                window = int(col.split("_")[-1])
                hourly_tss = 100 * combined_intensities**2
                rolling = (
                    pd.Series(hourly_tss)
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .to_numpy()
                )
                X_new[col] = rolling[new_data_start_idx:]

            case "normalized_power":
                window = int(col.split("_")[-1])
                normalized_power = combined_intensities * self.athlete.ftp
                rolling = (
                    pd.Series(normalized_power)
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .to_numpy()
                )
                X_new[col] = rolling[new_data_start_idx:]

            case "cil":
                if col == "cil_change_45":
                    last_hist_cil = self.features["cil_45"].loc[
                        pd.Timestamp(self.dates[0])
                    ]
                else:
                    last_hist_cil = self.features[col].loc[pd.Timestamp(self.dates[0])]
                plan_intensities_clean = np.nan_to_num(plan_intensities, nan=0.0)
                new_cil = np.zeros(len(plan_intensities_clean))
                exp = np.exp(-1 / int(col.split("_")[-1]))
                new_cil[0] = (
                    1000 * plan_intensities_clean[0] * (1 - exp) + last_hist_cil * exp
                )
                for i in range(1, len(plan_intensities_clean)):
                    new_cil[i] = (
                        1000 * plan_intensities_clean[i] * (1 - exp)
                        + new_cil[i - 1] * exp
                    )
                if col == "cil_change_45":
                    shifted_cil = np.concatenate(
                        [
                            self.features["cil_45"].loc[: pd.Timestamp(self.dates[0])],
                            new_cil[:-7],
                        ]
                    )[-len(new_cil) :]
                    X_new[col] = (new_cil - shifted_cil) / shifted_cil
                else:
                    X_new[col] = new_cil

            case "polarisation":
                window = int(col.split("_")[-1])
                X_new[col] = polarisation_func(combined_time_in_zone, window)[
                    new_data_start_idx:
                ]

            case _:
                raise ValueError(f"Unknown feature: {col}")

    def _compute_features(
        self,
        plan: Plan,
    ) -> pd.DataFrame:
        if len(self.features) == 0:
            raise ValueError("Input DataFrame X is empty.")

        X_new = pd.DataFrame(columns=self.features.columns, index=self.dates)

        hist_tss = self.athlete.data["tss"]
        hist_durations = self.athlete.data["durations"]
        hist_intensities = np.full_like(hist_tss, float("nan"))
        hist_intensities[hist_durations > 0] = np.sqrt(
            hist_tss[hist_durations > 0] / hist_durations[hist_durations > 0]
        )
        hist_time_in_zone = self.athlete.data["time_in_zone"]

        new_intensities = np.full_like(plan.tss, float("nan"))
        new_intensities[plan.duration > 0] = np.sqrt(
            plan.tss[plan.duration > 0] / plan.duration[plan.duration > 0] / 100
        )
        new_time_in_zone = np.zeros((plan.duration.shape[0], 3))
        for week_idx in range(len(plan.dates) // 7):
            plan_week_polarisation = plan.time_in_zone[week_idx]
            for day_idx in range(7):
                if plan.duration[week_idx * 7 + day_idx] > 0:
                    duration_seconds = plan.duration[week_idx * 7 + day_idx] * 3600
                    new_time_in_zone[week_idx * 7 + day_idx, 0] = (
                        duration_seconds * plan_week_polarisation[0]
                    )
                    new_time_in_zone[week_idx * 7 + day_idx, 1] = (
                        duration_seconds * plan_week_polarisation[1]
                    )
                    new_time_in_zone[week_idx * 7 + day_idx, 2] = (
                        duration_seconds * plan_week_polarisation[2]
                    )

        # Combine historical and new data
        combined_tss = np.concatenate([hist_tss, plan.tss])
        combined_durations = np.concatenate([hist_durations, plan.duration])
        combined_intensities = np.concatenate(
            [
                hist_intensities,
                new_intensities,
            ]
        )
        combined_time_in_zone = np.concatenate(
            [
                hist_time_in_zone,
                new_time_in_zone,
            ],
        )

        for col in X_new.columns:
            self._extend_feature_column(
                col,
                X_new,
                combined_tss,
                combined_durations,
                combined_intensities,
                combined_time_in_zone,
                plan,
            )

        return X_new

    def _objective_function(self) -> Callable[[pd.DataFrame], np.ndarray]:
        if self.target not in ["metric", "fitness_fatigue"]:
            raise ValueError(f"Unknown target: {self.target}")

        def model_function(X: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
            return -self.model.predict(scaler.transform(X))[-1]

        def model_function_fitness_fatigue(
            tss_plan: pd.Series, starting_ctl: float = 0.0, starting_atl: float = 0.0
        ) -> np.ndarray:
            ctl_values = np.zeros_like(tss_plan.values)
            atl_values = np.zeros_like(tss_plan.values)
            exp_ctl = np.exp(-1.0 / 45.0)
            exp_atl = np.exp(-1.0 / 15.0)
            ctl_values[0] = tss_plan.values[0] * (1 - exp_ctl) + starting_ctl * exp_ctl
            atl_values[0] = tss_plan.values[0] * (1 - exp_atl) + starting_atl * exp_atl
            for i in range(1, len(tss_plan)):
                ctl_values[i] = (
                    tss_plan.values[i] * (1 - exp_ctl) + ctl_values[i - 1] * exp_ctl
                )
                atl_values[i] = (
                    tss_plan.values[i] * (1 - exp_atl) + atl_values[i - 1] * exp_atl
                )
            performance_values = ctl_values - atl_values
            return -performance_values[-1]

        if self.target == "fitness_fatigue":
            return model_function_fitness_fatigue
        return model_function

    def objective(self, x: np.ndarray) -> float:
        n = len(self.dates) // 7

        load_increase = x[:n]
        duration_std = x[n : 2 * n]
        amount_of_rest_days = np.round(x[2 * n : 3 * n]).astype(int)
        amount_of_rest_days = np.where(amount_of_rest_days > 3, 3, amount_of_rest_days)
        amount_of_rest_days = np.where(amount_of_rest_days < 1, 1, amount_of_rest_days)
        polarisation = x[3 * n : 4 * n]

        plan = self._convert_day_params_to_plan(
            load_increase,
            duration_std,
            amount_of_rest_days,
            polarisation,
        )

        model_func = self._objective_function()

        if self.target == "fitness_fatigue":
            last_ctl = self.features["ctl_45"].loc[pd.Timestamp(self.dates[0])]
            last_atl = self.features["atl_15"].loc[pd.Timestamp(self.dates[0])]
            return model_func(
                pd.Series(plan.tss), starting_ctl=last_ctl, starting_atl=last_atl
            )

        X_new = self._compute_features(plan)

        return model_func(X_new, self.scaler)

    def generate(self) -> Plan:

        n = len(self.dates) // 7

        bounds_load_increase = [
            (-0.1, 0.1)
        ] * n  # look at sources for realistic load increases
        bounds_duration_hours_std = [(0.5, 2.5)] * n
        bounds_amount_of_rest_days = [(1.0, 3.99)] * n
        bounds_polarisation = [
            (1.0, 2.5)
        ] * n  # this amounts to zone 3 being between 3.3333% and 20.2039% (zone 1 is fixed at 75%)

        bounds = (
            bounds_load_increase
            + bounds_duration_hours_std
            + bounds_amount_of_rest_days
            + bounds_polarisation
        )

        print("Starting optimization...")

        result = differential_evolution(
            func=self.objective,
            bounds=bounds,
            strategy="best1bin",
            maxiter=300,
            disp=True,
        )

        print("Optimization completed.")
        print(f"Expected performance (W): {-result.fun}")
        print(f"Optimal parameters:")
        print("Load Increase per Week:", result.x[:n])
        print("Duration Std Dev per Week:", result.x[n : 2 * n])
        print("Amount of Rest Days per Week:", np.round(result.x[2 * n : 3 * n]))
        print("Polarisation per Week:", result.x[3 * n : 4 * n])


def main(model: str, athlete_id: str, ftp: float = 330, target: str = "metric"):
    # get model results and date range for training data
    with open(f"models/{model}/{athlete_id}/result.json", "r") as f:
        model_results = json.load(f)
    date_range_training = model_results["date_range"]
    start_date = datetime.strptime(date_range_training["start_date"], "%Y-%m-%d").date()
    end_date = datetime.strptime(date_range_training["end_date"], "%Y-%m-%d").date()

    athlete = Athlete(
        id=athlete_id,
        LT1_HR=ATHLETE_SETTINGS[athlete_id]["75_HR"],
        ftp=ftp,
        data={},
    )
    athlete.set_data_from_workouts(start_date, end_date)

    # set up regressor
    params = model_results["model_params"]
    model_dict = {
        "lasso": Lasso,
        "random_forest": RandomForestRegressor,
        "xgboost": XGBRegressor,
        "raffle": RaFFLE,
    }
    regressor = model_dict[model](**params)

    X = pd.read_csv(
        f"models/{model}/{athlete_id}/features.csv", index_col=0, parse_dates=True
    )
    y = pd.read_csv(
        f"models/{model}/{athlete_id}/target.csv", index_col=0, parse_dates=True
    ).squeeze()
    X = X.loc[y.index]

    scaler = StandardScaler()
    scaler.fit(X)

    regressor.fit(scaler.transform(X), y)

    planner = ParametrizedPlanner(
        model=regressor,
        athlete=athlete,
        features=X,
        scaler=scaler,
        start_date=datetime.strptime(
            ATHLETE_SETTINGS[athlete_id]["date_range"][1], "%Y-%m-%d"
        ).date()
        - pd.Timedelta(weeks=8),
        amount_of_weeks=8,
        target=target,
    )

    path = Path(f"plans/{model}/{athlete_id}/{target}")
    path.mkdir(parents=True, exist_ok=True)

    # Generate a training plan
    plan = planner.generate()
    plan.plot(path=path)
    plan.save(path=path)

    # Plot the predictions over time
    plt.figure(figsize=(6.8, 2.5), dpi=300)
    plt.plot(
        pd.to_datetime(y.loc[plan.dates[-1] - pd.Timedelta(days=112) :].index),
        y.loc[plan.dates[-1] - pd.Timedelta(days=112) :].values,
        label="Performance metric",
        color="#095aaa",
        linewidth=1,
    )
    plt.plot(
        pd.to_datetime(y.loc[plan.dates[-1] - pd.Timedelta(days=112) :].index),
        regressor.predict(
            scaler.transform(X.loc[plan.dates[-1] - pd.Timedelta(days=112) :])
        ),
        label="Modeled performance metric",
        color="#698e5e",
        linewidth=1,
        linestyle="dashed",
    )
    plt.plot(
        pd.to_datetime(plan.dates),
        regressor.predict(scaler.transform(planner._compute_features(plan))),
        label="Planned performance metric",
        color="#7a6fa1",
        linewidth=2,
    )
    plt.xticks(
        [
            pd.to_datetime(plan.dates[-1] - pd.Timedelta(days=84)),
            pd.to_datetime(plan.dates[-1] - pd.Timedelta(days=56)),
            pd.to_datetime(plan.dates[-1] - pd.Timedelta(days=28)),
        ],
        ["day 28", "day 56", "day 84"],
    )
    plt.xlim(
        pd.to_datetime(plan.dates[-1] - pd.Timedelta(days=112)),
        pd.to_datetime(plan.dates[-1]),
    )
    plt.ylabel("Predicted Power (W)")
    plt.legend(loc="upper left", fontsize=8)
    plt.grid()
    plt.tight_layout()
    plt.savefig(path / "predicted_performance_plan.png")
    plt.close()

    historical_ctl = np.zeros_like(athlete.data["tss"])
    historical_atl = np.zeros_like(athlete.data["tss"])
    exp_ctl = np.exp(-1.0 / 45.0)
    exp_atl = np.exp(-1.0 / 15.0)
    historical_ctl[0] = athlete.data["tss"][0]
    historical_atl[0] = athlete.data["tss"][0]
    for i in range(1, len(athlete.data["tss"])):
        historical_ctl[i] = (
            athlete.data["tss"][i] * (1 - exp_ctl) + historical_ctl[i - 1] * exp_ctl
        )
        historical_atl[i] = (
            athlete.data["tss"][i] * (1 - exp_atl) + historical_atl[i - 1] * exp_atl
        )
    historical_performance = historical_ctl - historical_atl

    combined_tss = np.concatenate(
        [
            athlete.data["tss"][: -len(planner.dates)],
            plan.tss,
        ]
    )
    combined_tss[combined_tss != combined_tss] = 0.0
    ctl_values = np.zeros_like(combined_tss)
    atl_values = np.zeros_like(combined_tss)
    exp_ctl = np.exp(-1.0 / 45.0)
    exp_atl = np.exp(-1.0 / 15.0)
    ctl_values[0] = combined_tss[0]
    atl_values[0] = combined_tss[0]
    for i in range(1, len(combined_tss)):
        ctl_values[i] = combined_tss[i] * (1 - exp_ctl) + ctl_values[i - 1] * exp_ctl
        atl_values[i] = combined_tss[i] * (1 - exp_atl) + atl_values[i - 1] * exp_atl
    performance_values = ctl_values - atl_values

    plt.figure(figsize=(10, 5))
    plt.plot(
        pd.date_range(
            start=planner.dates[1] - pd.Timedelta(days=len(performance_values)),
            periods=len(performance_values),
        ),
        performance_values,
        label="Predicted Performance (TSB)",
        color="orange",
    )
    plt.plot(
        pd.date_range(
            start=planner.dates[1] - pd.Timedelta(days=len(performance_values)),
            periods=len(performance_values),
        ),
        historical_performance,
        label="Historical Performance (TSB)",
        color="green",
    )
    plt.xlabel("Date")
    plt.ylabel("TSB")
    plt.title("Predicted Performance Over Time (TSB Model)")
    plt.legend()
    plt.grid()
    plt.savefig(path / "predicted_performance_tsb_plan.png")
    plt.close()


if __name__ == "__main__":
    MODELS = {
        "lasso": [2, 3, 4, 6, 9, 10, 11, 12, 13, 14, 17, 18],
        "random_forest": [5, 8, 16],
        "raffle": [1, 7, 15],
        "xgboost": [],
    }
    ATHLETE_ID_PAPER = {
        1: "0066cbd9-2072-472f-8018-2e320f0b2e99",
        2: "00b8b415-0abd-42d6-ac3e-0d122ba63fc3",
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

    import warnings

    warnings.filterwarnings("ignore")
    for i, id in ATHLETE_ID_PAPER.items():
        model = (
            "lasso"
            if i in MODELS["lasso"]
            else (
                "random_forest"
                if i in MODELS["random_forest"]
                else "xgboost" if i in MODELS["xgboost"] else "raffle"
            )
        )
        ftp = ATHLETE_SETTINGS[id]["calculated_ftp"]
        for target in ["metric", "fitness_fatigue"]:
            main(model=model, athlete_id=id, ftp=ftp, target=target)
