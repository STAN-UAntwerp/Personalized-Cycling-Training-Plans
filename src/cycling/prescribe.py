from __future__ import annotations
from datetime import datetime, time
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
from pipeline import polarisation_index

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


def _polarisation_index_fast(zones: np.ndarray, window: int) -> np.ndarray:
    """NumPy version of pipeline.polarisation_index(...).fillna(0) (identical values,
    including the edge cases), used inside the optimization loop for speed."""
    csum = np.vstack([np.zeros((1, 3)), np.cumsum(zones, axis=0)])
    idx = np.arange(1, len(zones) + 1)
    sums = csum[idx] - csum[np.maximum(idx - window, 0)]
    total = sums.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total[:, None] > 0, sums / total[:, None], 0.0)
        z1, z2, z3 = p[:, 0], p[:, 1], p[:, 2]

        def log_part(arg):
            out = np.log10(arg)
            return np.where(np.isfinite(out), out, 0.0)

        pi = np.where(z2 == 0, 2 + log_part(z1 * (z3 - 0.01) / 0.01), 2 + log_part(z1 * z3 / z2))
    pi = np.where(z3 == 0, 0.0, pi)
    pi = np.where(z1 < z3, 0.0, pi)  # undefined -> 0, as fillna(0)
    return pi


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

    def set_data_from_daily(self, daily: pd.DataFrame, last_date) -> None:
        """History up to and including `last_date` (the day before the plan starts)
        from the daily summaries of pipeline.daily_training (same TSS and time in
        zone as used for the model features). Time in zone is stored in seconds."""
        d = daily.loc[:last_date]
        self.data = {
            "tss": d["tss"].to_numpy(),
            "durations": d["duration"].to_numpy(),
            "time_in_zone": d[["z1", "z2", "z3"]].to_numpy() * 3600,
        }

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
        self.reference = 0.0  # see _objective_function (metric target)
        # second review round (all defaults keep the original behaviour):
        self.duration_seed = 0  # seed offset of the sampled daily durations
        self.range_lo = None  # if set (Series per feature), plans that leave the range
        self.range_hi = None  # [range_lo, range_hi] are penalized (metric target)
        self.range_penalty = 1000.0  # W per unit of violation relative to the range width
        self.tsb_decays = (45, 15)  # time constants of TSB = CTL - ATL
        self.tsb_start = None  # (CTL, ATL) on the first plan day if other constants are used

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

        order = np.argsort(daily_durations_positive)

        def objective(intensities: np.ndarray) -> float:
            # penalty when a longer workout is more intense than a shorter one
            drops = np.diff(intensities[order])
            return float(np.sum(np.minimum(drops, 0.0) ** 2))

        # exact gradients of the penalty and the (linear) constraint; same problem and
        # solution as with SLSQP's finite differences, but much faster
        def objective_gradient(intensities: np.ndarray) -> np.ndarray:
            drops = np.minimum(np.diff(intensities[order]), 0.0)
            grad_sorted = np.zeros(len(order))
            grad_sorted[1:] += 2 * drops
            grad_sorted[:-1] -= 2 * drops
            grad = np.empty(len(order))
            grad[order] = grad_sorted
            return grad

        constraint_gradient = daily_durations_positive / daily_durations_positive.sum()

        result = minimize(
            objective,
            initial_intensities,
            jac=objective_gradient,
            bounds=bounds,
            method="SLSQP",
            constraints=[
                {
                    "type": "eq",
                    "fun": weighted_average_constraint,
                    "jac": lambda _: constraint_gradient,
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
            else self.features["ctl_45"].loc[self.dates[0]] * 7  # CTL on the day before the plan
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
        rng = np.random.RandomState(week_index + 1000 * self.duration_seed)  # deterministic per week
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

    def _load_on_plan_dates(self, base_col: str, daily_input: np.ndarray, decay: int) -> np.ndarray:
        """Exponentially weighted load (CTL/ATL/CIL/CDL/ADL) on the plan dates.
        As in model training, the feature on date d uses training up to d-1, so the
        planned training of day i enters the feature from day i+1 on."""
        start = self.features[base_col].loc[pd.Timestamp(self.dates[0])]  # up to dates[0]-1
        exp = np.exp(-1 / decay)
        values = np.empty(len(daily_input))
        values[0] = start
        load = start
        for i in range(len(daily_input) - 1):
            load = daily_input[i] * (1 - exp) + load * exp
            values[i + 1] = load
        return values

    def _change_on_plan_dates(self, base_col: str, values: np.ndarray) -> np.ndarray:
        """Absolute 7-day change of a load feature on the plan dates (as in model.py)."""
        history = self.features[base_col].loc[: pd.Timestamp(self.dates[0]) - pd.Timedelta(days=1)]
        full = np.concatenate([history.to_numpy(), values])
        return values - full[-len(values) - 7 : -7]

    def _compute_features(self, plan: Plan) -> pd.DataFrame:
        """Model features on the plan dates, computed from the history before the plan
        (athlete.data, up to the day before the plan) and the planned training."""
        if len(self.features) == 0:
            raise ValueError("Input DataFrame X is empty.")
        X_new = pd.DataFrame(index=self.dates, columns=self.features.columns, dtype=float)

        intensity = np.zeros_like(plan.tss)
        on = plan.duration > 0
        intensity[on] = np.sqrt(plan.tss[on] / plan.duration[on] / 100)  # IF per day

        # planned time in zone (seconds) from the weekly zone proportions
        plan_zones = np.repeat(plan.time_in_zone[: len(plan.dates) // 7], 7, axis=0)
        plan_zones = plan_zones * (plan.duration * 3600)[:, None]
        n_hist = 60  # enough history for the 14- and 28-day polarization index
        zones = np.concatenate([self.athlete.data["time_in_zone"][-n_hist:], plan_zones])
        zones = pd.DataFrame(zones, columns=["z1", "z2", "z3"])

        inputs = {"ctl": plan.tss, "atl": plan.tss, "cil": 1000 * intensity,
                  "cdl": plan.duration * 60, "adl": plan.duration * 60}
        for col in X_new.columns:
            kind = col.split("_")[0]
            if kind in inputs:
                decay = int(col.split("_")[-1])
                base = f"{kind}_{decay}"
                values = self._load_on_plan_dates(base, inputs[kind], decay)
                X_new[col] = self._change_on_plan_dates(base, values) if "change" in col else values
            elif kind == "polarisation":
                window = int(col.split("_")[-1])
                pi = _polarisation_index_fast(zones.to_numpy(), window)
                # feature on date d uses days up to d-1
                X_new[col] = pi[n_hist - 1 : n_hist - 1 + len(self.dates)]
            else:
                raise ValueError(f"Unknown feature: {col}")
        return X_new

    def _objective_function(self) -> Callable[[pd.DataFrame], np.ndarray]:
        if self.target not in ["metric", "fitness_fatigue"]:
            raise ValueError(f"Unknown target: {self.target}")

        def model_function(X: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
            # only the prediction on the last plan day is the objective. It is expressed
            # relative to `self.reference` (the prediction at the start of the plan): the
            # optimum is the same, but SciPy's convergence rule (spread of the population
            # <= tol * |mean objective|) then refers to the predicted change instead of the
            # absolute power (~200 W), which otherwise stopped the search after a few
            # generations.
            return -(self.model.predict(scaler.transform(X.iloc[[-1]]))[-1] - self.reference)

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
            return -self.tsb(plan)

        X_new = self._compute_features(plan)

        value = model_func(X_new, self.scaler)
        if self.range_lo is not None:
            return value + self.range_penalty * self.range_violation(X_new)
        return value

    def range_violation(self, X_new: pd.DataFrame) -> float:
        """Sum over plan days and features of the distance outside [range_lo, range_hi],
        relative to the width of the range."""
        width = (self.range_hi - self.range_lo).replace(0, 1.0)
        below = (self.range_lo - X_new).clip(lower=0) / width
        above = (X_new - self.range_hi).clip(lower=0) / width
        return float(below.to_numpy().sum() + above.to_numpy().sum())

    def tsb(self, plan: Plan) -> float:
        """TSB = CTL - ATL on the last plan day (same day convention as the features),
        by default with the time constants 45 and 15 of the model features."""
        if self.tsb_start is None:
            ctl = self._load_on_plan_dates("ctl_45", plan.tss, 45)[-1]
            atl = self._load_on_plan_dates("atl_15", plan.tss, 15)[-1]
            return float(ctl - atl)
        values = []
        for start, decay in zip(self.tsb_start, self.tsb_decays):
            exp, load = np.exp(-1 / decay), start
            for t in plan.tss[:-1]:  # training up to the day before the last plan day
                load = t * (1 - exp) + load * exp
            values.append(load)
        return float(values[0] - values[1])

    def params_to_plan(self, x: np.ndarray) -> Plan:
        n = len(self.dates) // 7
        rest_days = np.clip(np.round(x[2 * n : 3 * n]).astype(int), 1, 3)
        return self._convert_day_params_to_plan(
            x[:n], x[n : 2 * n], rest_days, x[3 * n : 4 * n]
        )

    def generate(self, seed: int = 0, workers: int = 1) -> Plan:
        """Differential evolution over the weekly plan parameters (Table 4).
        Same settings as in the paper (best1bin, maxiter=300, default population and
        polishing). The submitted runs used workers=-1, which implies deferred
        updating; we keep deferred updating so that running several athletes in
        parallel with workers=1 gives the same algorithm. A seed is set for
        reproducibility."""
        n = len(self.dates) // 7
        bounds = (
            [(-0.1, 0.1)] * n  # load increase
            + [(0.5, 2.5)] * n  # duration standard deviation (hours)
            + [(1.0, 3.99)] * n  # rest days (rounded, clipped to 1-3)
            + [(1.0, 2.5)] * n  # polarization index
        )
        result = differential_evolution(
            func=self.objective,
            bounds=bounds,
            strategy="best1bin",
            maxiter=300,
            updating="deferred",
            workers=workers,
            seed=seed,
        )
        plan = self.params_to_plan(result.x)
        X_plan = self._compute_features(plan)
        # features of the planned training outside the range seen in the training data
        lo, hi = self.features.min(), self.features.max()
        outside = [c for c in X_plan.columns
                   if (X_plan[c] < lo[c] - 1e-9).any() or (X_plan[c] > hi[c] + 1e-9).any()]
        self.result = {
            "x": result.x.tolist(),
            "n_iterations": int(result.nit),
            "converged": bool(result.success),
            "expected_metric": float(self.model.predict(self.scaler.transform(X_plan.iloc[[-1]]))[-1]),
            "expected_tsb": self.tsb(plan),
            "features_outside_training_range": outside,
        }
        return plan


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

    # print(
    #     "Athlete\t Target\t Metric before training plan\t TSB before training plan\t Metric Exp.\t TSB Exp."
    # )
    # for athlete, id in ATHLETE_ID_PAPER.items():
    #     path = Path(f"plans/{id}")

    #     date_before_training_plan = pd.Timestamp(
    #         ATHLETE_SETTINGS[id]["date_range"][-1]
    #     ) - pd.Timedelta(weeks=8)

    #     performance_metric = pd.read_csv(
    #         f"models/lasso/{id}/target.csv", index_col=0, parse_dates=True
    #     ).squeeze()
    #     performance_metric_short = performance_metric.loc[
    #         :date_before_training_plan
    #     ].copy()
    #     last_performance = performance_metric_short.iloc[-1]

    #     features = pd.read_csv(
    #         f"models/lasso/{id}/features.csv", index_col=0, parse_dates=True
    #     )
    #     ctl_45 = features["ctl_45"].loc[date_before_training_plan]
    #     atl_15 = features["atl_15"].loc[date_before_training_plan]

    #     last_tsb = ctl_45 - atl_15

    #     results_metric = path / "metric" / "results.json"
    #     results_fitness_fatigue = path / "fitness_fatigue" / "results.json"
    #     with open(results_metric, "r") as f:
    #         res_metric = json.load(f)
    #     with open(results_fitness_fatigue, "r") as f:
    #         res_fitfat = json.load(f)
    #     print(
    #         f"{athlete}\t metric\t{last_performance:<.2f}\t{last_tsb:<.2f}\t{res_metric['expected_metric']:<.2f}\t{res_metric['expected_fitfat_performance']:<.2f}"
    #     )
    #     print(
    #         f"\t TSB\t\t\t\t\t\t\t{res_fitfat['expected_metric']:<.2f}\t{res_fitfat['expected_fitfat_performance']:<.2f}"
    #     )
    #     regressor = (
    #         Lasso
    #         if athlete in MODELS["lasso"]
    #         else (
    #             RandomForestRegressor if athlete in MODELS["random_forest"] else RaFFLE
    #         )
    #     )
    #     model_name = (
    #         "lasso"
    #         if athlete in MODELS["lasso"]
    #         else ("random_forest" if athlete in MODELS["random_forest"] else "raffle")
    #     )
    #     with open(f"models/{model_name}/{id}/result.json", "r") as f:
    #         model_results = json.load(f)
    #     params = model_results["model_params"]
    #     model = regressor(**params)
    #     scaler = StandardScaler()
    #     features = features.reindex(performance_metric.index)
    #     model.fit(scaler.fit_transform(features), performance_metric)
    #     last_fit = model.predict(
    #         scaler.transform(features.loc[[date_before_training_plan]])
    #     )[0]
    #     print(last_fit)

    # time.sleep(10)
    import warnings

    warnings.filterwarnings("ignore")
    for i, id in ATHLETE_ID_PAPER.items():
        model = (
            "lasso"
            if i in MODELS["lasso"]
            else "random_forest" if i in MODELS["random_forest"] else "raffle"
        )
        ftp = ATHLETE_SETTINGS[id]["calculated_ftp"]
        for target in ["fitness_fatigue", "metric"]:
            main(model=model, athlete_id=id, ftp=ftp, target=target)
