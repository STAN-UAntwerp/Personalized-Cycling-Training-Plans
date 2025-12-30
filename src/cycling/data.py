import json
import os

import fitparse as fit
import numpy as np
import pandas as pd
from datetime import timedelta
from dataclasses import dataclass, field
from typing import Any

type Data = dict[str, Any]


@dataclass
class Athlete:
    id: str
    ftp: float
    data: Data  # historical training data (need tss, durations and variabilities)
    fitfat_presets: dict = field(
        default_factory=lambda: {
            "fitness": 45.0,
            "fatigue": 11.0,
        }
    )


class Workout:
    def __init__(self, data_frame):
        self.data_frame = data_frame
        self.date = data_frame.index[0].date() if not data_frame.empty else None
        self.total_duration = (
            (data_frame.index[-1] - data_frame.index[0]).total_seconds()
            if not data_frame.empty
            else None
        )

    def compute_moving_time(self):
        return self.data_frame.shape[0]

    def all_efforts(self):
        if self.data_frame.empty:
            return []
        if (
            "heart_rate" not in self.data_frame.columns
            or "power" not in self.data_frame.columns
        ):
            return []
        if self.data_frame.shape[0] < 5 * 60 + 1:
            return []

        start_timestamp = self.data_frame.index[5 * 60]  # skip first 5 minutes
        power_rolling = (
            self.data_frame["power"]
            .resample("s")
            .mean()
            .rolling(window=60, min_periods=30)
            .mean()
        )
        efforts = []
        for i in range(55):
            window = [
                start_timestamp + timedelta(seconds=j)
                for j in range(i * 60, (i + 1) * 60)
            ]
            hr_window = self.data_frame.loc[
                self.data_frame.index.isin(window), "heart_rate"
            ]
            power_window = power_rolling.iloc[i * 60 : (i + 1) * 60]
            if len(hr_window) < 30:
                continue
            if power_window.isna().all():
                continue
            efforts.append(
                {
                    "date": self.date,
                    "heart_rate": hr_window.mean(),
                    "power": power_window.fillna(0).mean(),
                }
            )
        return efforts

    def compute_normalized_power(self, rolling=30, exponent=4):
        """
        Compute Normalized Power (NP) based on power data.
        """
        if (
            "power" not in self.data_frame.columns
            or self.data_frame["power"].isna().all()
        ):
            return 0.0  # No power data available

        power_data = self.data_frame["power"].dropna()

        rolling_power = power_data.rolling(window=rolling, min_periods=10).mean()
        assert exponent > 0, "Exponent must be a positive number."
        normalized_power = (rolling_power**exponent).mean() ** (1 / exponent)
        return normalized_power

    def compute_tss(self, ftp, hr_conversion=None):
        """
        Compute Training Stress Score (TSS) based on power data.
        """
        if (
            "power" not in self.data_frame.columns
            or self.data_frame["power"].isna().all()
        ):
            if hr_conversion is not None and "heart_rate" in self.data_frame.columns:
                # Convert heart rate to power using provided conversion function
                self.data_frame["power"] = self.data_frame["heart_rate"].apply(
                    hr_conversion
                )
            else:
                return 0.0

        intensity_factor = self.compute_normalized_power() / ftp
        duration_hours = self.compute_moving_time() / 3600

        tss = (duration_hours * intensity_factor**2) * 100  # TSS formula
        return tss

    def compute_variability_index(self):
        if (
            "power" not in self.data_frame.columns
            or self.data_frame["power"].isna().all()
        ):
            return float("nan")

        power_data = self.data_frame["power"].dropna()
        average_power = power_data.mean()
        normalized_power = self.compute_normalized_power()
        variability_index = (
            normalized_power / average_power if average_power != 0 else float("nan")
        )
        return variability_index

    def compute_proportion_in_zone(self, thresholds=None):
        if thresholds is None:
            thresholds = {
                "LT1": 160,
                "LT2": 175,
            }
        heart_rate_data = self.data_frame["heart_rate"].dropna()
        zone_1_time = heart_rate_data[heart_rate_data < thresholds["LT1"]].count()
        zone_2_time = heart_rate_data[
            (heart_rate_data >= thresholds["LT1"])
            & (heart_rate_data < thresholds["LT2"])
        ].count()
        zone_3_time = heart_rate_data[heart_rate_data >= thresholds["LT2"]].count()
        total_time = heart_rate_data.count()
        if total_time == 0:
            return {
                "zone_1": 0.0,
                "zone_2": 0.0,
                "zone_3": 0.0,
            }
        return {
            "zone_1": zone_1_time / total_time,
            "zone_2": zone_2_time / total_time,
            "zone_3": zone_3_time / total_time,
        }


def _fit_data(data) -> pd.DataFrame:
    records = []
    for record in data.get_messages("record"):
        record_data = {}
        for data_field in record.fields:
            record_data[data_field.name] = data_field.value
        records.append(record_data)
    df = pd.DataFrame(records)
    if "timestamp" in df.columns:
        df.set_index(pd.to_datetime(df["timestamp"]), inplace=True)
        df.drop(columns=["timestamp"], inplace=True)
    return df


def parse_fit_files(directory_path, write_csv=False):
    """
    Load workout data from .fit files in the specified directory.
    Parameters:
    -----------
    directory_path : str
        Path to the directory containing .fit files.
    write_csv : bool
        Whether to write the processed data to CSV files (default: False).
    Returns:
    --------
    list of Workout
        List of Workout objects loaded from the .fit files.
    """
    workouts = []
    directory_path_encoded = os.fsencode(directory_path)
    for filename in os.listdir(directory_path_encoded):
        if not filename.decode().lower().endswith(".fit"):
            continue
        file_path = os.path.join(directory_path_encoded, filename)
        print(f"Processing file: {file_path.decode()}")
        data = fit.FitFile(file_path.decode())
        df = _fit_data(data)
        workouts.append(Workout(df))
    if write_csv:
        os.mkdir(f"data/{directory_path}_csv")
        for i, workout in enumerate(workouts):
            workout.data_frame.to_csv(f"data/{directory_path}_csv/workout_{i+1}.csv")
    return workouts


def load_workouts_from_csv(directory_path, workout_progress_bar=None):
    directory_path = os.fsencode(directory_path)
    for filename in os.listdir(directory_path):
        if filename.decode().endswith(".csv"):
            file_path = os.path.join(directory_path, filename)
            df = pd.read_csv(file_path.decode(), index_col=0, parse_dates=True)
            yield Workout(df)
        if workout_progress_bar:
            workout_progress_bar.next()


def plot_efforts(workouts, athlete_id):
    """
    Plot efforts from a list of Workout objects.

    Parameters:
    -----------
    workouts : list of Workout
        List of Workout objects to analyze and plot.
    """
    efforts_all = []
    for workout in workouts:
        efforts = workout.all_efforts()
        efforts_all.extend(efforts)

    plot_x = []
    plot_y = []
    dates = []
    for effort in efforts_all:
        if (
            effort["power"] is not None
            and not pd.isna(effort["power"])
            and effort["heart_rate"] > 50
        ):
            plot_x.append(effort["heart_rate"])
            plot_y.append(effort["power"])
            dates.append(effort["date"])

    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # Convert dates to numeric values for colormap
    date_nums = mdates.date2num(dates)

    plt.figure(figsize=(12, 6))
    plot = plt.scatter(plot_x, plot_y, alpha=0.6, c=date_nums, cmap="viridis")
    plt.xlabel("Average Heart Rate (bpm)")
    plt.ylabel("Average Power (watts)")
    plt.title(f"Efforts: Avg Heart Rate vs Avg Power (Athlete: {athlete_id})")

    # Add colorbar for dates
    cbar = plt.colorbar(plot, label="Workout Date")

    # Format colorbar to show dates
    cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    cbar.ax.yaxis.set_major_locator(mdates.MonthLocator(interval=1))

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def compute_fitness_fatigue(
    list_of_workouts: list[Workout],
    window_fitness: int = 45,
    window_fatigue: int = 11,
    ftp: int = 300,
    tss_series: pd.Series = None,
):
    """
    Calculate fitness and fatigue metrics based on TSS from workouts.

    Parameters:
    -----------
    list_of_workouts : List of Workout objects.
        List of Workout objects to analyze.
    window_fitness : int
        Number of days for fitness calculation (default: 45 days).
    window_fatigue : int
        Number of days for fatigue calculation (default: 11 days).
    ftp : int
        Functional Threshold Power for TSS calculation (default: 300 watts).

    Returns:
    --------
    fitness_series : pd.Series
        Time series of fitness values.
    fatigue_series : pd.Series
        Time series of fatigue values.
    """
    if tss_series is None:
        list_of_workouts.sort(key=lambda w: w.date)
        dates = []
        tss_data = []
        for workout in list_of_workouts:
            tss = workout.compute_tss(ftp)
            if tss is not None:
                dates.append(workout.date)
                tss_data.append(tss)
        tss_series = pd.Series(tss_data, index=pd.DatetimeIndex(dates))
        tss_series = tss_series.resample("D").sum().fillna(0)

    if window_fatigue is None:
        alpha = np.exp(-1.0 / window_fitness)
        fitness_arr = np.empty(len(tss_series))
        values = tss_series.values
        n = len(values)
        fitness_arr[0] = values[0]
        for i in range(1, n):
            fitness_arr[i] = values[i] + alpha * fitness_arr[i - 1]
        fitness_series = pd.Series(fitness_arr, index=tss_series.index)
        return fitness_series, None

    # Convert window (time constant) to decay factor
    alpha_fitness = np.exp(-1.0 / window_fitness)
    alpha_fatigue = np.exp(-1.0 / window_fatigue)

    # Use numpy for maximum speed
    values = tss_series.values
    n = len(values)

    # Preallocate arrays
    fitness_arr = np.empty(n)
    fatigue_arr = np.empty(n)

    # Initialize first values
    fitness_arr[0] = values[0]
    fatigue_arr[0] = values[0]

    # Vectorized exponential weighted sum computation
    for i in range(1, n):
        fitness_arr[i] = values[i] + alpha_fitness * fitness_arr[i - 1]
        fatigue_arr[i] = values[i] + alpha_fatigue * fatigue_arr[i - 1]

    # Convert back to pandas Series with original index
    fitness_series = pd.Series(fitness_arr, index=tss_series.index)
    fatigue_series = pd.Series(fatigue_arr, index=tss_series.index)

    return fitness_series, fatigue_series


def get_hr_conversion(workouts: list[Workout]) -> callable:
    """
    Generate a heart rate to power conversion function based on steady state efforts.

    Parameters:
    -----------
    workouts : list of Workout
        List of Workout objects to analyze.

    Returns:
    --------
    callable
        Function that converts heart rate to estimated power.
    """
    hr_values = []
    power_values = []

    for workout in workouts:
        steady_efforts = workout.steady_efforts(
            window_size=300, hr_variability_threshold=5, min_duration=300
        )
        for effort in steady_efforts:
            if effort["avg_power"] is not None and not pd.isna(effort["avg_power"]):
                hr_values.append(effort["avg_hr"])
                power_values.append(effort["avg_power"])

    if len(hr_values) < 2:
        raise ValueError(
            "Not enough steady state efforts to derive HR to Power conversion."
        )

    # Fit a linear regression model
    from sklearn.linear_model import LinearRegression

    model = LinearRegression()
    model.fit(np.array(hr_values).reshape(-1, 1), np.array(power_values))

    def hr_to_power(hr):
        return model.predict(np.array(hr).reshape(-1, 1)).flatten()

    return hr_to_power


def compute_chronic_intensity_load(
    list_of_workouts: list[Workout],
    decay_value: int = 45,
    ftp: int = 300,
):
    """
    Calculate chronic intensity load based on intensity factor from workouts.

    Parameters:
    -----------
    list_of_workouts : List of Workout objects.
        List of Workout objects to analyze.
    decay : int
        Decay rate in exponentially weighted sum (default: 45 days).
    ftp : int
        Functional Threshold Power for TSS calculation (default: 300 watts).

    Returns:
    --------
    chronic_intensity_load : pd.Series
        Time series of fitness values.
    """
    list_of_workouts.sort(key=lambda w: w.date)
    dates = pd.date_range(list_of_workouts[0].date, list_of_workouts[-1].date)
    if_data = pd.Series(data=0.0, index=dates, dtype=float)
    duration_hours = pd.Series(
        data=0.0,
        index=dates,
        dtype=float,
    )
    for workout in list_of_workouts:
        weighted_np = (
            workout.compute_normalized_power() * workout.compute_moving_time() / 3600
        )
        if weighted_np is not None:
            if_data[pd.Timestamp(workout.date)] += weighted_np
            duration_hours[pd.Timestamp(workout.date)] += (
                workout.compute_moving_time() / 3600
            )
    if_data /= duration_hours.replace(0, float("nan"))
    if_data = if_data.fillna(0)
    if_data /= ftp

    cil_array = np.zeros(len(if_data))
    cil_array[0] = 1000 * if_data.iloc[0]
    for i in range(1, len(if_data)):
        cil_array[i] = (
            1000 * if_data.iloc[i] * (1 - np.exp(-1 / decay_value))
            + np.exp(-1 / decay_value) * cil_array[i - 1]
        )

    return pd.Series(cil_array, index=if_data.index)
