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

    def steady_efforts(
        self,
        window_size=60,
        hr_variability_threshold=5,
        min_duration=300,
        drop_power_zero=False,
    ):
        """
        Detect steady state efforts based on heart rate stability.

        Parameters:
        -----------
        window_size : int
            Size of the rolling window in seconds (default: 60)
        hr_variability_threshold : float
            Maximum allowed standard deviation in heart rate for steady state (default: 5 bpm)
        min_duration : int
            Minimum duration in seconds for a valid steady state effort (default: 180 seconds / 3 minutes)

        Returns:
        --------
        list of dict
            Each dict contains:
            - 'start_time': start timestamp of steady state period
            - 'end_time': end timestamp of steady state period
            - 'duration': duration in seconds
            - 'avg_hr': average heart rate during the period
            - 'hr_std': standard deviation of heart rate during the period
            - 'avg_power': average power during the period (if available)
        """
        if self.data_frame.empty or "heart_rate" not in self.data_frame.columns:
            return []

        heart_rate_values = self.data_frame["heart_rate"].dropna().copy()
        df = self.data_frame.loc[heart_rate_values.index]

        if len(heart_rate_values) < min_duration:
            return []

        # Calculate rolling standard deviation of heart rate
        heart_rate_rolling = heart_rate_values.rolling(window=window_size).std()

        is_steady = heart_rate_rolling <= hr_variability_threshold

        # Find continuous steady state periods
        steady_state_efforts = []
        in_steady_state = False
        start_idx = None

        for i in range(len(heart_rate_values)):
            if i >= 3600:  # limit to first hour
                break
            if is_steady.iloc[i] and not in_steady_state:
                # Start of a new steady state period
                in_steady_state = True
                start_idx = i
            elif not is_steady.iloc[i] and in_steady_state:
                # End of a steady state period
                in_steady_state = False
                end_idx = i - 1

                # Calculate duration and check if it meets minimum duration
                start_time = heart_rate_values.index[start_idx]
                end_time = heart_rate_values.index[end_idx]
                moving_duration = end_idx - start_idx + 1

                if moving_duration >= min_duration:
                    if drop_power_zero and "power" in df.columns:
                        power_segment = df["power"].iloc[start_idx : end_idx + 1]
                        power_segment = power_segment.dropna()[power_segment > 0]
                        avg_power = (
                            power_segment.mean() if not power_segment.empty else None
                        )
                    else:
                        avg_power = (
                            df["power"].iloc[start_idx : end_idx + 1].mean()
                            if "power" in df.columns
                            else None
                        )
                    if avg_power is None:
                        continue
                    if (
                        avg_power < 50 or avg_power > 500
                    ):  # filter out unrealistic power values
                        continue
                    segment = df.iloc[start_idx : end_idx + 1]
                    effort = {
                        "start_time": start_time,
                        "end_time": end_time,
                        "duration": moving_duration,
                        "avg_hr": segment["heart_rate"].mean(),
                        "hr_std": segment["heart_rate"].std(),
                        "avg_power": avg_power,
                        "max_altitude": (
                            segment["altitude"].max()
                            if "altitude" in df.columns
                            else 0.0
                        ),
                    }
                    steady_state_efforts.append(effort)

        # Check if we ended while still in a steady state period
        if in_steady_state:
            end_idx = len(heart_rate_values) - 1 if i < 3600 else i - 1
            start_time = heart_rate_values.index[start_idx]
            end_time = heart_rate_values.index[end_idx]
            moving_duration = end_idx - start_idx + 1

            if moving_duration >= min_duration:
                segment = df.iloc[start_idx : end_idx + 1]
                avg_power = (
                    segment["power"].mean() if "power" in segment.columns else None
                )
                if avg_power is None:
                    return steady_state_efforts
                if (
                    avg_power < 50 or avg_power > 500
                ):  # filter out unrealistic power values
                    return steady_state_efforts
                else:
                    effort = {
                        "start_time": start_time,
                        "end_time": end_time,
                        "duration": moving_duration,
                        "avg_hr": segment["heart_rate"].mean(),
                        "hr_std": segment["heart_rate"].std(),
                        "avg_power": (
                            segment["power"].mean()
                            if "power" in segment.columns
                            else None
                        ),
                        "max_altitude": (
                            segment["altitude"].max()
                            if "altitude" in segment.columns
                            else 0.0
                        ),
                    }
                    steady_state_efforts.append(effort)

        return steady_state_efforts

    def all_efforts(
        self,
        start_minute: int = 5,
        end_minute: int = 60,
        power_window: int = 60,
        min_samples: int = 30,
        power_lag: int = 0,
    ):
        """
        One-minute (HR, power) efforts between `start_minute` and `end_minute` of
        moving time, as described in Section 2.1 of the paper.

        Recordings are 1 Hz with pauses removed, so row k of the data frame is
        second k of moving time. For every minute m in [start_minute, end_minute)
        the mean heart rate and the mean of the trailing `power_window`-second
        rolling average power over the *same* rows are returned. Heart-rate
        values <= 0 (sensor dropouts) are treated as missing; a minute is kept
        when it has at least `min_samples` valid HR and power samples.
        `power_lag` > 0 (sensitivity analysis only) pairs the HR of second k with the
        rolling power of second k - power_lag, i.e. an extra delay of the HR response.
        """
        df = self.data_frame
        if df.empty or "heart_rate" not in df.columns or "power" not in df.columns:
            return []
        n = df.shape[0]
        first_row = start_minute * 60
        if n < first_row + min_samples:
            return []

        heart_rate = df["heart_rate"].to_numpy(dtype=float, copy=True)
        heart_rate[heart_rate <= 0] = np.nan
        power_rolling = (
            df["power"]
            .astype(float)
            .reset_index(drop=True)
            .rolling(window=power_window, min_periods=power_window // 2)
            .mean()
            .to_numpy()
        )
        if power_lag > 0:
            power_rolling = np.concatenate([np.full(power_lag, np.nan), power_rolling[:-power_lag]])

        efforts = []
        for minute in range(start_minute, end_minute):
            a, b = minute * 60, min((minute + 1) * 60, n)
            if b - a < min_samples:
                break
            hr_minute = heart_rate[a:b]
            power_minute = power_rolling[a:b]
            valid = ~np.isnan(hr_minute) & ~np.isnan(power_minute)
            if valid.sum() < min_samples:
                continue
            efforts.append(
                {
                    "date": self.date,
                    "minute": minute,
                    "heart_rate": float(hr_minute[valid].mean()),
                    "power": float(power_minute[valid].mean()),
                }
            )
        return efforts

    def all_efforts_legacy(self):
        """
        Effort extraction used for the originally submitted manuscript. Kept only
        to reproduce the submitted results. It contains an alignment error: HR is
        taken from wall-clock minutes starting at row 300 (5 min of moving time),
        but power is sliced by position from a series that starts at the first
        sample of the workout. Effort i therefore pairs HR of minute ~i+5 with
        power of minute ~i (warm-up power included). Use `all_efforts` instead.
        """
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
        # only the first 55 min (wall clock) of the resampled series are used below;
        # truncating first gives identical values but bounded memory
        power_rolling = (
            self.data_frame["power"]
            .loc[: self.data_frame.index[0] + timedelta(seconds=55 * 60)]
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


class Feature:
    # Class that quickly computes time series of TSS, duration, normalized power and mean power from a list of workouts as pandas Series.

    def __init__(
        self,
        athlete: Athlete,
        workouts: list[Workout],
        duration: np.ndarray = None,  # optionally add future duration values
        intensity: np.ndarray = None,  # optionally add future intensity values
        variability: np.ndarray = None,  # optionally add future variability values
    ):
        self.athlete = athlete
        workouts.sort(key=lambda w: w.date)
        self.workouts = workouts

        start_date = workouts[0].date
        end_date = workouts[-1].date

        self.tss_series = pd.Series(
            0.0, dtype=float, index=pd.date_range(start=start_date, end=end_date)
        )
        self.duration_series = pd.Series(
            0.0, dtype=float, index=pd.date_range(start=start_date, end=end_date)
        )
        self.normalized_power_series = pd.Series(
            0.0, dtype=float, index=pd.date_range(start=start_date, end=end_date)
        )
        self.average_power_series = pd.Series(
            0.0, dtype=float, index=pd.date_range(start=start_date, end=end_date)
        )

        for workout in workouts:
            moving_time = workout.data_frame.shape[0] / 3600
            self.tss_series[pd.Timestamp(workout.date)] += workout.compute_tss(
                ftp=self.athlete.ftp
            )
            self.duration_series[pd.Timestamp(workout.date)] += moving_time
            self.normalized_power_series[pd.Timestamp(workout.date)] += (
                workout.compute_normalized_power() * moving_time
            )
            self.average_power_series[pd.Timestamp(workout.date)] += (
                workout.data_frame["power"].mean() * moving_time
            )

        self.normalized_power_series /= self.duration_series.replace(0, float("nan"))
        self.average_power_series /= self.duration_series.replace(0, float("nan"))

        def extend_series(series, future_values):
            future_dates = pd.date_range(
                start=end_date + timedelta(days=1),
                periods=len(future_values),
            )
            future_series = pd.Series(future_values, dtype=float, index=future_dates)
            return pd.concat([series, future_series])

        if duration is not None:
            self.duration_series = extend_series(self.duration_series, duration)
            if intensity is not None:
                tss_future = 100 * intensity**2 * duration
                self.tss_series = extend_series(self.tss_series, tss_future)
                normalized_power_future = intensity * self.athlete.ftp
                self.normalized_power_series = extend_series(
                    self.normalized_power_series, normalized_power_future
                )
                if variability is not None:
                    average_power_future = normalized_power_future / variability
                    self.average_power_series = extend_series(
                        self.average_power_series, average_power_future
                    )

    def compute_variability_index(self):
        variability_series = self.normalized_power_series / self.average_power_series
        return variability_series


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
    cadence : bool
        Whether to include cadence data (default: False).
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
    # workouts = []
    directory_path = os.fsencode(directory_path)
    for filename in os.listdir(directory_path):
        if filename.decode().endswith(".csv"):
            file_path = os.path.join(directory_path, filename)
            df = pd.read_csv(file_path.decode(), index_col=0, parse_dates=True)
            yield Workout(df)
        if workout_progress_bar:
            workout_progress_bar.next()
    # return workouts


def plot_steady_state_efforts(workouts, athlete_id):
    """
    Plot steady-state efforts from a list of Workout objects.

    Parameters:
    -----------
    workouts : list of Workout
        List of Workout objects to analyze and plot.
    """
    steady_efforts_all = []
    for workout in workouts:
        # Detect steady state efforts
        steady_efforts = workout.steady_efforts(
            window_size=60,  # 60-second rolling window
            hr_variability_threshold=5,  # Max 5 bpm standard deviation
            min_duration=300,  # Minimum 5 minutes duration
        )

        # Store efforts with their associated workout date
        for effort in steady_efforts:
            effort["workout_date"] = workout.date

        steady_efforts_all.append(steady_efforts)

    steady_efforts_all = [
        effort for sublist in steady_efforts_all for effort in sublist
    ]

    plot_x = []
    plot_y = []
    high_altitude_x = []
    high_altitude_y = []
    sizes = []
    high_altitude_sizes = []
    dates = []
    for effort in steady_efforts_all:
        if (
            effort["avg_power"] is not None
            and not pd.isna(effort["avg_power"])
            and effort["avg_hr"] > 50
        ):
            if (
                effort["max_altitude"] is not None
                and not pd.isna(effort["max_altitude"])
                and effort["max_altitude"] > 1000
            ):
                high_altitude_x.append(effort["avg_hr"])
                high_altitude_y.append(effort["avg_power"])
                high_altitude_sizes.append(effort["duration"] / 15)
            plot_x.append(effort["avg_hr"])
            plot_y.append(effort["avg_power"])
            sizes.append(effort["duration"] / 10)
            dates.append(effort["workout_date"])

    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    # Convert dates to numeric values for colormap
    date_nums = mdates.date2num(dates)

    plt.figure(figsize=(12, 6))
    plot = plt.scatter(plot_x, plot_y, s=sizes, alpha=0.6, c=date_nums, cmap="viridis")
    if high_altitude_x and high_altitude_y:
        plt.scatter(
            high_altitude_x,
            high_altitude_y,
            s=high_altitude_sizes,
            alpha=0.6,
            c="red",
            label="High altitude (>1000m)",
        )
    plt.xlabel("Average Heart Rate (bpm)")
    plt.ylabel("Average Power (watts)")
    plt.title(
        f"Steady State Efforts: Avg Heart Rate vs Avg Power (Athlete: {athlete_id})"
    )

    # Add colorbar for dates
    cbar = plt.colorbar(plot, label="Workout Date")

    # Format colorbar to show dates
    cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    cbar.ax.yaxis.set_major_locator(mdates.MonthLocator(interval=1))

    # Add legend for marker sizes (duration)
    # Create dummy scatter points with representative sizes
    duration_markers = [300, 600, 1800]  # 5 min, 10 min, 30 min in seconds
    labels = ["5 min", "10 min", "30 min"]

    legend_elements = [
        plt.scatter([], [], s=d / 10, c="gray", alpha=0.6, label=label)
        for d, label in zip(duration_markers, labels)
    ]

    plt.legend(
        handles=legend_elements,
        title="Effort Duration",
        loc="upper left",
        framealpha=0.9,
    )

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
