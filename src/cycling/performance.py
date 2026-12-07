import pandas as pd
import numpy as np

from datetime import timedelta


def eligible_efforts(list_of_hrs, HR_range):
    """
    Check if there are enough low and high heart rate points for regression.

    Parameters:
    - list_of_hrs: List of 'avg_hr' values from steady efforts.
    - HR_range: List containing min and max heart rate for filtering efforts.

    Returns:
    - return_bool: Boolean indicating eligibility for regression.
    """
    return_bool = False
    HR_delta = HR_range[1] - HR_range[0]
    hrs_array = np.array(list_of_hrs)
    low_points_fraction = np.mean(
        (hrs_array >= HR_range[0]) & (hrs_array <= HR_range[0] + HR_delta * 0.25)
    )
    high_points_fraction = np.mean(
        (hrs_array >= HR_range[1] - HR_delta * 0.25) & (hrs_array <= HR_range[1])
    )
    if low_points_fraction < 0.1:
        print("Warning: Not enough low HR points for regression.")
    else:
        return_bool = True
    if high_points_fraction < 0.1:
        print("Warning: Not enough high HR points for regression.")
        return False
    return return_bool


def compute_regression_metric(
    steady_efforts,
    HR_range,
    return_HR,
    regression_window,
    min_regression_points,
    weighted,
):
    """
    Compute a performance metric using robust linear regression on steady-state efforts.

    Parameters:
    - steady_efforts: List of dictionaries with 'date', 'avg_hr', and 'avg_power'.
    - HR_range: List containing min and max heart rate for filtering efforts.
    - regression_window: Number of weeks to consider for regression.
    - min_regression_points: Minimum number of data points required to compute regression.
    - weighted: Boolean indicating whether to use weighted regression based on effort duration.

    Returns:
    - performance_metric: Calculated performance metric or None if insufficient data.
    """

    from sklearn.linear_model import HuberRegressor
    from robpy.regression.lts import FastLTSRegression

    performance_time_series = []

    if len(steady_efforts) < min_regression_points:
        return performance_time_series

    start_date = steady_efforts[0]["date"]
    end_date = steady_efforts[-1]["date"]

    if (end_date - start_date).days < regression_window * 7:
        return performance_time_series

    date_range = pd.date_range(
        start=start_date + timedelta(weeks=regression_window), end=end_date, freq="D"
    )

    for date in date_range:
        # initialize X and y for regression
        X = []
        y = []
        w = []

        # get efforts within the date window
        current_start_date = date - timedelta(weeks=regression_window)
        for effort in steady_efforts:
            if effort["avg_power"] is None or pd.isna(
                effort["avg_power"]
            ):  # only add efforts with valid avg_power
                continue
            if effort["avg_hr"] < HR_range[0] or effort["avg_hr"] > HR_range[1]:
                continue  # only add efforts within HR range
            if current_start_date.date() < effort["date"] <= date.date():
                X.append(effort["avg_hr"])
                y.append(effort["avg_power"])
                w.append(effort["duration"] if "duration" in effort else None)

        # check whether there are enough data points
        if len(X) < min_regression_points:
            continue

        if not weighted:
            model = FastLTSRegression(alpha=0.75)
            model.fit(np.array(X).reshape(-1, 1), np.array(y))
        else:
            w = np.array(w)
            w = w / np.sum(w)
            model = HuberRegressor()
            model.fit(np.array(X).reshape(-1, 1), np.array(y), sample_weight=w)
        predicted_power = (
            model.predict(np.array(return_HR).reshape(1, -1))[0][0]
            if not weighted
            else model.predict(np.array(return_HR).reshape(1, -1))[0]
        )
        performance_time_series.append(
            {"date": date, "predicted_power": predicted_power}
        )
    performance_time_series = pd.Series(
        data=[entry["predicted_power"] for entry in performance_time_series],
        index=pd.to_datetime([entry["date"] for entry in performance_time_series]),
        name="regression_performance",
    )

    return performance_time_series


def compute_trimmed_mean(
    steady_efforts,
    HR_range,
    return_HR,
    resting_HR,
    regression_window,
    min_duration,
    proportion_to_cut,
):
    # perform sanity checks
    if resting_HR is None:
        resting_HR = 60

    if resting_HR >= HR_range[0]:
        print(
            "Warning: resting_HR is greater than or equal to the minimum HR in HR_range."
        )
        return []

    performance_time_series = []

    start_date = steady_efforts[0]["date"]
    end_date = steady_efforts[-1]["date"]

    if (end_date - start_date).days < regression_window * 7:
        return performance_time_series

    date_range = pd.date_range(
        start=start_date + timedelta(weeks=regression_window), end=end_date, freq="D"
    )

    for date in date_range:
        # initialize X and y for regression
        effort_hrs = []
        effort_powers = []
        effort_durations = []

        # get efforts within the date window
        current_start_date = date - timedelta(weeks=regression_window)
        for effort in steady_efforts:
            if effort["avg_power"] is None or pd.isna(
                effort["avg_power"]
            ):  # only add efforts with valid avg_power
                continue
            if (
                effort["avg_hr"] < HR_range[0] or effort["avg_hr"] > HR_range[1]
            ):  # only add efforts within HR range
                continue
            if (
                current_start_date.date() < effort["date"] <= date.date()
            ):  # convert pandas timestamp to datetime date
                effort_hrs.append(effort["avg_hr"])
                effort_powers.append(effort["avg_power"])
                effort_durations.append(
                    effort["duration"] if "duration" in effort else None
                )

        # check whether there is enough data
        if sum(effort_durations) < min_duration:
            continue

        hr_array = np.array(effort_hrs)
        power_array = np.array(effort_powers)
        duration_array = np.array(effort_durations)

        # adjust power to take into account different heart rates
        adjusted_power = power_array.copy()
        adjusted_power = (
            adjusted_power * (return_HR - resting_HR) / (hr_array - resting_HR)
        )

        if len(adjusted_power) < 3:
            performance_time_series.append(
                {
                    "date": date,
                    "predicted_power": np.sum(adjusted_power * duration_array)
                    / np.sum(duration_array),
                }
            )
            continue

        # get indices for trimmed arrays
        indexed_adjusted_power = enumerate(adjusted_power)
        sorted_power = sorted(indexed_adjusted_power, key=lambda x: x[1])
        sorted_indices_trimmed = [
            idx
            for idx, _ in sorted_power[
                int(len(sorted_power) * proportion_to_cut) : int(
                    len(sorted_power) * (1 - proportion_to_cut)
                )
            ]
        ]

        predicted_power = np.sum(
            adjusted_power[sorted_indices_trimmed]
            * duration_array[sorted_indices_trimmed]
        ) / np.sum(duration_array[sorted_indices_trimmed])
        performance_time_series.append(
            {"date": date, "predicted_power": predicted_power}
        )

    performance_time_series = pd.Series(
        data=[entry["predicted_power"] for entry in performance_time_series],
        index=pd.to_datetime([entry["date"] for entry in performance_time_series]),
        name="trimmed_mean_performance",
    )
    return performance_time_series


def get_performance_metrics(
    list_of_workouts,
    regression_window=4,
    HR_range=[140, 150],
    resting_HR=60,
    min_regression_points=10,
    max_HR=None,
    drop_power_zero=False,
    weighted=False,
):
    """
    Calculate performance metric based on steady-state efforts across multiple workouts.

    Parameters:
    - list_of_workouts: List of Workout objects.
    - regression_window: amount of weeks to get steady state efforts over.
    - max_HR: Maximum heart rate for normalization.
    - HR_range: List containing min and max heart rate for filtering efforts.
    - return_HR: Heart rate at which to evaluate the performance metric.
    - drop_power_zero: Boolean indicating whether to drop zero power values when calculating mean power.
    - min_regression_points: Minimum number of data points required to compute regression.
    - weighted: Boolean indicating whether to use weighted regression based on effort duration.

    Returns:
    - performance_metric: Calculated performance metric.
    """
    steady_efforts_all = []

    if max_HR is not None:
        HR_range_regression = [max_HR * 0.65, max_HR * 0.8]
        HR_range = [max_HR * 0.7, max_HR * 0.75]
    else:
        midpoint = (HR_range[0] + HR_range[1]) / 2
        HR_range_regression = [midpoint - 15, midpoint + 15]

    if (
        HR_range_regression[1] - HR_range_regression[0] < HR_range[1] - HR_range[0]
    ):  # make sure regression range is not narrower than main range
        HR_range_regression = HR_range.copy()

    for workout in list_of_workouts:
        workout_date = workout.date
        steady_efforts = workout.steady_efforts(
            window_size=60,
            hr_variability_threshold=5,
            min_duration=300,
            drop_power_zero=drop_power_zero,
        )

        for effort in steady_efforts:
            avg_hr = effort["avg_hr"]
            if HR_range_regression[0] <= avg_hr <= HR_range_regression[1]:
                steady_efforts_all.append(
                    {
                        "date": workout_date,
                        "avg_hr": avg_hr,
                        "avg_power": effort["avg_power"],
                        "duration": effort["duration"],
                    }
                )

    steady_efforts_all.sort(key=lambda x: x["date"])

    midpoint = (HR_range[0] + HR_range[1]) / 2

    performance_metric_regression = compute_regression_metric(
        steady_efforts_all,
        HR_range=HR_range_regression,
        return_HR=midpoint,
        regression_window=regression_window,
        min_regression_points=min_regression_points,
        weighted=weighted,
    )

    performance_metric_trimmed_mean = compute_trimmed_mean(
        steady_efforts_all,
        HR_range=HR_range,
        return_HR=midpoint,
        resting_HR=resting_HR,
        regression_window=regression_window,
        min_duration=min_regression_points
        * 300,  # need at least 5 min * amount of points in duration
        proportion_to_cut=0.1,
    )

    return performance_metric_regression, performance_metric_trimmed_mean


def high_intensity_performance(
    steady_efforts,
    HR_range,
    return_HR,
    resting_HR,
    regression_window,
    min_points,
    proportion_to_cut,
):
    """
    Compute a high-intensity performance metric using trimmed mean on steady-state efforts.

    Parameters:
    - steady_efforts: List of dictionaries with 'date', 'heart_rate', and 'power'.
    - HR_range: List containing min and max heart rate for filtering efforts.
    - return_HR: Heart rate at which to evaluate the performance metric.
    - resting_HR: Resting heart rate for normalization.
    - regression_window: Number of weeks to consider for regression.
    - min_points: Minimum total duration of efforts required to compute the metric.
    - proportion_to_cut: Proportion of extreme values to trim from both ends.

    Returns:
    - performance_metric: Calculated high-intensity performance metric or None if insufficient data.
    """
    steady_efforts.sort(key=lambda x: x["date"])

    eligible_efforts = [
        effort
        for effort in steady_efforts
        if HR_range[0] <= effort["heart_rate"] <= HR_range[1]
    ]

    filter_low_power = [effort for effort in eligible_efforts if effort["power"] > 80.0]

    start_date = steady_efforts[0]["date"]
    end_date = start_date + timedelta(weeks=regression_window)
    performance_time_series = pd.Series(
        index=pd.date_range(start=start_date, end=steady_efforts[-1]["date"]),
        name="intensity_performance",
    )
    amount_of_efforts_series = pd.Series(
        index=pd.date_range(start=start_date, end=steady_efforts[-1]["date"]),
        name="amount_of_efforts",
    )
    performance_time_series_top = performance_time_series.copy()
    while end_date <= steady_efforts[-1]["date"]:
        efforts_in_window = [
            effort
            for effort in filter_low_power
            if start_date < effort["date"] <= end_date
        ]
        amount_of_efforts_series[pd.Timestamp(end_date)] = len(efforts_in_window)
        if len(efforts_in_window) < min_points:
            start_date += timedelta(days=1)
            end_date += timedelta(days=1)
            continue
        steady_efforts_corrected = [
            e["power"] * (return_HR - resting_HR) / (e["heart_rate"] - resting_HR)
            for e in efforts_in_window
        ]
        steady_efforts_corrected.sort()
        trim_count = int(len(steady_efforts_corrected) * proportion_to_cut)
        trimmed_efforts = steady_efforts_corrected[
            trim_count : len(steady_efforts_corrected) - trim_count
        ]
        # remove outliers and then get best effort
        outlier_removed_efforts = pd.Series(trimmed_efforts)[
            np.abs(pd.Series(trimmed_efforts) - pd.Series(trimmed_efforts).mean())
            <= 2 * pd.Series(trimmed_efforts).std()
        ]
        top_effort = outlier_removed_efforts.max()
        performance_metric = np.mean(trimmed_efforts)
        performance_time_series[pd.Timestamp(end_date)] = performance_metric
        performance_time_series_top[pd.Timestamp(end_date)] = top_effort

        start_date += timedelta(days=1)
        end_date += timedelta(days=1)

    performance_time_series.index = pd.to_datetime(performance_time_series.index)
    performance_time_series_top.index = pd.to_datetime(
        performance_time_series_top.index
    )
    amount_of_efforts_series.index = pd.to_datetime(amount_of_efforts_series.index)

    return performance_time_series, amount_of_efforts_series
