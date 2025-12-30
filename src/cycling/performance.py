import pandas as pd
import numpy as np

from datetime import timedelta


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
    - amount_of_efforts: Total amount of efforts for each date.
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
        performance_metric = np.mean(trimmed_efforts)
        performance_time_series[pd.Timestamp(end_date)] = performance_metric

        start_date += timedelta(days=1)
        end_date += timedelta(days=1)

    performance_time_series.index = pd.to_datetime(performance_time_series.index)
    amount_of_efforts_series.index = pd.to_datetime(amount_of_efforts_series.index)

    return performance_time_series, amount_of_efforts_series
