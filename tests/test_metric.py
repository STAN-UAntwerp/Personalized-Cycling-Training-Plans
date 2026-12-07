"""
Unit tests of the performance metric PO@HR_target on synthetic rides with a known
power at a known heart rate (second review round, Reviewer 1, point 17).

Usage: uv run pytest tests/
"""

import numpy as np
import pandas as pd
import pytest

from src.cycling.data import Workout
from src.cycling.pipeline import performance_metric

HR_TARGET, HR_REST = 140.0, 50.0


def ride(power, heart_rate, start="2020-01-01 09:00:00"):
    """1 Hz ride; power and heart_rate are arrays (one value per second)."""
    index = pd.date_range(start, periods=len(power), freq="s")
    return Workout(pd.DataFrame({"power": power, "heart_rate": heart_rate}, index=index))


def per_minute(values_per_minute):
    return np.repeat(np.asarray(values_per_minute, dtype=float), 60)


def rides(power, heart_rate, n=3):
    """A first ride on day 1 (the metric needs a full 28-day window) and n rides on
    days 27, 28, ...; the value on the last day only uses the last n rides."""
    days = ["2020-01-01"] + [f"2020-01-{27 + k}" for k in range(n)]
    return [ride(power, heart_rate, f"{d} 09:00") for d in days]


def efforts_frame(workouts):
    rows = []
    for k, w in enumerate(workouts):
        for e in w.all_efforts():
            rows.append((k, e["minute"], e["heart_rate"], e["power"], pd.Timestamp(w.date)))
    return pd.DataFrame(rows, columns=["workout", "minute", "heart_rate", "power", "date"])


def test_only_minutes_5_to_60_are_used():
    w = ride(per_minute([200] * 90), per_minute([HR_TARGET] * 90))
    minutes = [e["minute"] for e in w.all_efforts()]
    assert minutes == list(range(5, 60))


def test_power_and_heart_rate_are_from_the_same_minute():
    # power and HR change every minute; an effort must pair HR and power of the same
    # minute (a shift between both, as in the legacy extraction, fails this test)
    m = np.arange(90)
    w = ride(per_minute(100 + 2 * m), per_minute(120 + m))
    for e in w.all_efforts():
        assert e["heart_rate"] == pytest.approx(120 + e["minute"])
        # the trailing 60 s average over the same minute: 30 s of the previous minute on
        # average, so the mean lies between the power of minute - 1 and minute
        assert 100 + 2 * (e["minute"] - 1) <= e["power"] <= 100 + 2 * e["minute"]


def test_metric_at_target_heart_rate_equals_power():
    # three rides of 90 min at 200 W and exactly HR_target: 3 x 55 = 165 >= 120 efforts
    y = performance_metric(efforts_frame(rides(per_minute([200] * 90), per_minute([HR_TARGET] * 90))),
                           HR_TARGET)
    assert y.dropna().iloc[-1] == pytest.approx(200.0)


def test_heart_rate_correction():
    # 200 W at HR_target + 10: corrected to 200 * (140 - 50) / (150 - 50) = 180 W
    w = rides(per_minute([200] * 90), per_minute([HR_TARGET + 10] * 90))
    y = performance_metric(efforts_frame(w), HR_TARGET, resting_hr=HR_REST)
    assert y.dropna().iloc[-1] == pytest.approx(200 * 90 / 100)


def test_efforts_outside_range_or_below_80_w_are_not_used():
    # first half at 200 W / HR_target, second half outside the HR range or below 80 W
    power = per_minute([200] * 35 + [60] * 15 + [300] * 40)
    hr = per_minute([HR_TARGET] * 35 + [HR_TARGET] * 15 + [HR_TARGET + 30] * 40)
    y = performance_metric(efforts_frame(rides(power, hr, n=5)), HR_TARGET)
    # only the minutes at 200 W are used (the minute after the change mixes both levels
    # through the 60 s rolling average and is removed by the trimming)
    assert y.dropna().iloc[-1] == pytest.approx(200.0)


def test_minimum_number_of_efforts():
    # two rides in the window give 2 x 55 = 110 efforts < 120: no metric value
    y = performance_metric(efforts_frame(rides(per_minute([200] * 90), per_minute([HR_TARGET] * 90), n=2)),
                           HR_TARGET)
    assert y.isna().all()


def test_heart_rate_dropouts_are_missing():
    hr = per_minute([HR_TARGET] * 90)
    hr[600:660] = 0  # minute 10 without HR (sensor dropout)
    minutes = [e["minute"] for e in ride(per_minute([200] * 90), hr).all_efforts()]
    assert 10 not in minutes and 11 in minutes
