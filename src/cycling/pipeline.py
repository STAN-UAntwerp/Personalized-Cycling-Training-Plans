"""
Fast, cache-based re-implementation of the performance metric (Section 2.1) and the
training features (Section 2.2.1, Table 2).

The functions here reproduce `performance.high_intensity_performance` and the feature
getters in `model.py` exactly (verified in `verify_pipeline.py`), but work on the
compact per-workout summaries written by `build_cache.py`, so that the metric and the
features can be recomputed in seconds, e.g. for sensitivity analyses or for
re-estimating athlete constants inside a training period.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path("cache")

FEATURE_COLUMNS = [
    "ctl_56",
    "ctl_45",
    "ctl_change_45",
    "atl_15",
    "atl_7",
    "atl_change_15",
    "polarisation_14",
    "polarisation_28",
    "cil_45",
    "cil_change_45",
    "cdl_45",
    "adl_15",
]


def load_cache(athlete_id: str) -> dict:
    return pd.read_pickle(CACHE_DIR / f"{athlete_id}.pkl")


# ----------------------------------------------------------------------------------
# Athlete constants
# ----------------------------------------------------------------------------------
def hr_percentile(cache: dict, q: float, start=None, end=None) -> float:
    """np.percentile(all HR samples > 0, q) over workouts with start <= date <= end."""
    w = cache["workouts"]
    mask = np.ones(len(w), dtype=bool)
    if start is not None:
        mask &= w["date"].to_numpy() >= np.datetime64(pd.Timestamp(start))
    if end is not None:
        mask &= w["date"].to_numpy() <= np.datetime64(pd.Timestamp(end))
    hist = cache["hr_hist"][mask].sum(axis=0).astype(np.int64)
    hist[0] = 0  # HR == 0 (dropouts) excluded, as in validate_metric.py
    n = hist.sum()
    if n == 0:
        return float("nan")
    cum = np.cumsum(hist)
    pos = q / 100 * (n - 1)
    lo, hi = int(np.floor(pos)), int(np.ceil(pos))
    v_lo = np.searchsorted(cum, lo + 1)
    v_hi = np.searchsorted(cum, hi + 1)
    return float(v_lo + (pos - lo) * (v_hi - v_lo))


# ----------------------------------------------------------------------------------
# Performance metric PO@HR_target
# ----------------------------------------------------------------------------------
def performance_metric(
    efforts: pd.DataFrame,
    hr_target: float,
    hr_halfwidth: float = 15.0,
    resting_hr: float = 50.0,
    window_days: int = 28,
    min_efforts: int = 120,
    trim: float = 0.2,
    min_power: float = 80.0,
    return_counts: bool = False,
):
    """
    Daily PO@HR_target: for every date D, all one-minute efforts in (D - window, D]
    with HR in [hr_target - hw, hr_target + hw] and power > min_power are corrected to
    hr_target by P * (HR_t - HR_rest) / (HR - HR_rest); if at least `min_efforts`
    remain, the symmetric `trim`-trimmed mean is returned.
    Identical to `performance.high_intensity_performance`.
    """
    dates = pd.to_datetime(efforts["date"])
    start, end = dates.min(), dates.max()
    index = pd.date_range(start, end, freq="D")
    sel = (
        (efforts["heart_rate"] >= hr_target - hr_halfwidth)
        & (efforts["heart_rate"] <= hr_target + hr_halfwidth)
        & (efforts["power"] > min_power)
    ).to_numpy()
    e = efforts.loc[sel]
    day = ((pd.to_datetime(e["date"]) - start).dt.days).to_numpy()
    corrected = (
        e["power"].to_numpy()
        * (hr_target - resting_hr)
        / (e["heart_rate"].to_numpy() - resting_hr)
    )
    order = np.argsort(day, kind="stable")
    day, corrected = day[order], corrected[order]
    # efforts of day d are in corrected[bounds[d]:bounds[d+1]]
    bounds = np.searchsorted(day, np.arange(len(index) + 1))

    values = np.full(len(index), np.nan)
    counts = np.zeros(len(index), dtype=int)
    for d in range(window_days, len(index)):
        chunk = corrected[bounds[d - window_days + 1] : bounds[d + 1]]
        counts[d] = len(chunk)
        if len(chunk) < min_efforts:
            continue
        s = np.sort(chunk)
        k = int(len(s) * trim)
        values[d] = s[k : len(s) - k].mean()
    out = pd.Series(values, index=index, name="po_at_hr")
    if return_counts:
        return out, pd.Series(counts, index=index, name="n_efforts")
    return out


def clip_metric_legacy(y: pd.Series) -> tuple[pd.Series, int]:
    """Clipping as implemented in model.Model.get_performance_data at submission.
    Because of `min(0, i - 28)` it uses all values since the start of the series
    (except the immediately preceding one) instead of the preceding 28 values."""
    data = y.copy()
    n_clipped = 0
    for i in range(14, len(data)):
        prev = data.iloc[min(0, i - 28) : i - 1].dropna()
        lo, hi = prev.min() - 10, prev.max() + 10
        v = data.iloc[i]
        new = hi if v > hi else lo if v < lo else v
        if new != v and not np.isnan(v):
            n_clipped += 1
        data.iloc[i] = new
    return data, n_clipped


def clip_metric(y: pd.Series, lookback: int = 28, margin: float = 10.0):
    """Clipping as described in the paper: each value is clipped to
    [min - margin, max + margin] of the `lookback` preceding (clipped) daily values."""
    values = y.to_numpy(dtype=float).copy()
    n_clipped = 0
    for i in range(1, len(values)):
        prev = values[max(0, i - lookback) : i]
        prev = prev[~np.isnan(prev)]
        if len(prev) == 0 or np.isnan(values[i]):
            continue
        new = min(max(values[i], prev.min() - margin), prev.max() + margin)
        if new != values[i]:
            n_clipped += 1
            values[i] = new
    return pd.Series(values, index=y.index, name=y.name), n_clipped


# ----------------------------------------------------------------------------------
# Daily training summaries and features
# ----------------------------------------------------------------------------------
def daily_training(cache: dict, ftp: float, lt1_hr: float) -> pd.DataFrame:
    """Daily TSS, duration (h), duration-weighted NP and time in HR zones (h),
    exactly as aggregated by the feature getters in model.py."""
    w = cache["workouts"].copy()
    index = pd.date_range(w["date"].min(), w["date"].max(), freq="D")
    hours = w["rows"] / 3600
    tss = hours * (w["normalized_power"] / ftp) ** 2 * 100
    tss = tss.where(~(tss.isna() | (tss > 1000)), 0.0)

    lt2_hr = lt1_hr / 0.9
    bins = np.arange(cache["hr_hist"].shape[1])
    hist = cache["hr_hist"]
    n_hr = hist.sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z1 = hist[:, bins < lt1_hr].sum(axis=1) / n_hr
        z2 = hist[:, (bins >= lt1_hr) & (bins < lt2_hr)].sum(axis=1) / n_hr
        z3 = hist[:, bins >= lt2_hr].sum(axis=1) / n_hr
    z = np.nan_to_num(np.stack([z1, z2, z3], axis=1)) * hours.to_numpy()[:, None]

    np_ok = w["normalized_power"] > 0
    frame = pd.DataFrame(
        {
            "date": w["date"],
            "tss": tss,
            "duration": hours,
            "np_x_h": np.where(np_ok, w["normalized_power"] * hours, 0.0),
            "h_np": np.where(np_ok, hours, 0.0),
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
        }
    )
    daily = frame.groupby("date").sum().reindex(index, fill_value=0.0)
    daily["normalized_power"] = daily["np_x_h"] / daily["h_np"].replace(0, np.nan)
    return daily.drop(columns=["np_x_h", "h_np"])


def _ewma(values: np.ndarray, decay: float, first_full: bool = False) -> np.ndarray:
    alpha = np.exp(-1.0 / decay)
    out = np.empty(len(values))
    out[0] = values[0] if first_full else (1 - alpha) * values[0]
    for i in range(1, len(values)):
        out[i] = values[i] * (1 - alpha) + alpha * out[i - 1]
    return out


def _rel_change(s: pd.Series, lag: int = 7) -> pd.Series:
    lagged = s.shift(lag)
    return ((s - lagged) / lagged.replace(0, np.nan)).fillna(0)


def _abs_change(s: pd.Series, lag: int = 7) -> pd.Series:
    return (s - s.shift(lag)).fillna(0)


def polarisation_index(daily: pd.DataFrame, window: int) -> pd.Series:
    z1 = daily["z1"].rolling(window, min_periods=1).sum()
    z2 = daily["z2"].rolling(window, min_periods=1).sum()
    z3 = daily["z3"].rolling(window, min_periods=1).sum()
    total = (z1 + z2 + z3).replace(0, np.nan)
    p = pd.DataFrame({"z1": z1 / total, "z2": z2 / total, "z3": z3 / total}).fillna(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nonzero = 2 + np.log10(p["z1"] * p["z3"] / p["z2"]).replace(
            [np.inf, -np.inf], 0
        ).fillna(0)
        zero = 2 + np.log10(p["z1"] * (p["z3"] - 0.01) / 0.01).replace(
            [np.inf, -np.inf], 0
        ).fillna(0)
    pi = np.where(p["z2"] == 0, zero, nonzero)
    pi = np.where(p["z3"] == 0, 0, pi)
    pi = np.where(p["z1"] < p["z3"], np.nan, pi)
    return pd.Series(pi, index=daily.index)


def training_features(
    daily: pd.DataFrame, ftp: float, extra: bool = False, change: str = "absolute"
) -> pd.DataFrame:
    """Features of Table 2, using training up to and including the previous day
    (i.e. `fillna(0).shift(1)` as in model.Model.run).

    change = "relative": (x(t) - x(t-7)) / x(t-7) as submitted. Ill-defined after
             training breaks (denominator ~0; ATL15 changes up to +8200% observed).
    change = "absolute": x(t) - x(t-7), bounded by the load scale (recommended)."""
    delta = _rel_change if change == "relative" else _abs_change
    tss = daily["tss"].to_numpy()
    minutes = daily["duration"].to_numpy() * 60
    intensity = (daily["normalized_power"] / ftp).fillna(0.0).to_numpy() * 1000
    idx = daily.index
    f = pd.DataFrame(index=idx)
    f["ctl_56"] = _ewma(tss, 56)
    f["ctl_45"] = _ewma(tss, 45)
    f["ctl_change_45"] = delta(f["ctl_45"])
    f["atl_15"] = _ewma(tss, 15)
    f["atl_7"] = _ewma(tss, 7)
    f["atl_change_15"] = delta(f["atl_15"])
    f["polarisation_14"] = polarisation_index(daily, 14)
    f["polarisation_28"] = polarisation_index(daily, 28)
    cil = pd.Series(_ewma(intensity, 45, first_full=True), index=idx)
    f["cil_45"] = cil
    f["cil_change_45"] = delta(cil)
    f["cdl_45"] = _ewma(minutes, 45)
    f["adl_15"] = _ewma(minutes, 15)
    if extra:
        # conventional Coggan CTL time constant, used only by the benchmark models
        f["ctl_42"] = _ewma(tss, 42)
    return f.fillna(0).shift(1)
