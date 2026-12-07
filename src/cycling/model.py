from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import datetime as dt
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.ensemble import RandomForestRegressor

try:
    from pilot import RaFFLE
except ImportError:
    print("Could not import pilot.")
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    make_scorer,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from statistics import mode
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Any
from progress.bar import ChargingBar
import shap
import itertools
from joblib import Parallel, delayed

type Data = dict[str, Any]
type FeatureFn = Callable[[Data], None]

with open("athlete_settings.json", "r") as f:
    ATHLETE_SETTINGS = json.load(f)


class ClippedLinearRegression(LinearRegression):
    """
    This class is a copy of LinearRegression where all predictions are clipped to not be too volatile (e.g., no extreme jumps between consecutive predictions).
    Robust estimates of scale and location are used to define the range for clipping.
    """

    def predict(self, X):
        preds = super().predict(X)
        median_pred = np.median(preds)
        mad_pred = np.median(np.abs(preds - median_pred))
        lower_bound = median_pred - 2 * mad_pred
        upper_bound = median_pred + 2 * mad_pred
        clipped_preds = np.clip(preds, lower_bound, upper_bound)
        return clipped_preds


class ClippedLasso(Lasso):
    """
    This class is a copy of Lasso where all predictions are clipped to not be too volatile (e.g., no extreme jumps between consecutive predictions).
    Robust estimates of scale and location are used to define the range for clipping.
    """

    def predict(self, X):
        preds = super().predict(X)
        median_pred = np.median(preds)
        mad_pred = np.median(np.abs(preds - median_pred))
        lower_bound = median_pred - 2 * mad_pred
        upper_bound = median_pred + 2 * mad_pred
        clipped_preds = np.clip(preds, lower_bound, upper_bound)
        return clipped_preds


def cross_validation_dates(dates: pd.DatetimeIndex, k: int, indices: bool = False):
    """
    Splits the given dates into k folds of equal length in time. Each fold is padded by a 7-day gap on either side to prevent data leakage.
    Parameters:
    dates (pd.DatetimeIndex): The dates to be split into folds.
    k (int): The number of folds to create.
    Returns:
    List of tuples, each containing the training and testing dates for each fold.
    """
    fold_size = len(dates) // k
    folds = []
    if indices:
        date_indices = pd.Series(range(len(dates)), index=dates)
    for i in range(k):
        test_start = i * fold_size
        test_end = (i + 1) * fold_size if i < k - 1 else len(dates)
        if dates[test_start] - dates[max(0, test_start - 1)] > pd.Timedelta(days=7):
            train_dates_left = dates[:test_start]
        else:
            train_dates_left = dates[: max(0, test_start - 7)]
        if dates[min(len(dates) - 1, test_end)] - dates[test_end - 1] > pd.Timedelta(
            days=7
        ):
            train_dates_right = dates[test_end:]
        else:
            train_dates_right = dates[min(len(dates), test_end + 7) :]
        train_dates = train_dates_left.union(train_dates_right)
        test_dates = dates[test_start:test_end]
        if not indices:
            folds.append((train_dates, test_dates))
            continue
        folds.append(
            (
                date_indices.loc[train_dates].values,
                date_indices.loc[test_dates].values,
            )
        )
    return folds


# Global memoization dictionary for features to speed up computation of derived features
feature_memo: dict[str, pd.Series] = {}


def data_ctl(data: Data, decay: int):
    if "tss" not in feature_memo:
        data_tss(data, window=1)
    tss_series = feature_memo["tss"].values
    ctl = np.zeros_like(tss_series)
    alpha = np.exp(-1.0 / decay)

    ctl[0] = (1 - alpha) * tss_series[0]
    for i in range(1, len(tss_series)):
        ctl[i] = tss_series[i] * (1 - alpha) + alpha * ctl[i - 1]
    ctl = pd.Series(ctl, index=feature_memo["tss"].index)
    return ctl


def data_ctl_change(data: Data, decay: int):
    ctl = data_ctl(data, decay)

    ctl_lag = ctl.shift(7)

    # absolute 7-day change; the relative change (x - x_lag) / x_lag used for the
    # submission explodes after training breaks (x_lag ~ 0)
    change = ctl - ctl_lag

    return change.fillna(0)


def data_atl(data: Data, decay: int):
    if "tss" not in feature_memo:
        data_tss(data, window=1)
    tss_series = feature_memo["tss"].values
    atl = np.zeros_like(tss_series)
    alpha = np.exp(-1.0 / decay)

    atl[0] = (1 - alpha) * tss_series[0]
    for i in range(1, len(tss_series)):
        atl[i] = tss_series[i] * (1 - alpha) + alpha * atl[i - 1]
    atl = pd.Series(atl, index=feature_memo["tss"].index)
    return atl


def data_atl_change(data: Data, decay: int):
    atl = data_atl(data, decay)

    atl_lag = atl.shift(7)

    # absolute 7-day change; the relative change (x - x_lag) / x_lag used for the
    # submission explodes after training breaks (x_lag ~ 0)
    change = atl - atl_lag

    return change.fillna(0)


def data_cdl(data: Data, decay: int):
    if "durations" not in feature_memo:
        data_durations(data, window=1)
    duration_series = feature_memo["durations"].values
    duration_series_minutes = duration_series * 60
    cdl = np.zeros_like(duration_series_minutes)
    alpha = np.exp(-1.0 / decay)
    cdl[0] = (1 - alpha) * duration_series_minutes[0]
    for i in range(1, len(duration_series_minutes)):
        cdl[i] = duration_series_minutes[i] * (1 - alpha) + alpha * cdl[i - 1]
    cdl = pd.Series(cdl, index=feature_memo["durations"].index)
    return cdl


def data_adl(data: Data, decay: int):
    if "durations" not in feature_memo:
        data_durations(data, window=1)
    duration_series = feature_memo["durations"].values
    duration_series_minutes = duration_series * 60
    adl = np.zeros_like(duration_series_minutes)
    alpha = np.exp(-1.0 / decay)
    adl[0] = (1 - alpha) * duration_series_minutes[0]
    for i in range(1, len(duration_series_minutes)):
        adl[i] = duration_series_minutes[i] * (1 - alpha) + alpha * adl[i - 1]
    adl = pd.Series(adl, index=feature_memo["durations"].index)
    return adl


def data_tss(data: Data, window: int):
    if "tss" in feature_memo:
        return feature_memo["tss"].rolling(window, min_periods=1).mean().fillna(0)
    tss_series = pd.Series(
        data=0.0,
        dtype=float,
        index=pd.date_range(data["workouts"][0].date, data["workouts"][-1].date),
    )
    for workout in data["workouts"]:
        tss = workout.compute_tss(ftp=data["ftp"])
        if tss is None or tss > 1000:
            continue
        if tss != tss:  # check for nan
            continue
        tss_series.at[pd.Timestamp(workout.date)] += tss
    feature_memo["tss"] = tss_series
    return tss_series.rolling(window, min_periods=1).mean().fillna(0)


def data_tss_lag(data: Data, lag: int):
    if "tss" not in feature_memo:
        data_tss(data, window=1)
    return feature_memo["tss"].shift(lag).fillna(0)


def data_durations(data: Data, window: int):
    if "durations" in feature_memo:
        return feature_memo["durations"].rolling(window, min_periods=1).mean().fillna(0)
    duration_series = pd.Series(
        data=0.0,
        dtype=float,
        index=pd.date_range(data["workouts"][0].date, data["workouts"][-1].date),
    )
    for workout in data["workouts"]:
        duration_series[pd.Timestamp(workout.date)] += (
            workout.data_frame.shape[0] / 3600
        )  # convert to hours
    feature_memo["durations"] = duration_series
    return duration_series.rolling(window, min_periods=1).mean().fillna(0)


def data_hourly_tss(data: Data, window: int, shift: int = 0):
    if "hourly_tss" in feature_memo:
        return (
            feature_memo["hourly_tss"].rolling(window, min_periods=1).mean().fillna(0)
        )
    if "tss" not in feature_memo:
        tss_series = pd.Series(
            data=0.0,
            dtype=float,
            index=pd.date_range(data["workouts"][0].date, data["workouts"][-1].date),
        )
        for workout in data["workouts"]:
            tss_series[pd.Timestamp(workout.date)] += workout.compute_tss(
                ftp=data["ftp"]
            )
        feature_memo["tss"] = tss_series
    tss_series = feature_memo["tss"]
    if "durations" not in feature_memo:
        duration_series = pd.Series(
            data=0.0,
            dtype=float,
            index=pd.date_range(data["workouts"][0].date, data["workouts"][-1].date),
        )
        for workout in data["workouts"]:
            duration_series[pd.Timestamp(workout.date)] += (
                workout.compute_moving_time() / 3600
            )  # convert to hours
        feature_memo["durations"] = duration_series
    duration_series = feature_memo["durations"]
    hourly_tss_series = tss_series.rolling(
        window, min_periods=1
    ).sum() / duration_series.rolling(window, min_periods=1).sum().replace(
        0, float("nan")
    )
    return hourly_tss_series.shift(shift).fillna(0).squeeze()


def data_normalized_power(data: Data, window: int, rolling: int, exponent: int):
    if "normalized_power" in feature_memo:
        return (
            feature_memo["normalized_power"]
            .rolling(window, min_periods=1)
            .mean()
            .fillna(0)
        )

    date_range = pd.date_range(data["workouts"][0].date, data["workouts"][-1].date)

    normalized_power_series = pd.Series(data=0.0, dtype=float, index=date_range)
    duration_series = pd.Series(data=0.0, dtype=float, index=date_range)

    for workout in data["workouts"]:
        workout_date = pd.Timestamp(workout.date)
        np_value = workout.compute_normalized_power(rolling=rolling, exponent=exponent)
        if np_value > 0:
            workout_duration_hours = workout.compute_moving_time() / 3600
            normalized_power_series.at[workout_date] += (
                np_value * workout_duration_hours
            )
            duration_series.at[workout_date] += workout_duration_hours

    normalized_power_series = normalized_power_series / duration_series.replace(
        0, float("nan")
    )

    feature_memo["normalized_power"] = normalized_power_series

    return normalized_power_series.rolling(window, min_periods=1).mean().fillna(0)


def data_variability(data: Data, window: int):
    if "variability" in feature_memo:
        return (
            feature_memo["variability"].rolling(window, min_periods=1).mean().fillna(0)
        )

    if "normalized_power" not in feature_memo:
        # This will compute and memoize normalized power
        data_normalized_power(data, 1, rolling=30, exponent=4)

    if "average_power" not in feature_memo:
        date_range = pd.date_range(data["workouts"][0].date, data["workouts"][-1].date)
        average_power_series = pd.Series(data=0.0, dtype=float, index=date_range)
        duration_series = pd.Series(data=0.0, dtype=float, index=date_range)

        for workout in data["workouts"]:
            workout_date = pd.Timestamp(workout.date)
            avg_power = workout.data_frame["power"].mean()

            if not pd.isna(avg_power) and avg_power > 0:
                workout_duration_hours = workout.compute_moving_time() / 3600

                average_power_series.at[workout_date] += (
                    avg_power * workout_duration_hours
                )
                duration_series.at[workout_date] += workout_duration_hours

        average_power_series = average_power_series / duration_series.replace(
            0, float("nan")
        )
        feature_memo["average_power"] = average_power_series

    normalized_power_series = feature_memo["normalized_power"]
    average_power_series = feature_memo["average_power"]
    variability_series = normalized_power_series / average_power_series.replace(
        0, float("nan")
    )

    feature_memo["variability"] = variability_series
    return variability_series.rolling(window, min_periods=1).mean().fillna(0)


def data_polarisation(data: Data, LT1_HR: float, window: int):
    if "time_in_zone" not in feature_memo:
        # Compute time in zone if not already done
        date_range = pd.date_range(data["workouts"][0].date, data["workouts"][-1].date)
        time_in_zone_1 = pd.Series(data=0.0, dtype=float, index=date_range)
        time_in_zone_2 = pd.Series(data=0.0, dtype=float, index=date_range)
        time_in_zone_3 = pd.Series(data=0.0, dtype=float, index=date_range)

        for workout in data["workouts"]:
            workout_duration_hours = workout.data_frame.shape[0] / 3600
            workout_time_in_zone = workout.compute_proportion_in_zone(
                thresholds={"LT1": LT1_HR, "LT2": LT1_HR / 0.9}
            )  # we can add zones as input if available (dict with LT1 and LT2 as keys and the corresponding heart rate as values)
            time_in_zone_1.at[pd.Timestamp(workout.date)] += (
                workout_time_in_zone["zone_1"] * workout_duration_hours
            )
            time_in_zone_2.at[pd.Timestamp(workout.date)] += (
                workout_time_in_zone["zone_2"] * workout_duration_hours
            )
            time_in_zone_3.at[pd.Timestamp(workout.date)] += (
                workout_time_in_zone["zone_3"] * workout_duration_hours
            )

        feature_memo["time_in_zone"] = {
            "zone_1": time_in_zone_1,
            "zone_2": time_in_zone_2,
            "zone_3": time_in_zone_3,
        }

    time_in_zone_1 = (
        feature_memo["time_in_zone"]["zone_1"].rolling(window, min_periods=1).sum()
    )
    time_in_zone_2 = (
        feature_memo["time_in_zone"]["zone_2"].rolling(window, min_periods=1).sum()
    )
    time_in_zone_3 = (
        feature_memo["time_in_zone"]["zone_3"].rolling(window, min_periods=1).sum()
    )

    total_time = time_in_zone_1 + time_in_zone_2 + time_in_zone_3
    proportion_in_zone = pd.DataFrame(
        {
            "zone_1": time_in_zone_1 / total_time.replace(0, float("nan")),
            "zone_2": time_in_zone_2 / total_time.replace(0, float("nan")),
            "zone_3": time_in_zone_3 / total_time.replace(0, float("nan")),
        }
    ).fillna(0)

    polarisation_z2_nonzero = 2 + np.log10(
        proportion_in_zone["zone_1"]
        * proportion_in_zone["zone_3"]
        / proportion_in_zone["zone_2"]
    ).replace([np.inf, -np.inf], 0).fillna(0)
    polarisation_z2_zero = 2 + np.log10(
        proportion_in_zone["zone_1"] * (proportion_in_zone["zone_3"] - 0.01) / 0.01
    ).replace([np.inf, -np.inf], 0).fillna(0)

    polarisation = np.where(
        proportion_in_zone["zone_2"] == 0, polarisation_z2_zero, polarisation_z2_nonzero
    )
    polarisation = np.where(proportion_in_zone["zone_3"] == 0, 0, polarisation)
    polarisation = np.where(
        proportion_in_zone["zone_1"] < proportion_in_zone["zone_3"],
        float("nan"),
        polarisation,
    )

    return pd.Series(polarisation, index=proportion_in_zone.index)


def data_cil(data: Data, decay: int):
    if "normalized_power" not in feature_memo:
        data_normalized_power(data=data, window=1, rolling=30, exponent=4)

    normalized_power_series = feature_memo["normalized_power"]

    intensity_factor_series = (normalized_power_series / data["ftp"]).fillna(0.0)

    alpha = np.exp(-1.0 / decay)

    values = intensity_factor_series.values
    values *= 1000
    n = len(values)

    # Preallocate array
    cil_arr = np.empty(n)
    cil_arr[0] = values[0]

    # Vectorized exponential weighted sum computation
    for i in range(1, n):
        cil_arr[i] = values[i] * (1 - alpha) + alpha * cil_arr[i - 1]

    # Convert back to pandas Series with original index
    cil_series = pd.Series(cil_arr, index=intensity_factor_series.index)

    return cil_series


def data_cil_change(data: Data, decay: int):
    cil = data_cil(data, decay)

    cil_lag = cil.shift(7)

    # absolute 7-day change; the relative change (x - x_lag) / x_lag used for the
    # submission explodes after training breaks (x_lag ~ 0)
    change = cil - cil_lag

    return change.fillna(0)


feature_getters: dict[str, FeatureFn] = {
    "ctl": data_ctl,
    "ctl_change": data_ctl_change,
    "atl": data_atl,
    "atl_change": data_atl_change,
    "cdl": data_cdl,
    "adl": data_adl,
    "tss": data_tss,
    "tss_lag": data_tss_lag,
    "durations": data_durations,
    "hourly_tss": data_hourly_tss,
    "normalized_power": data_normalized_power,
    "variability": data_variability,
    "polarisation": data_polarisation,
    "cil": data_cil,
    "cil_change": data_cil_change,
}


def initialize_model_output(features_df: pd.DataFrame) -> dict:
    if features_df.shape[0] == 0 or features_df.shape[1] == 0:
        raise ValueError("Features DataFrame is empty.")
    return {
        "predictions": pd.Series(0.0, index=features_df.index, dtype=float),
        "coefficients": {
            features_df.columns[i]: [] for i in range(features_df.shape[1])
        },
        "intercept": [],
        "mae_train": [],
        "mae_test": [],
        "r2_train": [],
        "r2_test": [],
        "n_train": [],
        "n_test": [],
        "shap_values": [],
        "X_test_values": [],
        "feature_importances": [],
    }


def update_output(
    model_output: dict,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    regression_model: Any,
    X_test_original: pd.DataFrame = None,  # For LASSO vs. others
):
    regression_model.fit(X_train, y_train)
    y_fit = regression_model.predict(X_train)
    y_pred = regression_model.predict(X_test)

    model_output["predictions"].update(pd.Series(y_pred, index=y_test.index))

    for i in range(X_train.shape[1]):
        try:
            val = regression_model.coef_[i]
            if hasattr(val, "item"):
                val = val.item()
            model_output["coefficients"][X_train.columns[i]].append(val)
        except Exception:
            pass

    try:
        val = regression_model.intercept_
        if hasattr(val, "item"):
            val = val.item()
        elif isinstance(val, np.ndarray):
            val = val.flatten()[0]
        model_output["intercept"].append(float(val))
    except Exception:
        pass

    model_output["mae_train"].append(float(np.mean(np.abs(y_train - y_fit))))
    model_output["mae_test"].append(float(np.mean(np.abs(y_test - y_pred))))
    if hasattr(regression_model, "score"):
        model_output["r2_train"].append(float(regression_model.score(X_train, y_train)))
        model_output["r2_test"].append(float(regression_model.score(X_test, y_test)))
    else:
        try:
            from sklearn.metrics import r2_score
        except ImportError:
            pass
        model_output["r2_train"].append(float(r2_score(y_train, y_fit)))
        model_output["r2_test"].append(float(r2_score(y_test, y_pred)))
    model_output["n_train"].append(len(y_train))
    model_output["n_test"].append(len(y_test))

    is_raffle = False
    try:
        if regression_model.__class__.__name__ in ["RaFFLE", "RandomForestCPilot"]:
            is_raffle = True
    except:
        pass

    if is_raffle and hasattr(regression_model, "feature_importances_"):
        try:
            imps = regression_model.feature_importances_
            if hasattr(imps, "flatten"):
                imps = imps.flatten()

            imp_dict = dict(zip(X_train.columns, imps))
            model_output["feature_importances"].append(imp_dict)
        except Exception as e:
            print(f"Failed to extract RaFFLE feature importance: {e}")

    X_for_plot = (
        X_test_original if X_test_original is not None else X_test
    )  # For LASSO vs. others

    if not isinstance(X_for_plot, pd.DataFrame) and hasattr(X_train, "columns"):
        X_for_plot = pd.DataFrame(
            X_for_plot, index=y_test.index, columns=X_train.columns
        )
    elif not isinstance(X_for_plot, pd.DataFrame):
        X_for_plot = pd.DataFrame(X_for_plot, index=y_test.index)

    try:
        explainer = None
        shap_vals = None

        if isinstance(regression_model, (RandomForestRegressor, XGBRegressor)):
            explainer = shap.TreeExplainer(regression_model)
            shap_vals = explainer.shap_values(X_test)
        elif isinstance(regression_model, (Lasso, LinearRegression)):
            explainer = shap.LinearExplainer(regression_model, X_train)
            shap_vals = explainer.shap_values(X_test)

        if shap_vals is not None:
            model_output["shap_values"].append(shap_vals)
            model_output["X_test_values"].append(X_for_plot)

    except Exception as e:
        print(f"SHAP values calculation failed for this fold: {e}")

    return model_output


def lasso_model(model: Model, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    model_output = initialize_model_output(features_df=X)
    progress_bar = ChargingBar("Fitting Lasso", max=model.cross_validation_k)

    for i, dates in enumerate(
        cross_validation_dates(dates=X.index, k=model.cross_validation_k)
    ):
        train_dates, test_dates = dates
        X_train, X_test = (
            X.loc[train_dates.intersection(X.index)],
            X.loc[test_dates.intersection(X.index)],
        )
        y_train, y_test = (
            y.loc[train_dates.intersection(y.index)],
            y.loc[test_dates.intersection(y.index)],
        )

        if len(X_train) == 0:
            raise ValueError(
                f"Fold with test dates {test_dates[0]} - {test_dates[-1]} has no training data."
            )

        scaler = StandardScaler()
        X_train_scaled_array = scaler.fit_transform(X_train)
        X_test_scaled_array = scaler.transform(X_test)

        X_train_scaled = pd.DataFrame(
            X_train_scaled_array, index=X_train.index, columns=X_train.columns
        )
        X_test_scaled = pd.DataFrame(
            X_test_scaled_array, index=X_test.index, columns=X_test.columns
        )

        alpha = model.model_params[i].get("alpha")
        # Plain Lasso, as used in the prescriptive step. ClippedLasso clipped each
        # prediction to median +- 2 MAD of all predictions in the same batch, so a
        # test-day prediction depended on the other (future) test days.
        if alpha == 0.0:
            regression_model = LinearRegression()
        else:
            regression_model = Lasso(alpha=alpha, max_iter=10000, random_state=23)

        model_output = update_output(
            model_output,
            X_train=X_train_scaled,
            X_test=X_test_scaled,
            y_train=y_train,
            y_test=y_test,
            regression_model=regression_model,
            X_test_original=X_test,
        )

        progress_bar.next()

    progress_bar.finish()

    params = {
        "alpha": np.mean(
            [
                model.model_params[i].get("alpha")
                for i in range(model.cross_validation_k)
            ]
        ),
        "max_iter": 10000,
        "random_state": 23,
    }
    return model_output, params


def random_forest_model(model: Model, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    model_output = initialize_model_output(features_df=X)
    progress_bar = ChargingBar("Fitting Random Forest", max=model.cross_validation_k)

    for i, dates in enumerate(
        cross_validation_dates(dates=X.index, k=model.cross_validation_k)
    ):
        train_dates, test_dates = dates
        X_train, X_test = (
            X.loc[train_dates.intersection(X.index)],
            X.loc[test_dates.intersection(X.index)],
        )
        y_train, y_test = (
            y.loc[train_dates.intersection(y.index)],
            y.loc[test_dates.intersection(y.index)],
        )

        if len(X_train) == 0:
            raise ValueError(
                f"Fold with test dates {test_dates[0]} - {test_dates[-1]} has no training data."
            )

        max_features = model.model_params[i].get("max_features")
        n_estimators = model.model_params[i].get("n_estimators")
        max_depth = model.model_params[i].get("max_depth")

        regression_model = RandomForestRegressor(
            criterion="absolute_error",
            max_features=max_features,
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=23,
        )

        model_output = update_output(
            model_output,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            regression_model=regression_model,
        )

        progress_bar.next()

    progress_bar.finish()

    params = {
        "max_features": mode(
            [
                model.model_params[i].get("max_features")
                for i in range(model.cross_validation_k)
            ]
        ),
        "n_estimators": mode(
            [
                model.model_params[i].get("n_estimators")
                for i in range(model.cross_validation_k)
            ]
        ),
        "max_depth": mode(
            [
                model.model_params[i].get("max_depth")
                for i in range(model.cross_validation_k)
            ]
        ),
        "criterion": "absolute_error",
        "random_state": 23,
    }
    return model_output, params


def xgboost_model(model: Model, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    model_output = initialize_model_output(features_df=X)
    progress_bar = ChargingBar("Fitting XGBoost", max=model.cross_validation_k)

    for i, dates in enumerate(
        cross_validation_dates(dates=X.index, k=model.cross_validation_k)
    ):
        train_dates, test_dates = dates
        X_train, X_test = (
            X.loc[train_dates.intersection(X.index)],
            X.loc[test_dates.intersection(X.index)],
        )
        y_train, y_test = (
            y.loc[train_dates.intersection(y.index)],
            y.loc[test_dates.intersection(y.index)],
        )

        if len(X_train) == 0:
            raise ValueError(
                f"Fold with test dates {test_dates[0]} - {test_dates[-1]} has no training data."
            )

        min_split_loss = model.model_params[i].get("min_split_loss")
        max_depth = model.model_params[i].get("max_depth")
        subsample = model.model_params[i].get("subsample")
        colsample_bytree = model.model_params[i].get("colsample_bytree")
        n_estimators = model.model_params[i].get("n_estimators")
        learning_rate = model.model_params[i].get("learning_rate")

        regression_model = XGBRegressor(
            objective="reg:absoluteerror",
            min_split_loss=min_split_loss,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=23,
        )

        model_output = update_output(
            model_output,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            regression_model=regression_model,
        )

        progress_bar.next()

    progress_bar.finish()

    params = {
        "min_split_loss": mode(
            [
                model.model_params[i].get("min_split_loss")
                for i in range(model.cross_validation_k)
            ]
        ),
        "max_depth": mode(
            [
                model.model_params[i].get("max_depth")
                for i in range(model.cross_validation_k)
            ]
        ),
        "subsample": mode(
            [
                model.model_params[i].get("subsample")
                for i in range(model.cross_validation_k)
            ]
        ),
        "colsample_bytree": mode(
            [
                model.model_params[i].get("colsample_bytree")
                for i in range(model.cross_validation_k)
            ]
        ),
        "n_estimators": mode(
            [
                model.model_params[i].get("n_estimators")
                for i in range(model.cross_validation_k)
            ]
        ),
        "learning_rate": mode(
            [
                model.model_params[i].get("learning_rate")
                for i in range(model.cross_validation_k)
            ]
        ),
        "objective": "reg:absoluteerror",
        "random_state": 23,
    }
    return model_output, params


def raffle_model(
    model: Model, X: pd.DataFrame, y: pd.Series
) -> dict[str, Any]:  # add this functionality later
    model_output = initialize_model_output(features_df=X)
    progress_bar = ChargingBar("Fitting RaFFLE", max=model.cross_validation_k)

    for i, dates in enumerate(
        cross_validation_dates(dates=X.index, k=model.cross_validation_k)
    ):
        train_dates, test_dates = dates
        X_train, X_test = (
            X.loc[train_dates.intersection(X.index)],
            X.loc[test_dates.intersection(X.index)],
        )
        y_train, y_test = (
            y.loc[train_dates.intersection(y.index)],
            y.loc[test_dates.intersection(y.index)],
        )

        if len(X_train) == 0:
            raise ValueError(
                f"Fold with test dates {test_dates[0]} - {test_dates[-1]} has no training data."
            )

        n_features_node = model.model_params[i].get("n_features_node")
        alpha = model.model_params[i].get("alpha")

        regression_model = RaFFLE(
            n_estimators=100,
            max_depth=6,
            n_features_node=n_features_node,
            min_sample_leaf=30,
            alpha=alpha,
            random_state=23,
        )

        model_output = update_output(
            model_output,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            regression_model=regression_model,
        )

        progress_bar.next()

    progress_bar.finish()

    params = {
        "n_estimators": 100,
        "max_depth": 6,
        "n_features_node": mode(
            [
                model.model_params[i].get("n_features_node")
                for i in range(model.cross_validation_k)
            ]
        ),
        "min_sample_leaf": 30,
        "alpha": mode(
            [
                model.model_params[i].get("alpha")
                for i in range(model.cross_validation_k)
            ]
        ),
        "random_state": 23,
    }
    return model_output, params


model_getters: dict[str, Callable[..., pd.Series]] = {
    "lasso": lasso_model,
    "random_forest": random_forest_model,
    "xgboost": xgboost_model,
    "raffle": raffle_model,
}


def scoring_function(y_true: pd.Series, y_pred: pd.Series) -> float:
    r_squared = np.corrcoef(y_true, y_pred)[0, 1] ** 2
    r_squared_expectation = {"max": 0.7, "min": 0.2}
    r_squared_score = max(
        0.0,
        (r_squared - r_squared_expectation["min"])
        / (r_squared_expectation["max"] - r_squared_expectation["min"]),
    )
    mae = np.mean(np.abs(y_true - y_pred))
    mae_expectation = {"max": 30.0, "min": 10.0}
    mae_score = max(
        0.0,
        (mae_expectation["max"] - mae)
        / (mae_expectation["max"] - mae_expectation["min"]),
    )
    composite_score = 0.5 * r_squared_score + 0.5 * mae_score
    return composite_score


def tune_lasso(
    X: pd.DataFrame, y: pd.Series, cross_validation_k: int
) -> list[dict[str, Any]]:
    progress_bar = ChargingBar("Tuning Lasso", max=cross_validation_k)
    param_space = {"alpha": np.linspace(0.05, 1.0, 21)}
    model_params = []
    for train_dates, _ in cross_validation_dates(dates=X.index, k=cross_validation_k):
        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        grid_search = GridSearchCV(
            Lasso(max_iter=10000, random_state=23),
            param_space,
            scoring="neg_mean_absolute_error",
            refit=True,
            cv=cross_validation_dates(
                dates=train_dates, k=cross_validation_k, indices=True
            ),
        )
        grid_search.fit(X_train_scaled, y_train)
        best_alpha = grid_search.best_params_["alpha"]
        model_params.append({"alpha": best_alpha})
        progress_bar.next()

    progress_bar.finish()
    return model_params


def tune_random_forest(
    X: pd.DataFrame, y: pd.Series, cross_validation_k: int
) -> list[dict[str, Any]]:
    progress_bar = ChargingBar("Tuning Random Forest", max=cross_validation_k)
    param_space = {
        "max_features": [0.5, 0.7],
        "n_estimators": [20, 50, 100],
        "max_depth": [3, 6, 10],
    }
    model_params = []
    for train_dates, _ in cross_validation_dates(dates=X.index, k=cross_validation_k):
        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]

        grid_search = GridSearchCV(
            RandomForestRegressor(random_state=23),
            param_space,
            scoring="neg_mean_absolute_error",
            refit=True,
            cv=cross_validation_dates(
                dates=train_dates, k=cross_validation_k, indices=True
            ),
        )
        grid_search.fit(X_train, y_train)
        best_params = grid_search.best_params_
        model_params.append(best_params)
        progress_bar.next()

    progress_bar.finish()
    return model_params


def tune_xgboost(
    X: pd.DataFrame, y: pd.Series, cross_validation_k: int
) -> list[dict[str, Any]]:
    progress_bar = ChargingBar("Tuning XGBoost", max=cross_validation_k)
    param_space = {
        "min_split_loss": [0, 0.5],
        "max_depth": [3, 6, 10],
        "subsample": [0.5, 1.0],
        "colsample_bytree": [0.5, 1.0],
        "n_estimators": [20, 50, 100],
        "learning_rate": [0.05, 0.1, 0.3],
    }
    model_params = []
    for train_dates, _ in cross_validation_dates(dates=X.index, k=cross_validation_k):
        X_train = X.loc[train_dates]
        y_train = y.loc[train_dates]

        grid_search = GridSearchCV(
            XGBRegressor(objective="reg:absoluteerror", random_state=23, n_jobs=1),
            param_space,
            scoring="neg_mean_absolute_error",
            refit=True,
            cv=cross_validation_dates(
                dates=train_dates, k=cross_validation_k, indices=True
            ),
            n_jobs=-1,
        )
        grid_search.fit(X_train, y_train)
        best_params = grid_search.best_params_
        model_params.append(best_params)
        progress_bar.next()

    progress_bar.finish()
    return model_params


def _evaluate_raffle_params(params, X_train_outer, y_train_outer, inner_folds):
    """
    Helper function to evaluate a single combination of parameters for RaFFLE.
    This runs inside a parallel worker.
    """
    fold_maes = []
    for inner_train_idx, inner_test_idx in inner_folds:
        X_inner_train = X_train_outer.iloc[inner_train_idx]
        y_inner_train = y_train_outer.iloc[inner_train_idx]
        X_inner_test = X_train_outer.iloc[inner_test_idx]
        y_inner_test = y_train_outer.iloc[inner_test_idx]

        if len(X_inner_train) < 5 or len(X_inner_test) < 2:
            continue

        model = RaFFLE(
            n_estimators=100,
            max_depth=6,
            n_features_node=params["n_features_node"],
            min_sample_leaf=30,
            alpha=params["alpha"],
            random_state=23,
        )

        try:
            model.fit(X_inner_train, y_inner_train)
            y_pred = model.predict(X_inner_test)
            mae = mean_absolute_error(y_inner_test, y_pred)
            fold_maes.append(mae)
        except Exception:
            fold_maes.append(float("inf"))

    avg_mae = np.mean(fold_maes) if fold_maes else float("inf")
    return avg_mae, params


def tune_raffle(
    X: pd.DataFrame, y: pd.Series, cross_validation_k: int
) -> list[dict[str, Any]]:
    progress_bar = ChargingBar("Tuning RaFFLE", max=cross_validation_k)

    param_space = {
        "n_features_node": [0.5, 0.7, 1.0],
        "alpha": [0.5, 1.0],
    }

    keys, values = zip(*param_space.items())
    param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    model_params = []

    for train_idx, _ in cross_validation_dates(
        dates=X.index, k=cross_validation_k, indices=True
    ):
        X_train_outer = X.iloc[train_idx]
        y_train_outer = y.iloc[train_idx]

        inner_folds = cross_validation_dates(
            dates=X_train_outer.index, k=cross_validation_k, indices=True
        )

        # Execute parameter evaluation in parallel
        results = Parallel(n_jobs=-1)(
            delayed(_evaluate_raffle_params)(
                params, X_train_outer, y_train_outer, inner_folds
            )
            for params in param_combinations
        )

        # Find the parameter set with the lowest MAE
        best_mae, best_params = min(results, key=lambda x: x[0])

        model_params.append(best_params)
        progress_bar.next()

    progress_bar.finish()
    return model_params


tuner_getter: dict[str, Callable[..., dict[str, Any]]] = {
    "lasso": tune_lasso,
    "random_forest": tune_random_forest,
    "xgboost": tune_xgboost,
    "raffle": tune_raffle,
}


def extract_lasso_params(model_params: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "alpha": np.mean([params.get("alpha", 0.0) for params in model_params]),
        "max_iter": 10000,
        "random_state": 23,
    }


def extract_random_forest_params(model_params: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "max_features": mode(
            [params.get("max_features", 0.7) for params in model_params]
        ),
        "n_estimators": mode(
            [params.get("n_estimators", 100) for params in model_params]
        ),
        "max_depth": mode([params.get("max_depth", 10) for params in model_params]),
        "random_state": 23,
    }


def extract_xgboost_params(model_params: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "min_split_loss": mode(
            [params.get("min_split_loss", 0.0) for params in model_params]
        ),
        "max_depth": mode([params.get("max_depth", 6) for params in model_params]),
        "subsample": mode([params.get("subsample", 1.0) for params in model_params]),
        "colsample_bytree": mode(
            [params.get("colsample_bytree", 1.0) for params in model_params]
        ),
        "n_estimators": mode(
            [params.get("n_estimators", 100) for params in model_params]
        ),
        "learning_rate": mode(
            [params.get("learning_rate", 0.3) for params in model_params]
        ),
        "objective": "reg:absoluteerror",
        "random_state": 23,
    }


def extract_raffle_params(model_params: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_estimators": 100,
        "max_depth": 6,
        "n_features_node": mode(
            [params.get("n_features_node", 1.0) for params in model_params]
        ),
        "min_sample_leaf": 30,
        "alpha": mode([params.get("alpha", 1.0) for params in model_params]),
        "random_state": 23,
    }


param_getter: dict[str, Callable[[list[dict[str, Any]]], dict[str, Any]]] = {
    "lasso": extract_lasso_params,
    "random_forest": extract_random_forest_params,
    "xgboost": extract_xgboost_params,
    "raffle": extract_raffle_params,
}


@dataclass
class Model:
    model_name: str
    model_params: list[dict[str, Any]]
    athlete_id: str
    data: Data  # need workouts and ftp at least
    date_range: tuple = None
    features: dict = None
    cross_validation_k: int = 10
    identifier: dt.datetime = None
    metric: str = "composite_predicted_power"
    _dates: pd.DatetimeIndex = None

    def set_feature_dict(self) -> dict:
        global ATHLETE_SETTINGS
        default_features = {
            "ctl": {"decay": [56, 45]},
            "ctl_change": {"decay": [45]},
            "atl": {"decay": [15, 7]},
            "atl_change": {"decay": [15]},
            "polarisation": {
                "windows": [14, 28],
                "LT1_HR": ATHLETE_SETTINGS[self.athlete_id]["75_HR"],
            },
            "cil": {"decay": [45]},
            "cil_change": {"decay": [45]},
            "cdl": {"decay": [45]},
            "adl": {"decay": [15]},
        }
        if not self.features:
            features_dict = default_features
        else:
            features_dict = self.features

            # perform sanity checks
            if not isinstance(features_dict, dict):
                raise TypeError("features must be a dictionary")
            if set(features_dict.keys()) - set(feature_getters.keys()):
                raise ValueError(
                    f"features contain unsupported keys: {set(features_dict.keys()) - set(feature_getters.keys())}"
                )
            # in-depth type checking
            for feature_name, feature_params in features_dict.items():
                if not feature_params:
                    del features_dict[feature_name]
                    continue
                if not isinstance(feature_params, dict):
                    raise TypeError(
                        f"Feature '{feature_name}' must be a dictionary with parameter keys, "
                        f"got {type(feature_params).__name__}. Expected format like default features."
                    )
                if set(feature_params.keys()) - set(
                    default_features[feature_name].keys()
                ):
                    raise ValueError(
                        f"Feature '{feature_name}' has unsupported parameters: {set(feature_params.keys()) - set(default_features[feature_name].keys())}"
                    )
                for param_key, param_value in feature_params.items():
                    if type(param_value) != type(
                        default_features[feature_name][param_key]
                    ):
                        raise TypeError(
                            f"Feature '{feature_name}' parameter '{param_key}' must be of type "
                            f"{type(default_features[feature_name][param_key]).__name__}, got {type(param_value).__name__}."
                        )

            print(f"Using specified features: {features_dict}")

        return features_dict

    def compute_features(self) -> dict[str, pd.Series]:
        global feature_memo
        feature_memo.clear()

        features_dict = self.set_feature_dict()
        computed_features = {}

        self.data["workouts"].sort(key=lambda w: w.date)

        for feature_name, params in features_dict.items():
            if "windows" in params:
                other_params = {
                    k: v for k, v in params.items() if k != "windows" and k != "lags"
                }
                for window in params["windows"]:
                    computed_features[f"{feature_name}_{window}"] = feature_getters.get(
                        feature_name
                    )(data=self.data, window=window, **other_params)
            elif "lags" in params:
                other_params = {
                    k: v for k, v in params.items() if k != "windows" and k != "lags"
                }
                for lag in params["lags"]:
                    computed_features[f"{feature_name}_lag{lag}"] = feature_getters.get(
                        feature_name + "_lag"
                    )(data=self.data, lag=lag, **other_params)
            elif "decay" in params:
                decay = params["decay"]
                other_params = {k: v for k, v in params.items() if k != "decay"}
                for decay in (
                    params["decay"] if isinstance(params["decay"], list) else [decay]
                ):
                    computed_features[f"{feature_name}_{decay}"] = feature_getters.get(
                        feature_name
                    )(data=self.data, decay=decay, **other_params)
            else:
                computed_features[f"{feature_name}"] = feature_getters.get(
                    feature_name
                )(data=self.data, **params)
        return computed_features

    def get_performance_data(self) -> pd.Series:
        athlete_id = self.athlete_id
        metric = self.metric

        if metric == "composite_performance":
            performance_path = Path(f"results/composite_metric_{athlete_id}.csv")
        elif metric == "intensity_performance":
            performance_path = Path(f"results/intensity_metric_{athlete_id}.csv")
        elif metric == "all_intensity_performance":
            performance_path = Path(f"results/all_intensity_metric_{athlete_id}.csv")
        else:
            raise ValueError(f"Metric '{metric}' is not supported.")

        try:
            data = pd.read_csv(
                performance_path, parse_dates=True, index_col=0
            ).squeeze()
        except FileNotFoundError:
            print(f"Performance metric file for athlete {athlete_id} not found.")
            raise

        data.index = pd.to_datetime(data.index)

        # no clipping (dropped in the revision: it altered <= 1% of values, r = 1.000)
        return data

    def set_date_range(self) -> None:
        workout_dates = [workout.date for workout in self.data["workouts"]]
        workout_min_date = min(workout_dates)
        workout_max_date = max(workout_dates)

        if self.date_range:
            start_date, end_date = self.date_range
            if not isinstance(start_date, dt.date) or not isinstance(end_date, dt.date):
                raise TypeError("start_date and end_date must be datetime.date objects")
            start_date = max(start_date, workout_min_date)
            end_date = min(end_date, workout_max_date)
            self._dates = pd.date_range(start=start_date, end=end_date)
            return

        self._dates = pd.date_range(start=workout_min_date, end=workout_max_date)
        return

    def run(self) -> dict[str, Any]:
        self.set_date_range()

        if not self.features:
            print("No preset features found, computing features...")
        features = self.compute_features()
        features_df = pd.DataFrame(data=features)
        features_df = features_df.fillna(0).shift(
            1
        )  # shift to give info upto previous day only

        print("Retrieving performance data...")
        performance_data = self.get_performance_data().dropna()

        X = features_df.loc[self._dates.intersection(performance_data.index)]
        y = performance_data.loc[self._dates.intersection(performance_data.index)]

        if X.shape[0] == 0 or len(y) == 0:
            raise ValueError("No data available for the specified date range.")

        if not self.model_params or len(self.model_params) == 0:
            print("No preset hyperparameters found, tuning model...")
            tuned_hyperparameters = tuner_getter[self.model_name](
                X=X,
                y=y,
                cross_validation_k=self.cross_validation_k,
            )
            self.model_params = tuned_hyperparameters
        else:
            self.model_params = [self.model_params] * self.cross_validation_k

        print("Running model...")
        model_results, params = model_getters[self.model_name](
            model=self,
            X=X,
            y=y,
        )

        return {
            "features": features_df,
            "target": y,
            "model_params": params,
            "model_results": model_results,
        }


def evaluate(model: Model, save: bool = False) -> None:
    model.set_date_range()  # this computes model.dates based on workouts and date_range
    dates = model._dates

    results = model.run()
    model_results = results["model_results"]
    all_y_test = results["target"]
    all_y_pred = model_results["predictions"]

    mae_train = sum(
        (model_results["mae_train"][i] * model_results["n_train"][i])
        for i in range(len(model_results["mae_train"]))
    ) / sum(model_results["n_train"])
    overall_mae = mean_absolute_error(all_y_test, all_y_pred)
    print(f"Training MAE: {mae_train}")
    print(f"Overall MAE: {overall_mae}")

    plt.style.use("seaborn-v0_8-paper")

    fig, ax1 = plt.subplots(figsize=(12, 6))

    metric_label = model.metric.split("_")[0].capitalize()

    color = "blue"
    ax1.set_xlabel("Date")
    ax1.set_ylabel(f"{metric_label} Predicted Power (watts)", color=color)
    # plot backgrounds to show folds and gaps
    for i in range(model.cross_validation_k):
        ax1.axvspan(
            dates[i * (len(dates) // model.cross_validation_k)],
            dates[
                min(len(dates) - 1, (i + 1) * (len(dates) // model.cross_validation_k))
            ],
            color="grey",
            alpha=0.3,
            label="Test Fold" if i == 0 else "_nolegend_",
        )

    for i in range(model.cross_validation_k):
        gap_label = "Gap (7 days)" if i == 0 else "_nolegend_"

        # Plot fold separators
        ax1.axvline(
            dates[i * (len(dates) // model.cross_validation_k)],
            color="black",
            linestyle="--",
            alpha=0.7,
        )

        # Plot gap *before* test fold
        ax1.axvspan(
            dates[max(0, i * (len(dates) // model.cross_validation_k) - 7)],
            dates[i * (len(dates) // model.cross_validation_k)],
            color="peachpuff",
            alpha=0.5,
            label=gap_label if i > 0 else "_nolegend_",
        )

        # Plot gap *after* test fold
        ax1.axvspan(
            dates[
                min(len(dates) - 1, (i + 1) * (len(dates) // model.cross_validation_k))
            ],
            dates[
                min(
                    len(dates) - 1,
                    (i + 1) * (len(dates) // model.cross_validation_k) + 7,
                )
            ],
            color="peachpuff",
            alpha=0.5,
            label=gap_label if i == 0 else "_nolegend_",
        )

        x_pos = dates[
            int(((i + 0.5) * len(dates)) // model.cross_validation_k)
        ]  # Center of the fold

        text_str = f"Tr_MAE: {model_results['mae_train'][i]:.1f}\nTe_MAE: {model_results['mae_test'][i]:.1f}\nTr_R²: {model_results['r2_train'][i]:.2f}"

        ax1.text(
            x_pos,
            all_y_test.max() + 10,
            text_str,
            fontsize=7,
            color="dimgrey",
            ha="center",
            va="bottom",
        )

    ax1.plot(
        all_y_test.index,
        all_y_test,
        "o-",
        label="Real Values (watts)",
        markersize=3,
        linewidth=1,
        color=color,
    )
    ax1.plot(
        all_y_pred.index,
        all_y_pred,
        "x--",
        label="Lasso Predicted (watts)",
        markersize=4,
        linewidth=1,
        color="red",
    )
    ax1.tick_params(axis="y", labelcolor=color)
    ax1.grid(True)
    ax1.legend(loc="upper left")

    plt.title(
        f"{' '.join([word.capitalize() for word in model.model_name.split('_')])} Predictions (K-Fold)"
    )
    fig.tight_layout()

    if not save:
        return None

    if results["features"].shape[1] < 12:
        dir_path = Path(f"models/{model.model_name}_low_features/{model.athlete_id}")
        if results["features"].shape[1] == 1:
            dir_path = Path(
                f"models/{model.model_name}_{results['features'].columns[0]}/{model.athlete_id}"
            )
    else:
        dir_path = Path(f"models/{model.model_name}/{model.athlete_id}")
    dir_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(dir_path / "kfold_predictions.png")
    params = param_getter[model.model_name](model.model_params)
    output = {
        "mae": overall_mae,
        "training mae": mae_train,
        "model": model.model_name,
        "model_params": params,
        "date_range": {
            "start_date": str(dates[0].date()),
            "end_date": str(dates[-1].date()),
        },
        "coefficients": model_results["coefficients"],
        "intercept": model_results["intercept"],
    }
    result_path = dir_path / "result.json"
    import json

    with open(result_path, "w") as f:
        json.dump(output, f, indent=4)

    X = results["features"]
    X.to_csv(
        dir_path / "features.csv",
    )
    y = results["target"]
    y.to_csv(dir_path / "target.csv")
    pred = model_results["predictions"]
    pred.to_csv(dir_path / "predictions.csv")

    plt.close()

    if (
        "feature_importances" in model_results
        and len(model_results["feature_importances"]) > 0
    ):
        try:
            fi_df = pd.DataFrame(model_results["feature_importances"])

            fi_df.to_csv(dir_path / "feature_importances.csv", index=False)

            mean_importance = fi_df.mean().sort_values(ascending=True)

            plt.figure(figsize=(12, 8))

            plt.barh(
                mean_importance.index,
                mean_importance.values,
                color="skyblue",
                edgecolor="black",
            )

            plt.xlabel("Relative Importance (RSS Reduction)")
            plt.title(f"Feature Importance: {model.athlete_id} ({model.model_name})")
            plt.grid(axis="x", linestyle="--", alpha=0.5)
            plt.tight_layout()

            plt.savefig(
                dir_path / "feature_importance.png", dpi=300, bbox_inches="tight"
            )
            plt.close()

        except Exception as e:
            print(f"Feature importance processing failed for {model.athlete_id}: {e}")

    if "shap_values" in model_results and len(model_results["shap_values"]) > 0:
        try:
            all_shap_values = np.concatenate(model_results["shap_values"], axis=0)
            all_X_test = pd.concat(model_results["X_test_values"], axis=0)

            explanation = shap.Explanation(
                values=all_shap_values,
                data=all_X_test.values,
                feature_names=all_X_test.columns,
            )

            plt.figure()
            shap.plots.beeswarm(
                explanation,
                max_display=len(all_X_test.columns),
                show=False,
                plot_size=(12, 8),
            )

            plt.title(f"SHAP: {model.athlete_id} ({model.model_name})")
            plt.tight_layout()
            plt.savefig(dir_path / "shap.png", dpi=300, bbox_inches="tight")
            plt.close()

            np.save(dir_path / "shap_values.npy", all_shap_values)
            all_X_test.to_csv(dir_path / "shap_features.csv", index=False)

        except Exception as e:
            print(f"Making SHAP plot failed: {e}")

    return None
