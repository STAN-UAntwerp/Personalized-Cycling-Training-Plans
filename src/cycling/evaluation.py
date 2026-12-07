"""
Rolling-origin (time-ordered) evaluation of the performance-prediction step.

Design (per athlete)
--------------------
* Forecast origins T_k = start + initial_days + k * step (expanding training window).
* At origin T the model may use every label y(t) with t <= T (the 28-day effort
  window of such a label ends at or before T) and the features of those dates.
* Test labels are the dates in (T + gap, T + gap + horizon]. With gap = 28 days the
  effort windows of test labels share no raw data with any training label
  (embargo), and with horizon = 28 the test days are days 29-56 after the origin,
  i.e. the end of an 8-week training plan.
* Test features are computed from the training actually performed up to the day
  before the test date. In deployment these are the features of the prescribed plan,
  so the evaluation measures the accuracy of performance predictions *conditional on
  the training performed*, which is what the optimisation step relies on.
* Hyperparameters are tuned at every origin with an inner rolling origin on the
  training data only (same gap / horizon), so no information after T is used.

Forecast modes for regression models
------------------------------------
* level    : y_hat(t) = f(X(t))  (the formulation of the submitted manuscript)
* anchored : y_hat(t) = y(T*) + f(X(t)) - f(X(T*)), with T* the last labelled day
             <= T. The model only has to predict the *change* induced by training;
             the current level is taken from the last observed metric value. For
             the optimisation step this changes nothing: y(T*) and f(X(T*)) are
             constants, so argmax_plan f(X(T+56)) is the same plan.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

try:
    from pilot import RaFFLE
except ImportError:  # pragma: no cover
    RaFFLE = None


# ----------------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------------
@dataclass
class Origin:
    origin: pd.Timestamp
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    last_label_date: pd.Timestamp


def rolling_origins(
    y: pd.Series,
    initial_days: int = 182,
    step: int = 28,
    gap: int = 28,
    horizon: int = 28,
    min_train: int = 60,
    min_test: int = 1,
) -> list[Origin]:
    """y: labelled series (NaNs dropped) restricted to the modelling date range."""
    y = y.dropna()
    start, end = y.index.min(), y.index.max()
    origins = []
    T = start + pd.Timedelta(days=initial_days)
    while T + pd.Timedelta(days=gap + 1) <= end:
        train = y.index[y.index <= T]
        test = y.index[
            (y.index > T + pd.Timedelta(days=gap))
            & (y.index <= T + pd.Timedelta(days=gap + horizon))
        ]
        if len(train) >= min_train and len(test) >= min_test:
            origins.append(Origin(T, train, test, train.max()))
        T += pd.Timedelta(days=step)
    return origins


def inner_origins(train_dates: pd.DatetimeIndex, n_folds=3, gap=28, horizon=28, min_train=40):
    """Time-ordered validation folds inside a training set (most recent first)."""
    end = train_dates.max()
    folds = []
    for j in range(n_folds):
        T_in = end - pd.Timedelta(days=gap + horizon + j * horizon)
        tr = train_dates[train_dates <= T_in]
        va = train_dates[
            (train_dates > T_in + pd.Timedelta(days=gap))
            & (train_dates <= T_in + pd.Timedelta(days=gap + horizon))
        ]
        if len(tr) >= min_train and len(va) > 0:
            folds.append((tr, va, tr.max()))
    return folds


# ----------------------------------------------------------------------------------
# Regression models (all minimise squared error; tuned by validation MAE)
# ----------------------------------------------------------------------------------
@dataclass
class ModelSpec:
    name: str
    make: Callable[..., object]
    grid: dict = field(default_factory=dict)
    columns: list | None = None  # None -> all feature columns


def _lasso(alpha):
    return make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=20000))


def _ols():
    return LinearRegression()


def _rf(max_depth, min_samples_leaf, max_features):
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=23,
        n_jobs=1,
    )


def _xgb(max_depth, learning_rate, n_estimators):
    return XGBRegressor(
        objective="reg:squarederror",
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=23,
        n_jobs=1,
    )


def _raffle(n_features_node, alpha):
    return RaFFLE(
        n_estimators=100,
        max_depth=6,
        min_sample_leaf=30,
        n_features_node=n_features_node,
        alpha=alpha,
        random_state=23,
    )


def model_specs(include: list[str] | None = None) -> list[ModelSpec]:
    specs = [
        ModelSpec("fitness_only", _ols, {}, ["ctl_42"]),
        ModelSpec("fitness_fatigue", _ols, {}, ["ctl_42", "atl_7"]),
        ModelSpec("lasso", _lasso, {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]}),
        ModelSpec(
            "random_forest",
            _rf,
            {"max_depth": [3, 6, None], "min_samples_leaf": [5, 20], "max_features": [0.5, 1.0]},
        ),
        ModelSpec(
            "xgboost",
            _xgb,
            {"max_depth": [2, 4], "learning_rate": [0.03, 0.1], "n_estimators": [100, 300]},
        ),
        ModelSpec("raffle", _raffle, {"n_features_node": [0.5, 1.0], "alpha": [0.5, 1.0]}),
    ]
    # ablation (second revision): the same models with the training load features only
    # (no intensity, duration or polarization features)
    specs += [ModelSpec(f"{s.name}_load", s.make, s.grid, LOAD_COLUMNS)
              for s in specs if s.name in ("lasso", "random_forest", "xgboost", "raffle")]
    if include is not None:
        specs = [s for s in specs if s.name in include]
    return specs


def _grid(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]


def _fit_predict(spec, params, X_tr, y_tr, X_pred):
    model = spec.make(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if spec.name.startswith("raffle"):
            model.fit(X_tr.to_numpy(), y_tr.to_numpy())
            return np.asarray(model.predict(X_pred.to_numpy())).ravel()
        model.fit(X_tr, y_tr)
        return np.asarray(model.predict(X_pred)).ravel()


def _predictions(spec, params, X, y, train_dates, test_dates, last_label):
    """Level and anchored predictions for test_dates from a model fitted on train_dates."""
    cols = spec.columns or list(X.columns)
    X_pred = X.loc[test_dates.append(pd.DatetimeIndex([last_label])), cols]
    pred = _fit_predict(spec, params, X.loc[train_dates, cols], y.loc[train_dates], X_pred)
    level, at_origin = pred[:-1], pred[-1]
    anchored = y.loc[last_label] + level - at_origin
    return level, anchored


PHI_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
LOAD_COLUMNS = ["ctl_56", "ctl_45", "ctl_change_45", "atl_15", "atl_7", "atl_change_15"]


def tune(spec, X, y, train_dates, gap=28, horizon=28):
    """
    Select hyperparameters by mean inner-validation MAE, separately per mode:
      level    : phi = 0
      anchored : phi = 1
      damped   : phi chosen from PHI_GRID jointly with the hyperparameters, where
                 y_hat = f(X(t)) + phi * (y(T*) - f(X(T*)))  (regression with
                 autocorrelated errors; phi ~ residual autocorrelation at 29-56 d)
    Returns {mode: (params, phi, inner_mae)}.
    """
    grid = _grid(spec.grid)
    folds = inner_origins(train_dates, gap=gap, horizon=horizon)
    if not folds:
        return {"level": (grid[0], 0.0, np.nan), "anchored": (grid[0], 1.0, np.nan),
                "damped": (grid[0], 0.0, np.nan)}
    scores = {}  # (grid index, phi) -> MAE
    for g, params in enumerate(grid):
        errs = {phi: [] for phi in PHI_GRID}
        for tr, va, last in folds:
            level, anchored = _predictions(spec, params, X, y, tr, va, last)
            truth = y.loc[va].to_numpy()
            for phi in PHI_GRID:
                errs[phi].append(np.abs(truth - (level + phi * (anchored - level))))
        for phi in PHI_GRID:
            scores[(g, phi)] = float(np.mean(np.concatenate(errs[phi])))

    def best(phis):
        g, phi = min((k for k in scores if k[1] in phis), key=scores.get)
        return grid[g], phi, scores[(g, phi)]

    return {"level": best((0.0,)), "anchored": best((1.0,)), "damped": best(PHI_GRID)}


# ----------------------------------------------------------------------------------
# Naive benchmarks (use the target history only)
# ----------------------------------------------------------------------------------
def naive_forecasts(y: pd.Series, o: Origin) -> dict[str, np.ndarray]:
    hist = y.loc[o.train_dates]
    n = len(o.test_dates)
    last = hist.loc[o.last_label_date]
    recent = hist.loc[hist.index > o.origin - pd.Timedelta(days=28)]
    out = {
        "persistence": np.full(n, last),
        "mean_28d": np.full(n, recent.mean() if len(recent) else last),
        "climatology": np.full(n, hist.mean()),
    }
    seasonal = []
    for t in o.test_dates:
        lo, hi = t - pd.Timedelta(days=372), t - pd.Timedelta(days=358)
        window = hist.loc[(hist.index >= lo) & (hist.index <= hi)]
        seasonal.append(window.mean() if len(window) else last)
    out["seasonal_naive"] = np.array(seasonal)
    return out


# ----------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------
def evaluate_origin(
    X: pd.DataFrame,
    y: pd.Series,
    o: Origin,
    k: int,
    specs: list[ModelSpec],
    gap: int = 28,
    horizon: int = 28,
) -> pd.DataFrame:
    """Long table: one row per (test date, method, mode) for forecast origin `o`."""
    records = []
    base = {
        "origin_id": k,
        "origin": o.origin,
        "n_train": len(o.train_dates),
        "y_origin": y.loc[o.last_label_date],
    }
    truth = y.loc[o.test_dates].to_numpy()
    h = (o.test_dates - o.origin).days.to_numpy()

    def add(method, pred, mode="-", params=None, inner=np.nan):
        for t, hh, yt, p in zip(o.test_dates, h, truth, pred):
            records.append(
                {**base, "date": t, "h": hh, "y": yt, "method": method, "mode": mode,
                 "pred": p, "params": params, "inner_mae": inner}
            )

    for name, pred in naive_forecasts(y, o).items():
        add(name, pred)
    for spec in specs:
        selected = tune(spec, X, y, o.train_dates, gap, horizon)
        fitted = {}  # params -> (level, anchored) on the test dates
        for mode, (params, phi, inner) in selected.items():
            key = str(params)
            if key not in fitted:
                fitted[key] = _predictions(
                    spec, params, X, y, o.train_dates, o.test_dates, o.last_label_date
                )
            level, anchored = fitted[key]
            pred = level + phi * (anchored - level)
            add(spec.name, pred, mode, f"{key} phi={phi}", inner)
    return pd.DataFrame.from_records(records)
