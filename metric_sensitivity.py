"""
Sensitivity of PO@HR_target to its settings (one-at-a-time variations around the
default: HR percentile 60, +-15 bpm, resting HR 50, 28-day window, >= 120 efforts,
20% trimming, paper clipping).

For every variant: share of labelled days, agreement with the default metric (levels,
28-day changes) for the 18 modelling athletes, and agreement with the laboratory LT1
changes for the 4 validation athletes.

Usage: uv run python metric_sensitivity.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.cycling.pipeline import clip_metric, hr_percentile, load_cache, performance_metric

OUT = Path("results_revision/metric_audit")
OUT.mkdir(parents=True, exist_ok=True)
SETTINGS_PATH = sys.argv[1] if len(sys.argv) > 1 else "athlete_settings.json"
SUFFIX = "" if SETTINGS_PATH == "athlete_settings.json" else "_" + Path(SETTINGS_PATH).stem
with open(SETTINGS_PATH) as f:
    SETTINGS = json.load(f)

DEFAULT = dict(q=60, hr_halfwidth=15, resting_hr=50, window_days=28, min_efforts=120,
               trim=0.2, clip=False, efforts="efforts")
VARIANTS = [("default", {})]
for k, vals in {
    "q": [50, 70], "hr_halfwidth": [10, 20], "resting_hr": [40, 60],
    "window_days": [21, 42], "min_efforts": [60, 240], "trim": [0.0, 0.1, 0.3],
    "clip": [True],
}.items():
    VARIANTS += [(f"{k}={v}", {k: v}) for v in vals]
# second review round: no HR correction (a resting HR of -infinity makes the correction
# factor 1) and an extra HR delay of 30 s (efforts from round2_data_pass.py)
VARIANTS += [("no_hr_correction", {"resting_hr": -1e12}), ("hr_lag_30s", {"efforts": "efforts_lag30"})]


def with_round2(cache, athlete_id):
    f = Path("cache/round2") / f"{athlete_id}.pkl"
    if f.exists():
        cache["efforts_lag30"] = pd.read_pickle(f)["efforts_lag30"]
    return cache


def metric(cache, params, end=None, burn_in_end=None):
    p = {**DEFAULT, **params}
    hr_t = hr_percentile(cache, p["q"], end=burn_in_end)
    if p["efforts"] not in cache:
        return pd.Series(dtype=float)
    y = performance_metric(cache[p["efforts"]], hr_t, hr_halfwidth=p["hr_halfwidth"],
                           resting_hr=p["resting_hr"], window_days=p["window_days"],
                           min_efforts=p["min_efforts"], trim=p["trim"])
    if end is not None:
        y = y.loc[:end]
    if p["clip"]:
        y, _ = clip_metric(y)
    return y


def modelling(athlete_id):
    s = SETTINGS[athlete_id]
    cache = with_round2(load_cache(athlete_id), athlete_id)
    start, end = (pd.Timestamp(d) for d in s["date_range"])
    burn = start + pd.Timedelta(days=182)
    base = metric(cache, {}, end, burn).loc[start:end]
    rows = []
    for name, params in VARIANTS:
        y = metric(cache, params, end, burn)
        if y.empty:
            continue
        y = y.loc[start:end]
        both = pd.concat([base.rename("b"), y.rename("v")], axis=1).dropna()
        d28 = both.diff(28).dropna()
        rows.append({"athlete_id": athlete_id, "variant": name,
                     "labelled_share": y.notna().mean(),
                     "r_level": both.corr().iloc[0, 1],
                     "r_28d_change": d28.corr().iloc[0, 1],
                     "mean_diff_W": (both["v"] - both["b"]).mean(),
                     "mean_abs_diff_W": (both["v"] - both["b"]).abs().mean(),
                     "sd_daily_change": y.diff().std()})
    return rows


def lab():
    tests = pd.read_csv("results/validation/lactate_tests.csv", parse_dates=["date"])
    rows = []
    for name, params in VARIANTS:
        ch = []
        for a, t in tests.groupby("athlete_id", sort=False):
            y = metric(with_round2(load_cache(a), a), params)  # validation athletes: all data, as submitted
            t = t.sort_values("date")
            if y.empty:
                break
            m = y.reindex(t["date"]).to_numpy()
            lt1 = t["power_lt1"].to_numpy()
            for i in range(1, len(t)):
                ch.append((100 * (lt1[i] / lt1[i - 1] - 1), 100 * (m[i] / m[i - 1] - 1)))
        ch = np.array(ch)
        if len(ch) == 0:
            continue
        ok = ~np.isnan(ch[:, 1])
        rows.append({"variant": name, "lab_n_changes": int(ok.sum()),
                     "lab_r_changes": np.corrcoef(ch[ok, 0], ch[ok, 1])[0, 1] if ok.sum() > 2 else np.nan,
                     "lab_MAE_pp": np.abs(ch[ok, 1] - ch[ok, 0]).mean(),
                     "lab_sign_agree": int((np.sign(ch[ok, 0]) == np.sign(ch[ok, 1])).sum())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = Parallel(n_jobs=2)(delayed(modelling)(a) for a in SETTINGS)
    df = pd.DataFrame([r for rr in res for r in rr])
    agg = df.groupby("variant", sort=False)[["labelled_share", "r_level", "r_28d_change",
                                              "mean_diff_W", "mean_abs_diff_W",
                                              "sd_daily_change"]].median()
    out = agg.join(lab().set_index("variant"))
    df.to_csv(OUT / f"sensitivity_per_athlete{SUFFIX}.csv", index=False)
    out.to_csv(OUT / f"sensitivity_summary{SUFFIX}.csv")
    pd.set_option("display.width", 200)
    print(f"Medians over the {len(SETTINGS)} modelling athletes; lab columns over the 4 validation athletes")
    print(out.round(3).to_string())
