"""
Descriptive checks for the second review round (Reviewer 1), 21 modelling athletes:

* sessions: number of different rides behind each metric value (28-day window)
* HR window vs HR at LT1 (HR75): share of the selected efforts above HR75
* PI = 0: share of days on which PI14 / PI28 is set to 0 (Z3 = 0 or Z3 > Z1)
* FTP: mean FTP over the whole date range (used) vs mean FTP before the plan start
* power cap: share of samples capped at 1500 W, and the change in NP, daily TSS and
  CTL45 when these samples are set to missing instead (cache/round2, round2_data_pass.py)

Usage: uv run python round2_metric_checks.py
"""

import json
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rolling_origin_evaluation import athlete_data
from src.cycling.pipeline import daily_training, hr_percentile, load_cache, training_features

SETTINGS = json.load(open("athlete_settings_new.json"))
NUMBER = {a: i + 1 for i, a in enumerate(SETTINGS)}
OUT = Path("results_revision/metric_audit")


def sessions_per_value(efforts, hr_target, start, end, hw=15, min_power=80, window=28):
    sel = efforts[(efforts.heart_rate.between(hr_target - hw, hr_target + hw))
                  & (efforts.power > min_power)]
    days = pd.date_range(start, end)
    per_day = sel.groupby("date")["workout"].unique()
    out = []
    for d in days:
        w = per_day.loc[(per_day.index > d - pd.Timedelta(days=window)) & (per_day.index <= d)]
        out.append(len(set(np.concatenate(w.to_numpy())) if len(w) else []))
    return pd.Series(out, index=days)


def ftp_values(athlete_id):
    z = zipfile.ZipFile(f"data/osf_zips/{athlete_id}.zip")
    rides = json.load(z.open(f"{{{athlete_id}}}.json"))["RIDES"]
    rows = []
    for ride in rides:
        m = ride.get("METRICS", {})
        try:
            ftp = float(m["a_coggan_np"][0]) / float(m["a_coggan_if"][0])
            m["20m_critical_power"], m["30m_critical_power"], m["60m_critical_power"]
        except (KeyError, ZeroDivisionError):
            continue
        rows.append((datetime.strptime(ride["date"], "%Y/%m/%d %H:%M:%S UTC"), ftp))
    return pd.DataFrame(rows, columns=["date", "ftp"]).set_index("date").sort_index()["ftp"]


def main():
    rows = []
    for a, s in SETTINGS.items():
        cache = load_cache(a)
        start, end = (pd.Timestamp(d) for d in s["date_range"])
        burn = start + pd.Timedelta(days=182)
        X, y, c = athlete_data(a, settings=SETTINGS)
        hr_t, lt1 = c["hr_target"], c["lt1_hr"]
        e = cache["efforts"]
        sel = e[e.heart_rate.between(hr_t - 15, hr_t + 15) & (e.power > 80)
                & (e.date >= start) & (e.date <= end)]
        ses = sessions_per_value(e, hr_t, start, end).reindex(y.index)
        Xr = X.loc[start:end]
        # FTP
        f = ftp_values(a)
        plan_start = end - pd.Timedelta(days=56)
        ftp_all = f.loc[start:end].mean()
        ftp_before = f.loc[start:plan_start - pd.Timedelta(days=1)].mean()
        # power cap
        cap = pd.read_pickle(f"cache/round2/{a}.pkl")["cap"]
        w = cache["workouts"].copy()
        w2 = w.copy()
        has = cap["np_missing"].notna().to_numpy()
        w2.loc[has, "normalized_power"] = cap.loc[has, "np_missing"].to_numpy()
        d1 = daily_training(cache, c["ftp"], lt1)
        d2 = daily_training({**cache, "workouts": w2}, c["ftp"], lt1)
        f1 = training_features(d1, c["ftp"], extra=True)
        f2 = training_features(d2, c["ftp"], extra=True)
        ctl1, ctl2 = f1["ctl_45"].loc[start:end], f2["ctl_45"].loc[start:end]
        rows.append({
            "athlete": NUMBER[a],
            "sessions_median": ses.median(), "sessions_min": ses.min(),
            "efforts_above_hr75_pct": 100 * (sel.heart_rate > lt1).mean(),
            "hr75_minus_target": lt1 - hr_t,
            "pi28_zero_pct": 100 * (Xr["polarisation_28"] == 0).mean(),
            "pi14_zero_pct": 100 * (Xr["polarisation_14"] == 0).mean(),
            "ftp_used": c["ftp"], "ftp_all": ftp_all, "ftp_before_plan": ftp_before,
            "ftp_diff_pct": 100 * (ftp_before / ftp_all - 1),
            "capped_samples_pct": 100 * cap["n_capped"].sum() / cap["n"].sum(),
            "workouts_with_cap": int((cap["n_capped"] > 0).sum()),
            "np_change_max_pct": 100 * (1 - cap["np_missing"] / cap["np"]).max(),
            "ctl45_change_max_pct": 100 * ((ctl1 - ctl2).abs() / ctl1).max(),
            "ctl45_change_mean_pct": 100 * ((ctl1 - ctl2).abs() / ctl1).mean(),
        })
    df = pd.DataFrame(rows).sort_values("athlete")
    df.to_csv(OUT / "round2_metric_checks.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string(index=False))
    print(df.drop(columns="athlete").describe().loc[["mean", "50%", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
