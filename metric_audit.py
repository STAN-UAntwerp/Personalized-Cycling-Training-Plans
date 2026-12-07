"""
Audit of the performance metric PO@HR_target.

1. Legacy (submitted) vs fixed effort extraction for the 18 modelling athletes.
2. Effect of the clipping step (as implemented vs as described in the paper).
3. Laboratory validation (Table 6) recomputed with the fixed extraction.

Outputs in results_revision/metric_audit/.
Usage: uv run python metric_audit.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.cycling.pipeline import (
    clip_metric,
    clip_metric_legacy,
    hr_percentile,
    load_cache,
    performance_metric,
)

OUT = Path("results_revision/metric_audit")
OUT.mkdir(parents=True, exist_ok=True)
# optional argument: settings file (default athlete_settings.json); outputs get its stem
SETTINGS_PATH = sys.argv[1] if len(sys.argv) > 1 else "athlete_settings.json"
SUFFIX = "" if SETTINGS_PATH == "athlete_settings.json" else "_" + Path(SETTINGS_PATH).stem
with open(SETTINGS_PATH) as f:
    SETTINGS = json.load(f)
PAPER_ID = {
    "0066cbd9-2072-472f-8018-2e320f0b2e99": 1, "00b8b415-0abd-42d6-ac3e-0d122ba63fc3": 2,
    "f33781e2-ed4f-416a-acf9-ce7e45e89068": 3, "f4c77db8-8ea5-43fe-b6c2-c4f0eb4b5d90": 4,
    "f4db7965-6fba-4a5f-bc5c-173f18f46a4a": 5, "f57cfdb4-60d0-44d6-8ce0-aa8028486b8c": 6,
    "f5b8bfcf-b234-42aa-8f6b-ba9a339b6088": 7, "f6de9502-3834-4f42-9e69-2f65bb40e40e": 8,
    "f7b0272c-2d40-43b2-bebb-6dd8d5ca40f8": 9, "f7de0204-86ec-4a10-93be-86d66d9e0430": 10,
    "f833a933-2128-422f-8a5d-af9292e15312": 11, "f8f34c9a-2649-497f-8e81-653e4c9712dd": 12,
    "fa83ecc3-c206-4ec2-8331-38b7d34a4291": 13, "fc6700f2-65af-4116-8e70-3c9d7c9c56d8": 14,
    "fd1a5707-9b3a-41e5-8b29-db754d4ccec8": 15, "fde35fe9-5c6c-4c46-a3af-bfcff42eef13": 16,
    "ff6f5c3f-ba34-4cbf-baf1-2fa9660fa24f": 17, "internal_1": 18,
}


def modelling_athletes():
    rows = []
    for athlete_id, s in SETTINGS.items():
        cache = load_cache(athlete_id)
        start, end = s["date_range"]
        # HR_target: submitted value if present, otherwise from the burn-in period
        hr_t = s.get("return_HR") or hr_percentile(
            cache, 60, end=pd.Timestamp(start) + pd.Timedelta(days=182))
        y_old = performance_metric(cache["efforts_legacy"], hr_t)
        y_new, n_eff = performance_metric(cache["efforts"], hr_t, return_counts=True)
        y_old_c, n_clip_old = clip_metric_legacy(y_old.loc[:end])
        y_new_c, n_clip_new = clip_metric(y_new.loc[:end])
        r = lambda a, b: pd.concat([a, b], axis=1).dropna().corr().iloc[0, 1]
        o, n = y_old.loc[start:end], y_new.loc[start:end]
        both = pd.concat([o.rename("o"), n.rename("n")], axis=1).dropna()
        d28 = both.diff(28).dropna()
        # number of clipped values inside the modelling period
        clipped_old = (y_old_c.loc[start:end] != y_old.loc[start:end]) & y_old.loc[start:end].notna()
        clipped_new = (y_new_c.loc[start:end] != y_new.loc[start:end]) & y_new.loc[start:end].notna()
        rows.append(
            {
                "athlete": PAPER_ID.get(athlete_id, athlete_id[:8]),
                "days_in_range": len(o),
                "labelled_old": int(o.notna().sum()),
                "labelled_new": int(n.notna().sum()),
                "mean_old_W": o.mean(),
                "mean_new_W": n.mean(),
                "mean_diff_W": (both["n"] - both["o"]).mean(),
                "r_level": both.corr().iloc[0, 1],
                "r_28d_change": d28.corr().iloc[0, 1],
                "sd_28d_change_old": d28["o"].std(),
                "sd_28d_change_new": d28["n"].std(),
                "median_efforts_new": float(n_eff.loc[start:end].median()),
                "clipped_legacy_rule": int(clipped_old.sum()),
                "clipped_paper_rule": int(clipped_new.sum()),
                "clipped_paper_rule_pct": 100 * clipped_new.sum() / max(1, n.notna().sum()),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"legacy_vs_fixed_metric{SUFFIX}.csv", index=False)
    return df


def lab_validation(min_efforts=120):
    lab = pd.read_csv("results/validation/lactate_tests.csv", parse_dates=["date"])
    rows = []
    for athlete_id, tests in lab.groupby("athlete_id", sort=False):
        cache = load_cache(athlete_id)
        hr_t = hr_percentile(cache, 60)  # as in validate_metric.py (all data)
        series = {}
        for name, key, me in [
            ("legacy_50", "efforts_legacy", 50),  # settings of validate_metric.py
            ("fixed", "efforts", min_efforts),
        ]:
            y, n = performance_metric(cache[key], hr_t, min_efforts=me, return_counts=True)
            series[name] = (y, n)
        tests = tests.sort_values("date").reset_index(drop=True)
        for i, t in tests.iterrows():
            row = {"athlete": athlete_id, "date": t["date"].date(), "PO_LT1": t["power_lt1"],
                   "HR_target": hr_t}
            for name, (y, n) in series.items():
                row[f"metric_{name}"] = y.get(t["date"], np.nan)
                row[f"n_efforts_{name}"] = n.get(t["date"], 0)
            if i > 0:
                prev = tests.iloc[i - 1]
                row["dLT1_pct"] = 100 * (t["power_lt1"] / prev["power_lt1"] - 1)
                for name, (y, _) in series.items():
                    row[f"d_{name}_pct"] = 100 * (
                        y.get(t["date"], np.nan) / y.get(prev["date"], np.nan) - 1
                    )
            rows.append(row)
    df = pd.DataFrame(rows)
    ch = df.dropna(subset=["dLT1_pct"])
    summary = {}
    for name in ["legacy_50", "fixed"]:
        err = ch[f"d_{name}_pct"] - ch["dLT1_pct"]
        summary[name] = {
            "MAE_rel_change_pp": float(err.abs().mean()),
            "mean_bias_pp": float(err.mean()),
            "sign_agreement": int((np.sign(ch[f"d_{name}_pct"]) == np.sign(ch["dLT1_pct"])).sum()),
            "n_changes": int(len(ch)),
            "r_changes": float(np.corrcoef(ch[f"d_{name}_pct"], ch["dLT1_pct"])[0, 1]),
            "r_levels_within_athlete_demeaned": float(
                np.corrcoef(
                    df["PO_LT1"] - df.groupby("athlete")["PO_LT1"].transform("mean"),
                    df[f"metric_{name}"] - df.groupby("athlete")[f"metric_{name}"].transform("mean"),
                )[0, 1]
            ),
        }
    df.to_csv(OUT / "lab_validation.csv", index=False)
    with open(OUT / "lab_validation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return df, summary


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    m = modelling_athletes()
    print(m.round(2).to_string(index=False))
    print(m[["mean_diff_W", "r_level", "r_28d_change", "sd_28d_change_old",
             "sd_28d_change_new", "clipped_legacy_rule", "clipped_paper_rule_pct"]].describe().round(2))
    lab, summary = lab_validation()
    print(lab.round(2).to_string(index=False))
    print(json.dumps(summary, indent=2))
