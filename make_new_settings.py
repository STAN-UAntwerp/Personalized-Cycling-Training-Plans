"""
Cache the downloaded athletes and write athlete_settings_new.json.

date_range: the longest stretch in which PO@HR_target exists (>= 120 efforts in the
            28-day window) with no gap longer than 28 days; kept if >= 365 days.
            HR_target = 60th percentile of all HR, used for this selection only (the
            evaluation re-estimates it from the burn-in period).
calculated_ftp: as in the paper / get_opendata.py: NP/IF from the GoldenCheetah ride
            metadata (rides that also have the 20/30/60-min critical-power metrics),
            averaged over the rides between the start and end date (00:00).

Usage: uv run python make_new_settings.py
"""

import json
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from build_cache import build_athlete
from select_athletes import selected
from src.cycling.pipeline import hr_percentile, load_cache, performance_metric

MAX_GAP, MIN_DAYS = 28, 365


def date_range(athlete_id):
    cache = load_cache(athlete_id)
    y = performance_metric(cache["efforts"], hr_percentile(cache, 60)).dropna()
    if y.empty:
        return None
    segment = (y.index.to_series().diff().dt.days > MAX_GAP).cumsum()
    spans = y.index.to_series().groupby(segment.to_numpy()).agg(["min", "max"])
    best = spans.loc[(spans["max"] - spans["min"]).idxmax()]
    return best["min"], best["max"]


def calculated_ftp(athlete_id, start, end):
    """Mean NP/IF over rides with start <= date <= end (copy of get_opendata.py)."""
    z = zipfile.ZipFile(f"data/osf_zips/{athlete_id}.zip")
    rides = json.load(z.open(f"{{{athlete_id}}}.json"))["RIDES"]
    values = []
    for ride in rides:
        if ride["date"] < "2000/01/01 00:00:00 UTC":
            continue
        m = ride.get("METRICS", {})
        try:
            ftp = float(m["a_coggan_np"][0]) / float(m["a_coggan_if"][0])
            m["20m_critical_power"], m["30m_critical_power"], m["60m_critical_power"]
        except (KeyError, ZeroDivisionError):
            continue
        if start <= datetime.strptime(ride["date"], "%Y/%m/%d %H:%M:%S UTC") <= end:
            values.append(ftp)
    return (sum(values) / len(values) if values else None), len(values)


def main():
    available = [a for a in selected if Path(f"data/opendata_{a}_clipped").exists()
                 and any(Path(f"data/opendata_{a}_clipped").iterdir())]
    Parallel(n_jobs=6)(delayed(build_athlete)(a) for a in available)
    settings, rows = {}, []
    for a in selected:
        row = {"athlete_id": a}
        if a not in available:
            rows.append({**row, "status": "no workouts with power and HR"})
            continue
        dr = date_range(a)
        if dr is None:
            rows.append({**row, "status": "no metric (too few efforts)"})
            continue
        start, end = dr
        days = (end - start).days + 1
        ftp, n_rides = calculated_ftp(a, start.to_pydatetime(), end.to_pydatetime())
        row.update(start=start.date(), end=end.date(), days=days, ftp=ftp, ftp_rides=n_rides)
        if days < MIN_DAYS:
            row["status"] = f"excluded: longest stretch {days} d"
        elif ftp is None:
            row["status"] = "excluded: no FTP in metadata"
        else:
            row["status"] = "included"
            settings[a] = {"date_range": [str(start.date()), str(end.date())],
                           "calculated_ftp": ftp}
        rows.append(row)
    with open("athlete_settings_new.json", "w") as fh:
        json.dump(settings, fh, indent=4)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"{len(settings)} of {len(selected)} athletes included")


if __name__ == "__main__":
    main()
