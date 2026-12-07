"""
Download the athletes selected by select_athletes.py from the GoldenCheetah OpenData
OSF project (6hfpz) and convert them to the per-workout CSV format used by the
framework (data/opendata_<id>_clipped/workout_<i>.csv, columns power and heart_rate,
1 Hz rows with pauses removed). Same conversion as the (now unusable, S3-based) code in
get_opendata.py: timestamps = activity start + secs; activities before 2000 or without
power or HR are skipped; power > 3000 W is set to 1500 W (clip_power_values.py).
Workouts not recorded at 1 Hz (median sampling interval != 1 s; some older head units
record every 1.26 s or 2 s) are skipped, because the metric and the durations count
rows as seconds.
The zips are kept in data/osf_zips/ (needed for FTP in make_new_settings.py).

Usage: uv run python download_new_athletes.py
"""

import io
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from joblib import Parallel, delayed

from select_athletes import selected

OSF = "https://api.osf.io/v2/nodes/6hfpz/files/osfstorage/"
ZIPS = Path("data/osf_zips")


def download(athlete_id: str, attempts: int = 5) -> Path:
    path = ZIPS / f"{athlete_id}.zip"
    if path.exists():
        return path
    s = requests.Session()
    for attempt in range(attempts):  # OSF occasionally returns 5xx errors
        try:
            found = s.get(OSF, params={"filter[name]": f"{athlete_id}.zip"}, timeout=60)
            found.raise_for_status()
            found = found.json()["data"]
            if not found:
                raise FileNotFoundError(f"{athlete_id}.zip not on OSF")
            with s.get(found[0]["links"]["download"], stream=True, timeout=600) as r:
                r.raise_for_status()
                tmp = path.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.rename(path)
            return path
        except requests.RequestException:
            if attempt == attempts - 1:
                raise
            time.sleep(30 * (attempt + 1))


def convert(athlete_id: str) -> str:
    out = Path(f"data/opendata_{athlete_id}_clipped")
    if out.exists():
        return f"{athlete_id}: already converted"
    z = zipfile.ZipFile(download(athlete_id))
    tmp = out.with_name(out.name + "_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    i = skipped_not_1hz = 0
    for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
        start = datetime.strptime(name[:-4], "%Y_%m_%d_%H_%M_%S")
        if start.year < 2000:
            continue
        a = pd.read_csv(io.BytesIO(z.read(name)))
        if a.empty or "power" not in a or "hr" not in a:
            continue
        if np.nansum(a["power"]) == 0 or np.nansum(a["hr"]) == 0:
            continue
        if np.median(np.diff(a["secs"].to_numpy())) != 1:
            skipped_not_1hz += 1
            continue
        power = np.where(a["power"] > 3000, 1500, a["power"])
        df = pd.DataFrame(
            {"power": power, "heart_rate": a["hr"].to_numpy()},
            # unnamed index, as in the existing workout files
            index=pd.DatetimeIndex(start + pd.to_timedelta(a["secs"].to_numpy(), unit="s")),
        )
        i += 1
        df.to_csv(tmp / f"workout_{i}.csv")
    tmp.rename(out)
    return f"{athlete_id}: {i} workouts with power and HR ({skipped_not_1hz} skipped: not 1 Hz)"


if __name__ == "__main__":
    ZIPS.mkdir(parents=True, exist_ok=True)
    def safe_convert(a):
        try:
            return convert(a)
        except Exception as e:  # report and continue with the other athletes
            return f"{a}: FAILED ({e})"

    for msg in Parallel(n_jobs=4)(delayed(safe_convert)(a) for a in selected):
        print(msg)
